from collections import OrderedDict
import os.path as osp
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

try:
    from clip import clip
except ImportError:
    raise ImportError("OpenAI's CLIP library is not installed.")

def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model = clip.build_model(state_dict or model.state_dict())
    return model

class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, return_adapter_func=None):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        if return_adapter_func is None:
            x = self.transformer(x)
        else:
            x = self.transformer([x, return_adapter_func])
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x

# --- Shared Semantic Bottleneck ---
class SharedMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU()
        )
        for m in self.layer.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.layer(x)

# --- NEW: Gated Residual Integration Block ---
class GRI_MMA_Block(nn.Module):
    """
    Gated Residual Integration (GRI-MMA).
    """
    def __init__(self, d_model, mid_dim, shared_mlp_module, dtype=None):
        super().__init__()
        self.shared_mlp = shared_mlp_module
        
        # 1. Down Projections (Both use FULL mid_dim)
        self.down_specific = nn.Linear(d_model, mid_dim)
        self.down_shared = nn.Linear(d_model, mid_dim)
        self.act = nn.ReLU()
        
        # 2. Injection Gate
        self.gate_net = nn.Linear(mid_dim * 2, mid_dim)
        self.sigmoid = nn.Sigmoid()
        
        # 3. Up Projection (Fusion)
        # RENAMED to avoid collision with up() method
        self.up_proj = nn.Linear(mid_dim, d_model)
        self.identity = nn.Identity()

        # Initialization
        nn.init.kaiming_normal_(self.down_specific.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.down_specific.bias, 0)
        
        nn.init.kaiming_normal_(self.down_shared.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.down_shared.bias, 0)
        
        nn.init.normal_(self.gate_net.weight, std=0.01)
        nn.init.constant_(self.gate_net.bias, 0)
        
        nn.init.kaiming_normal_(self.up_proj.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.up_proj.bias, 0)

        if dtype == torch.float16:
            self.half()

    # --- API Mimicry for CLIP Backbone ---
    def down(self, x):
        # 1. Independent Processing (Full Capacity)
        h_spec = self.act(self.down_specific(x))       # Modality Specific features
        h_share_in = self.act(self.down_shared(x))     # Pre-shared features
        
        # 2. Shared Semantic Alignment
        if self.shared_mlp is not None:
            h_share_out = self.shared_mlp(h_share_in)
        else:
            h_share_out = h_share_in

        # 3. Gated Residual Injection
        # Compute Gate based on context from both paths
        gate_input = torch.cat([h_spec, h_share_out], dim=-1)
        gate = self.sigmoid(self.gate_net(gate_input))
        
        # Inject Shared into Specific
        h_fused = h_spec + (gate * h_share_out)
        
        # 4. Final Projection
        out = self.up_proj(h_fused)
        
        return out

    def up(self, x):
        return self.identity(x)

    def forward(self, x):
        return self.down(x)


class AdapterLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.n_cls = len(classnames)
        self._build_text_embedding(cfg, classnames, clip_model)

        start = cfg.TRAINER.MMADAPTER.ADAPTER_START
        end = cfg.TRAINER.MMADAPTER.ADAPTER_END
        dim = cfg.TRAINER.MMADAPTER.ADAPTER_DIM
        dtype = clip_model.dtype
        
        n_layers_text = len(clip_model.transformer.resblocks)
        n_layers_vis = len(clip_model.visual.transformer.resblocks)

        # 1. Shared MLPs (Full Dim)
        self.shared_adapter = self._build_shared_mlp(
            dim, n_layers_vis, start, end, dtype
        )

        # 2. GRI-MMA Adapters
        self.text_adapter = self._build_gri_mma_adapter(
            clip_model.ln_final.weight.shape[0], 
            n_layers_text, start, end, dim, dtype,
            self.shared_adapter
        )
        
        self.visual_adapter = self._build_gri_mma_adapter(
            clip_model.visual.ln_post.weight.shape[0], 
            n_layers_vis, start, end, dim, dtype,
            self.shared_adapter
        )
        
        # --- Load distinct scales for Base and Novel ---
        self.scale_base = float(cfg.TRAINER.MMADAPTER.ADAPTER_SCALE_BASE)
        self.scale_novel = float(cfg.TRAINER.MMADAPTER.ADAPTER_SCALE_NOVEL)

    # --- Accept scale argument ---
    def return_text_adapter(self, index, scale):
        return self.text_adapter[index], None, scale

    # ---Accept scale argument ---
    def return_visual_adapter(self, index, scale):
        return self.visual_adapter[index], None, scale

    def _build_text_embedding(self, cfg, classnames, clip_model):
        dtype = clip_model.dtype
        text_ctx_init = cfg.TRAINER.MMADAPTER.TEXT_CTX_INIT
        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [text_ctx_init + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
        self.register_buffer("token_embedding", embedding)
        self.register_buffer("tokenized_prompts", tokenized_prompts)

    def _build_shared_mlp(self, dim, n_layers, l_start, l_end, dtype):
        adapter = [None] * (n_layers + 1)
        for i in range(l_start, l_end + 1):
            adapter[i] = SharedMLP(dim)
            if dtype == torch.float16:
                adapter[i].half()
        return nn.ModuleList(adapter)

    def _build_gri_mma_adapter(self, d_model, n_layers, l_start, l_end, mid_dim, dtype, shared_list):
        adapter = [None] * (n_layers + 1)
        for i in range(l_start, l_end+1):
            shared_ref = shared_list[i]
            adapter[i] = GRI_MMA_Block(d_model, mid_dim, shared_ref, dtype=dtype)
        return nn.ModuleList(adapter)
    
    def forward(self):
        # ---  Select scale based on Training (Base) vs Eval (Novel/Base) mode ---
        current_scale = self.scale_base if self.training else self.scale_novel

        embedding = self.token_embedding
        if self.text_adapter[0] is not None:
            token_embedding = self.text_adapter[0].down(embedding)
            # Use current_scale
            embedding = embedding + current_scale * token_embedding
            
        # Pass current_scale to lambda functions
        text_adapter_func = lambda x: self.return_text_adapter(index=x, scale=current_scale)
        visual_adapter_func = lambda x: self.return_visual_adapter(index=x, scale=current_scale)
        return embedding, text_adapter_func, visual_adapter_func

class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.adapter_learner = AdapterLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.adapter_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.text_features_for_inference = None

    def encode_text(self, prompts, tokenized_prompts, text_adapter_func=None):
        return self.text_encoder(prompts, tokenized_prompts, text_adapter_func)
    
    def encode_image(self, image, visual_adapter_func=None):
        if visual_adapter_func is not None:
            image_features = self.image_encoder([image.type(self.dtype), visual_adapter_func])
        else:
            image_features = self.image_encoder(image.type(self.dtype))
        return image_features

    def forward(self, image):
        token_embedding, text_adapter_func, visual_adapter_func = self.adapter_learner()
        if self.adapter_learner.training:
            text_features = self.encode_text(token_embedding, self.tokenized_prompts, text_adapter_func)
        else:
            if self.text_features_for_inference is None:
                self.text_features_for_inference = self.encode_text(token_embedding, self.tokenized_prompts, text_adapter_func)
            text_features = self.text_features_for_inference

        image_features = self.encode_image(image, visual_adapter_func)
        text_features = F.normalize(text_features, dim=-1)
        image_features = F.normalize(image_features, dim=-1)
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()
        return logits

@TRAINER_REGISTRY.register()
class GRIMMA(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.MMADAPTER.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        if cfg.TRAINER.MMADAPTER.PREC in ["fp32", "amp"]:
            clip_model.float()

        print("Building custom CLIP with GRI-MMA (Gated Residual Integration)")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        print("Turning off gradients")
        for name, param in self.model.named_parameters():
            if "adapter" not in name:
                param.requires_grad_(False)

        num_trainable_params = 0
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
                num_trainable_params += param.data.nelement()
        print(f"Parameters to be updated: {enabled}")
        print(f"Number of trainable parameters: {num_trainable_params}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model.adapter_learner, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        self.optim = build_optimizer(self.model.adapter_learner, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("adapter_learner", self.model.adapter_learner, self.optim, self.sched)
        self.scaler = GradScaler() if cfg.TRAINER.MMADAPTER.PREC == "amp" else None
        
        if torch.cuda.device_count() > 1:
            self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)
        prec = self.cfg.TRAINER.MMADAPTER.PREC
        if prec == "amp":
            with autocast():
                output = self.model(image)
                loss = F.cross_entropy(output, label)
            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            output = self.model(image)
            loss = F.cross_entropy(output, label)
            self.model_backward_and_update(loss)
        loss_summary = {"loss": loss.item()}
        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()
        return loss_summary

    def parse_batch_train(self, batch):
        input_data = batch["img"]
        label = batch["label"]
        input_data = input_data.to(self.device)
        label = label.to(self.device)
        return input_data, label

    def load_model(self, directory, epoch=None):
        if not directory: return
        names = self.get_model_names()
        model_file = "model-best.pth.tar" if epoch is None else f"model.pth.tar-{epoch}"
        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path): raise FileNotFoundError(f'Model not found at "{model_path}"')
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            state_dict.pop("token_embedding", None)
            state_dict.pop("tokenized_prompts", None)
            print(f"Loading weights to {name} from '{model_path}'")
            self._models[name].load_state_dict(state_dict, strict=False)