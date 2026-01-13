# ECGRI-MMA: Efficient Channel Gated Residual Integration for Multi-Modal Adapter

**[Md Jahidul Islam](https://www.linkedin.com/in/md-jahidul-islam-1421082a1/)**, **[Dr. S. M. Mahbubur Rahman](http://mahbubur.buet.ac.bd/)*** *Department of Electrical and Electronic Engineering, BUET* \* Corresponding Author

---

## 🚀 Overview

![ECGRI-MMA Framework](docs/ECGRI-MMA.jpg)
*(Place your architecture diagram here, e.g., the image showing the gating mechanism)*

> **<p align="justify"> Abstract:** Parameter-Efficient Transfer Learning (PETL) has emerged as a dominant paradigm for adapting large-scale Vision Language Models (VLMs), such as CLIP, to downstream tasks. While initial approaches focused on uni-modal adaptation, recent advancements like the Multi-Modal Adapter (MMA) have introduced a “shared bottleneck” mechanism to facilitate cross-modal gradient communication. However, the optimal architecture for this sharing mechanism remains an open question. In this paper, we propose Efficient Channel Gated Residual Integration (ECGRI-MMA), a novel architecture that dynamically regulates the flow of shared semantic information using a content-
aware, channel-wise gating mechanism. Unlike static projection methods, ECGRI allows the model to selectively amplify relevant cross-modal features while suppressing noise. We conducted a comprehensive comparative study against nine alternative sharing topologies, including Residual MLPs, Concept Bottlenecks, and Frequency Decompositions. Through extensive experiments on 11 benchmark datasets, we demonstrate that ECGRI-MMA achieves a state-of-the-art Average Harmonic Mean of 80.81%, effectively balancing the trade-off between few-shot adaptation and generalization. </p>

## ✨ Contributions

- **Efficient Channel-Gated Integration:** We introduce a lightweight, dynamic gating mechanism that filters shared information channel-by-channel, reducing interference between modalities while maximizing positive transfer.
- **Optimized Architecture:** By inserting adapters only in higher transformer layers (Text: 9-12, Vision: 9-12 for DG/Cross; 5-12 for Base-to-Novel) and employing distinct loss weighting factors, we achieve a superior trade-off between adaptation and generalization.
- **State-of-the-Art Results:** Our method outperforms strong baselines (CoOp, MaPLe, MMA) on the 11-dataset benchmark, achieving an average Harmonic Mean of **80.81%**.

## 📊 Main Results: Base-to-Novel Generalization

Results reported below are the average accuracy across 11 recognition datasets (ImageNet, Caltech101, OxfordPets, StanfordCars, Flowers102, Food101, FGVCAircraft, SUN397, DTD, EuroSAT, UCF101).

## 📊 Main Results: Base-to-Novel Generalization

Results reported below are the average accuracy across 11 recognition datasets (ImageNet, Caltech101, OxfordPets, StanfordCars, Flowers102, Food101, FGVCAircraft, SUN397, DTD, EuroSAT, UCF101) over 3 seeds.

| Method | Base Accuracy | Novel Accuracy | Harmonic Mean |
| :--- | :---: | :---: | :---: |
| [CLIP](https://arxiv.org/abs/2103.00020) | 69.34 | 74.22 | 71.70 |
| [CoOp](https://arxiv.org/abs/2109.01134) | 82.69 | 63.22 | 71.66 |
| [CoCoOp](https://arxiv.org/abs/2203.05557) | 80.47 | 71.69 | 75.83 |
| [ProDA](https://arxiv.org/abs/2205.03340) | 81.56 | 72.30 | 76.65 |
| [KgCoOp](https://arxiv.org/abs/2303.13283) | 80.73 | 73.60 | 77.00 |
| [MaPLe](https://arxiv.org/abs/2210.03117) | 82.28 | 75.14 | 78.55 |
| [LASP](https://arxiv.org/abs/2210.01115) | 82.70 | 74.90 | 78.61 |
| [RPO](https://arxiv.org/abs/2308.14960) | 81.13 | 75.00 | 77.78 |
| [MMA](https://openaccess.thecvf.com/content/CVPR2024/papers/Yang_MMA_Multi-Modal_Adapter_for_Vision-Language_Models_CVPR_2024_paper.pdf) | 83.20 | 76.80 | 79.87 |
| **ECGRI-MMA (Ours)** | **85.15** | **76.89** | **80.81** |

> **Highlight:** ECGRI-MMA achieves the highest Base accuracy (85.15%) while simultaneously setting a new state-of-the-art for Novel class generalization (76.89%), proving that our gating mechanism effectively prevents catastrophic forgetting.

> **Highlight:** ECGRI-MMA achieves the highest Base accuracy (85.15%) while simultaneously setting a new state-of-the-art for Novel class generalization (76.89%), proving that our gating mechanism effectively prevents catastrophic forgetting.

## 🛠️ Installation

This code is built on top of [MMA](https://github.com/ZjjConan/VLM-MultiModalAdapter), which relies on [CoOp](https://github.com/KaiyangZhou/CoOp) and [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch).

1. **Install Dassl** Follow the instructions [here](https://github.com/KaiyangZhou/Dassl.pytorch#installation) to install `dassl` and PyTorch.

2. **Install Requirements** ```bash
   pip install -r requirements.txt
