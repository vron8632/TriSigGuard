# TriSigGuard: Triple-Signal Guard for Unified Tamper Detection and Deepfake Forensics

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org)

**TriSigGuard** is a triple-signal framework for unified image forensics, combining **active watermarking**, **passive SPN fingerprinting**, and **multi-scale frequency analysis** to detect both traditional tampering and AI-generated content.

---

## 📋 Overview

TriSigGuard processes a suspect image through three physically independent branches:

| Pillar | Signal Type | Description |
|--------|-------------|-------------|
| 🔵 **Active Watermark** | Deterministic | Frozen OmniGuard decoder extracts watermark integrity |
| 🟢 **Passive SPN** | Physical | Lightweight CNN (268K params) extracts sensor noise fingerprint |
| 🟠 **Frequency DCT** | Statistical | Multi-scale DCT attention captures spectral anomalies |

A compact fusion MLP (50K params) integrates the three evidence streams (386-dim) into a 3-class verdict: **Authentic / Suspicious / Forgery**, with calibrated uncertainty.

### Key Results
- **100.0%** in-distribution tamper detection (COCO)
- **99.9%** cross-model generalization to unseen GAN (BigGAN) after 1-epoch fine-tuning
- **100.0%** JPEG robustness at quality 50 (vs 95.1% for ResNet-50)
- **100.0% / 54.0% / 50.5%** full / w/o-frequency / w/o-SPN ablation

---

## 🔧 Requirements

- NVIDIA GPU with 16GB+ VRAM (tested on RTX 4060 Ti)
- Python 3.8+, PyTorch 2.0+
- See `code/requirements.txt`

```bash
pip install -r code/requirements.txt
```

## 📁 Repository Structure

```
code/
├── train.py              # Triple-pillar training (P0 quick / P3 full)
├── evaluate.py           # Evaluation: COCO, JPEG robustness, ablation
├── run_all.py            # One-click experiment pipeline
├── finetune_genimage.py  # Cross-model fine-tuning (BigGAN)
├── finetune_sdv4.py      # Cross-model fine-tuning (SD v1.4)
├── cfg.py                # Configuration (data paths, hyperparameters)
├── models/
│   ├── spn_extractor.py  # Lightweight SPN CNN (268K)
│   ├── freq_branch.py    # Multi-scale DCT attention
│   ├── fusion_layer.py   # Triple-pillar fusion MLP
│   └── adapter.py        # OmniGuard watermark wrapper
└── data/
    └── dataset.py        # COCO + GenImage loaders
```

## 🚀 Reproduction Guide

### 1. Data Preparation

| Dataset | Purpose | Location |
|---------|---------|----------|
| COCO 2017 train/val | In-distribution training/eval | `data/coco/{train2017,val2017}/` |
| GenImage BigGAN | Cross-model evaluation | `data/GenImage/BigGAN/{train,val}/ai/` |
| GenImage SD v1.4 | Cross-family evaluation | `data/GenImage/stable_diffusion_v_1_4/val/ai/` |

OmniGuard pretrained checkpoint at `baselines/OmniGuard/checkpoint/model_checkpoint_01500.pt`.

### 2. Quick Test (P0, ~10 min)

```bash
cd code
python run_all.py --phase P0
```

### 3. Full Training (P3, ~8.4 hours)

```bash
python run_all.py --phase P3
```

### 4. Evaluation (uses saved checkpoints)

```bash
python run_all.py --phase P3 --skip-training
```

### 5. Cross-Model Fine-Tuning

```bash
# BigGAN (GAN architecture): 2 epochs, ~2.5h
python finetune_genimage.py

# SD v1.4 (diffusion architecture): 2 epochs
python finetune_sdv4.py
```

### 6. Checkpoint Naming Convention

| Prefix | Meaning |
|--------|---------|
| `*_best_P3.pth` | Trained on COCO synthetic tampering |
| `*_finetune_epochN.pth` | Fine-tuned on BigGAN |
| `*_sdv4_ft_epochN.pth` | Fine-tuned on SD v1.4 |

All checkpoints saved to `checkpoints/`. Training auto-resumes from latest checkpoint every 5 epochs.

## 📊 Reproducing Paper Tables

| Paper Result | Command |
|--------------|---------|
| Table 1: Main results | `python run_all.py --phase P3 --skip-training` |
| Table 2: ResNet-50 comparison | `python baseline_resnet.py` |
| Table 3: Ablation | Included in `run_all.py` output |

## 📄 Citation

```bibtex
@article{ouyang2027trisigguard,
  title={TriSigGuard: Triple-Signal Guard for Unified Tamper Detection and Deepfake Forensics},
  author={Ouyang, Pan and Ouyang, Junlin},
  journal={IEEE Transactions on Information Forensics and Security},
  year={2027}
}
```

## 📬 Contact

- Pan Ouyang: 393974615@qq.com
- Junlin Ouyang: 18818351620@163.com
