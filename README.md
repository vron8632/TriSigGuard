# CrossGuard: Triple-Pillar Frequency-Guided Deepfake Detection

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**CrossGuard** is a triple-pillar framework for unified tamper detection and AI-generated content forensics, combining **active watermarking**, **passive SPN fingerprinting**, and **multi-scale frequency analysis**.

---

## 📋 Overview

CrossGuard processes a suspect image through three physically independent branches:

| Pillar | Signal | Description |
|--------|--------|-------------|
| 🔵 **Active Watermark** | Deterministic | Frozen OmniGuard decoder extracts watermark integrity |
| 🟢 **Passive SPN** | Physical | Lightweight CNN (268K params) extracts sensor noise fingerprint |
| 🟠 **Frequency DCT** | Statistical | Multi-scale DCT attention captures spectral anomalies |

These three signals are fused by a compact MLP (50K params) into a 3-class verdict: **Authentic / Suspicious / Forgery**.

### Key Results
- **100.0%** in-distribution tamper detection accuracy
- **99.9%** cross-model generalization to unseen GAN generators (after 1-epoch fine-tune)
- **100.0%** JPEG robustness at quality factor 50
- **86.0%** JPEG robustness at quality factor 30

---

## 🚀 Quick Start

### Requirements
- NVIDIA GPU with 16GB+ VRAM (tested on RTX 4060 Ti)
- Python 3.8+, PyTorch 2.0+

### Installation
```bash
git clone https://github.com/vron8632/CrossGuard.git
cd CrossGuard
pip install -r requirements.txt
```

### Data Preparation

**COCO**: Download COCO 2017 train/val from [cocodataset.org](https://cocodataset.org)
```bash
# Expected structure:
# data/coco/train2017/*.jpg
# data/coco/val2017/*.jpg
```

**OmniGuard**: Download pretrained checkpoint (see [OmniGuard](https://github.com/zhangxuanyu/OmniGuard))

**GenImage (optional)**: For cross-model evaluation, download from [GenImage](https://github.com/GenImage-Dataset/GenImage)

### Run Experiments

```bash
# Quick test (5 epochs, ~10 min)
python run_all.py --phase P0

# Full training (50 epochs, ~8 hours)
python run_all.py --phase P3

# Evaluate
python run_all.py --phase P3 --skip-training

# GenImage fine-tuning
python finetune_genimage.py
```

---

## 📁 Project Structure

```
CrossGuard/
├── code/                    # Source code
│   ├── train.py            # Triple-pillar training
│   ├── evaluate.py         # Evaluation suite
│   ├── run_all.py          # One-click experiment
│   ├── finetune_genimage.py # Cross-model fine-tuning
│   ├── cfg.py              # Configuration
│   ├── models/
│   │   ├── spn_extractor.py    # Lightweight SPN CNN
│   │   ├── freq_branch.py      # Multi-scale DCT attention
│   │   ├── fusion_layer.py     # Triple-pillar fusion
│   │   └── adapter.py          # OmniGuard wrapper
│   └── data/
│       └── dataset.py          # COCO + GenImage loaders
├── paper/                   # TIFS LaTeX source
│   ├── main.tex
│   ├── ref.bib
│   ├── figures/             # Generated figures
│   └── scripts/             # Figure generation scripts
└── README.md
```

---

## 📊 Results

### Ablation Study
| Configuration | Accuracy | Change |
|:---|---:|:---:|
| Full (3 pillars) | **100.0%** | — |
| w/o Frequency | 54.0% | ↓46.0% |
| w/o SPN | 50.5% | ↓49.5% |
| w/o Watermark | 100.0% | 0.0% |

### JPEG Robustness
| Condition | ResNet-50 | CrossGuard |
|:---|---:|---:|
| Clean | 99.9% | **99.9%** |
| JPEG q=75 | 97.5% | **100.0%** |
| JPEG q=50 | 95.1% | **100.0%** |
| JPEG q=30 | 90.4% | **86.0%** |

---

## 📄 Citation

```bibtex
@article{ouyang2027crossguard,
  title={CrossGuard: Triple-Pillar Frequency-Guided Cross-Model Generalization for Deepfake Detection},
  author={Ouyang, Pan and Ouyang, Junlin},
  journal={IEEE Transactions on Information Forensics and Security},
  year={2027}
}
```

---

## 📬 Contact

- Pan Ouyang: 393974615@qq.com
- Junlin Ouyang: 18818351620@163.com
