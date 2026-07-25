# TIFS 及相关期刊上最接近的论文

## 核心参考文献 (按相关度排序)

### 1. GenImage (NeurIPS 2023)
Zhu et al. "GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image"
- 虽然不是 TIFS 论文，但它是跨模型检测的事实标准基准
- https://github.com/GenImage-Dataset/GenImage

### 2. Towards Universal Fake Image Detectors (CVPR 2023)
Ojha, Li & Lee: "Towards Universal Fake Image Detectors that Generalize Across Generative Models"
- CLIP-based 方法，跨模型泛化的里程碑
- 指出 "sink class" 问题

### 3. DIRE (ICCV 2023)
Wang et al. "DIRE for Diffusion-Generated Image Detection"
- 扩散重建误差方法，DiffusionForensics 基准

### 4. LaRE² (CVPR 2024)
Luo et al. "LaRE²: Latent Reconstruction Error Based Method for Diffusion-Generated Image Detection"
- GenImage 基准上 SOTA
- 计算效率比 DIRE 提升 8 倍

### 5. SGFF-Net (2026, 期刊)
Amjid et al. "Spatial-Gradient-Frequency Fusion Network"
- 空间-梯度-频域融合网络
- 跨模型准确率 70.46% → 数据增强后 79.80%

### 6. Alpha Blending Hypothesis (2025)
Yermakov et al. — 揭示 SOTA 检测器主要检测 alpha blending 伪影
- 用 SBI 训练即可跨 15 个数据集 SOTA
- 对 DuetGuard 的启发: 主动+被动信号不受这个问题影响

### 7. DeFakerOne (2026)
InternVL2 + SAM2 统一检测-定位基础模型
- 39 个检测基准 SOTA

## TIFS 投稿建议

投稿 TIFS 时，需要与以下类型的工作对比:
1. GenImage 基准上报告的 8 种检测器 (ResNet-50, DeiT-S, Swin-T, CNNSpot, Spec, F3Net, GramNet)
2. 跨模型泛化的 SOTA 方法 (Ojha CLIP-NN, DIRE, LaRE²)
3. 频域方法 (SGFF-Net, MSCA-FFT)
4. TruFor 等被动取证方法
5. OmniGuard/EditGuard 等水印方法

你的差异化: 唯一同时使用 "主动水印+被动指纹+频域分析" 三种物理独立信号的方法。
