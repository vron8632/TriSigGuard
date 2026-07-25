# GPT Image 2 Prompt — Architecture Figure (16:9)

请生成一张学术论文网络架构图，16:9 比例，展示 CrossGuard 的三支柱框架。

## 流程（从左到右）：

### 输入：
左侧: "Input Image" 标签 + 一个示例图片缩略图

### 三支柱并行处理（中间，三个水平分行）：

#### 支柱 1（蓝色，顶行）— "Active Watermark Branch"
输入图像 → OmniGuard Decoder (冻结) → Difference Map → AdaptiveAvgPool (8×8) → 192-dim feature + Quality scalar

#### 支柱 2（绿色，中行）— "Passive SPN Branch"
输入图像 → High-Pass Filter → Depthwise ResBlocks ×2 → SPN Fingerprint (128-dim) + Noise Residual Map (64×H×W)

#### 支柱 3（橙色，底行）— "Frequency DCT Branch"
输入图像 → Multi-Scale DCT (8×8, 16×16, 32×32) → Scale Attention Fusion → Freq Fingerprint (64-dim)

### 融合层（右侧）：
三个支柱的输出拼接: 192 + 128 + 64 + 2 (quality + PCE) = 386-dim evidence
→ MLP Fusion Layer (Linear→BN→ReLU→Dropout→Linear→ReLU→Linear)
→ 3-class output: Authentic / Suspicious / Forgery
→ Parallel uncertainty head: [0, 1]

## 标注要点：
- 每个支柱标注参数量: Active(冻结), SPN(268K), Freq(50K)
- 融合层标注: ~50K parameters
- 支柱间用 "Physically independent" 标注

## 要求：
- 所有文字使用英文
- 蓝/绿/橙配色区分三支柱
- IEEE 期刊论文风格
- 白色背景
