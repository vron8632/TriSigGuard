# GPT-Image-2 Prompt — Architecture Figure (16:9)

请生成一张学术论文网络架构图，16:9 比例，展示 CrossGuard 的 Triple-Pillar 架构。

## 流程（从左到右）：

### 输入：
- 左侧："Input Image" 标签，一张示例图片

### 三分支并行（中间区域）：
1. **Active Pillar（蓝色区域，顶部）**:
   - 标签: "Active Watermark Branch"
   - OmniGuard Decoder → Difference Map → Pooling (192-dim)
   - 标注: "Frozen OmniGuard"

2. **Passive Pillar（绿色区域，中部）**:
   - 标签: "Passive SPN Branch"
   - High-Pass Filter → Depthwise ResBlocks → SPN Fingerprint (128-dim) + Noise Map
   - 标注: "Lightweight CNN (268K params)"

3. **Frequency Pillar（橙色区域，底部）**:
   - 标签: "Frequency DCT Branch"
   - Multi-Scale DCT (8×8/16×16/32×32) → Attention Fusion → Freq Fingerprint (64-dim)
   - 标注: "MultiScaleDCTAttention"

### 融合（右侧区域）：
- 三分支的输出汇聚到一个 "Fusion Layer" 框
- 标注: "Evidence: 192+128+64+2 = 386-dim"
- 最终输出: "3-Class Verdict (Authentic/Suspicious/Forgery)"

## 要求：
- 所有文字使用英文
- 每个分支使用不同颜色（蓝/绿/橙）
- 学术论文风格，适合 TIFS 期刊
