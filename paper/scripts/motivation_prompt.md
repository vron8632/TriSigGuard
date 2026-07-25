# GPT-Image-2 Prompt — Motivation Figure (16:9)

请生成一张学术论文动机图，16:9 比例，用于说明三支柱（Triple-Pillar）深度伪造检测框架的动机。

## 布局（从左到右）：

### 左侧（问题区域，红色调）：
- 顶部："Problem: Single-Pillar Limitations"
- 三个并列的失效场景，每个用一个带叉的图标表示：
  1. "Watermark Only" + 被划掉的JPEG图标 → "JPEG destroys watermark"
  2. "SPN Only" + 被划掉的相机图标 → "AI editing overwrites SPN"  
  3. "RGB Only (ResNet)" + 被划掉的JPEG图标 → "JPEG+AI causes errors"

### 右侧（解决方案区域，绿色调）：
- 标题："Solution: Triple-Pillar Fusion (CrossGuard)"
- 三个并列的图标，以加号连接，指向一个"Fusion"框：
  1. 🔵 "Active Watermark" — 一个水印图案
  2. 🟢 "Passive SPN" — 指纹图案
  3. 🟠 "Frequency DCT" — 频谱图案
- 融合框输出一个绿色对勾，标注 "Robust Detection ✓"

### 底部箭头：
- 从左到右的粗箭头，标注 "Key Insight: Physically independent signals provide complementary robustness"

## 要求：
- 所有文字使用英文
- 学术论文风格，简洁干净
- 使用蓝绿橙三色方案
- 无背景或浅色背景
