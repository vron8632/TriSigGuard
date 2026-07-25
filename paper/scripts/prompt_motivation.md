# GPT Image 2 Prompt — Motivation Figure (16:9)

请生成一张学术论文动机图，16:9 比例，用于说明 CrossGuard 三支柱深度伪造检测框架的动机。

## 布局（从左到右）：

### 左侧（问题区域，红色调）：
标题: "Problem"

三个子图，每个带一个大红色 ✗：

1. "Active Only: Watermark" — JPEG 压缩图标（带叉），文字 "JPEG destroys watermark → Detection fails"
2. "Passive Only: SPN" — AI 编辑图标，文字 "AI editing overwrites SPN fingerprint → Detection fails"
3. "RGB Only: ResNet-50" — JPEG + AI 图标，文字 "JPEG + AI cause 90.4%→50% accuracy drop"

→ 这三个用红色虚线框围住，底部标注 "Single-pillar approaches are fragile"

### 右侧（解决方案区域，绿色调）：
标题: "Our Solution: CrossGuard"

三个蓝色/绿色/橙色圆形图标，用 "+" 连接：

1. 🔵 "Active Watermark" (水印图案)
2. 🟢 "Passive SPN" (指纹图案)
3. 🟠 "Frequency DCT" (频谱图案)

→ 三个汇聚到一个 "Triple-Pillar Fusion" 大框
→ 输出三个标签: "Authentic ✓ / Suspicious ⚠ / Forgery ✗"
→ 底部标注 "Physically independent signals → Complementary robustness"

## 要求：
- 所有文字使用英文标注
- 期刊论文风格，配色专业
- 白色背景，简洁排版
