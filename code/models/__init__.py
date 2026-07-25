"""
模型导出 — 延迟加载 adapter 以避免在不使用水印时触发 OmniGuard 导入
"""
from .spn_extractor import SPNExtractor
from .freq_branch import MultiScaleDCTAttention
from .fusion_layer import FusionLayer

# WatermarkBranch 延迟导入：需要时手动导入
# from .adapter import WatermarkBranch
