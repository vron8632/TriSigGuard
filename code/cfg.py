"""
TriSigGuard: 三支柱联合训练配置
频域引导的跨模型泛化深度伪造检测
"""
import os

BASE_DIR = '/media/oyp/数据/Projects/DuetGuard/TriSigGuard'

# ── 已有数据 ──
COCO_TRAIN_DIR = '/media/oyp/数据/Projects/DuetGuard/data/coco/train2017'
COCO_VAL_DIR = '/media/oyp/数据/Projects/DuetGuard/data/coco/val2017'

# GenImage 数据集 (需手动下载, 见 download_genimage.sh)
GENIMAGE_DIR = os.path.join(BASE_DIR, 'data/GenImage')

# AIGC/CASIA/Columbia (已有)
AIGC_DIR = '/media/oyp/数据/Projects/DuetGuard/watermark-yolo26-icassp/data/AIGC'
CASIA_DIR = '/media/oyp/数据/Projects/DuetGuard/watermark-yolo26-icassp/data/CASIA'
COLUMBIA_DIR = '/media/oyp/数据/Projects/DuetGuard/watermark-yolo26-icassp/data/Columbia'

# ── 预训练权重 ──
OMNIGUARD_CKPT = '/media/oyp/数据/Projects/DuetGuard/baselines/OmniGuard/checkpoint/model_checkpoint_01500.pt'
SPN_CKPT = os.path.join(BASE_DIR, 'checkpoints/spn_extractor.pth')

# ── 输出目录 ──
SAVE_DIR = os.path.join(BASE_DIR, 'checkpoints')
RESULT_DIR = os.path.join(BASE_DIR, 'results')
LOG_DIR = os.path.join(BASE_DIR, 'logs')
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ── 模型维度 ──
FP_DIM = 128          # SPN 指纹维度
FREQ_DIM = 64         # 频域指纹维度
ACT_FEAT_DIM = 192    # 主动分支 pooled diff map: 3ch × 8×8
NUM_CLASSES = 3       # 可信/疑似/确认篡改

# 融合层输入维度 = act(192) + spn(128) + freq(64) + quality(1) + pce(1) = 386
EVIDENCE_DIM = ACT_FEAT_DIM + FP_DIM + FREQ_DIM + 2

# ── 训练超参（4060Ti 16GB 适配）──
IMAGE_SIZE = 256
BATCH_SIZE = 16          # 4060Ti: batch=16 反而慢, 8 是甜点值
EPOCHS_P0 = 5          # 快速验证
EPOCHS_P3 = 50         # 三支柱联合训练
EPOCHS_FULL = 80       # 跨模型全量训练

LR_SPN = 1e-4
LR_FUSION = 1e-3
LR_FREQ = 5e-4
WEIGHT_DECAY = 1e-5
FP16 = True
GRAD_CLIP_NORM = 1.0

# ── 损失权重 ──
LAMBDA_QUAL = 0.1
LAMBDA_FP = 0.5
LAMBDA_CONSIST = 0.3
LAMBDA_FREQ = 0.2      # 频域辅助分类损失权重

# ── 阶段切换 ──
PHASE = 'P0'  # P0=快速验证, P3=三支柱联合, FULL=跨模型全量

# ── 断点续训 ──
RESUME = True
RESUME_EPOCH = 0

# ── SPN 预训练 (仅 --spn-only 模式使用) ──
SPN_PRETRAIN_EPOCHS = 50
SPN_PRETRAIN_BATCH = 16   # 4060Ti 16GB: batch=32 OOM, 改为 16
SPN_PRETRAIN_LR = 1e-3
SPN_PRETRAIN_IMG_SIZE = 128  # 预训练用低分辨率，省显存
