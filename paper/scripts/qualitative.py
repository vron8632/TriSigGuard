#!/usr/bin/env python3
"""
定性对比图 — CrossGuard vs ResNet-50
布局: 每张图占一列, 从上到下: Input → ResNet-50 → CrossGuard
用法: cd code && python ../paper/scripts/qualitative.py
"""
import torch, sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../code'))
import cfg
from models import SPNExtractor, MultiScaleDCTAttention, FusionLayer
from models.adapter import WatermarkBranch
from train import extract_watermark_evidence
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from torchvision.models import resnet50

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE = cfg.SAVE_DIR
print(f'Device: {device}')

# ── 加载模型 ──
print('Loading CrossGuard...')
spn = SPNExtractor(fp_dim=128, base_ch=64, num_blocks=2, expand_ratio=4).to(device)
freq = MultiScaleDCTAttention(in_ch=64, freq_dim=64).to(device)
fusion = FusionLayer(evidence_dim=386, num_classes=3).to(device)
for m, n in [(spn, 'spn_finetune_epoch2'), (freq, 'freq_finetune_epoch2'), (fusion, 'fusion_finetune_epoch2')]:
    p = os.path.join(SAVE, f'{n}.pth')
    if os.path.exists(p): m.load_state_dict(torch.load(p, map_location='cpu'))
for m in [spn, freq, fusion]: m.eval()
wm = WatermarkBranch(cfg.OMNIGUARD_CKPT, device) if os.path.exists(cfg.OMNIGUARD_CKPT) else None

print('Loading ResNet-50...')
rn50 = resnet50(weights=None)
rn50.fc = torch.nn.Linear(2048, 2)
rn50_ckpt = os.path.join(SAVE, 'resnet50_biggan.pth')
if os.path.exists(rn50_ckpt):
    rn50.load_state_dict(torch.load(rn50_ckpt, map_location='cpu'))
rn50 = rn50.to(device); rn50.eval()

# ── 采样 4 张 AI + 2 张真实 ──
ai_dir = '/media/oyp/数据/Projects/DuetGuard/CrossGuard/data/GenImage/BigGAN/val/ai'
coco_dir = cfg.COCO_VAL_DIR
samples = []
if os.path.isdir(ai_dir):
    for f in random.sample([f for f in os.listdir(ai_dir) if f.endswith('.png')], 4):
        samples.append((os.path.join(ai_dir, f), 'AI-Generated', 1))
if os.path.isdir(coco_dir):
    for f in random.sample([f for f in os.listdir(coco_dir) if f.lower().endswith('.jpg')], 2):
        samples.append((os.path.join(coco_dir, f), 'Real', 0))

print(f'Samples: {len(samples)} images')

n = len(samples)
fig, axes = plt.subplots(3, n, figsize=(3*n, 7))
fig.suptitle('Qualitative Comparison', fontsize=14, y=1.01)

for i, (path, gt_label, gt) in enumerate(samples):
    img = Image.open(path).convert('RGB')
    # OmniGuard 需要 256x256 (DWT 要求 64 的倍数)
    img_256 = np.array(img.resize((256,256)), dtype=np.float32) / 255.0
    img_t = torch.from_numpy(img_256).permute(2,0,1).unsqueeze(0).to(device)
    # ResNet-50 需要 224x224
    img_224 = np.array(img.resize((224,224)), dtype=np.float32) / 255.0
    img_rn = torch.from_numpy(img_224).permute(2,0,1).unsqueeze(0).to(device)
    
    with torch.no_grad():
        # ResNet-50
        rn = rn50(img_rn)
        rn_p = torch.softmax(rn, dim=1)[0]
        rn_pred = 'Real' if rn_p.argmax().item() == 0 else 'AI'
        rn_c = rn_p.max().item()
        
        # CrossGuard
        if wm:
            sec = torch.full((1,3,256,256), 0.5, device=device)
            _, sn, _, _, q, af = extract_watermark_evidence(wm, img_t, sec)
        else:
            af, q, sn = torch.randn(1,192,device=device), torch.full((1,1,),0.5,device=device), img_t
        sf, nm = spn(sn)
        ff, _, _ = freq(nm)
        lo, _ = fusion({'active_feat':af,'quality':q}, {'spn_feat':sf,'pce':nm.std(dim=[1,2,3],keepdim=True)}, ff)
        cg_p = torch.softmax(lo, dim=1)[0]
        cg_pred = ['Real','Susp.','AI'][cg_p.argmax().item()]
        cg_c = cg_p.max().item()
    
    # 第 1 行: Input
    axes[0,i].imshow(img.resize((128,128)))
    axes[0,i].set_title(f'Input\n({gt_label})', fontsize=9)
    axes[0,i].axis('off')
    
    # 第 2 行: ResNet-50
    rn_color = '#2ecc71' if (rn_pred == 'Real' and gt == 0) or (rn_pred == 'AI' and gt == 1) else '#e74c3c'
    axes[1,i].imshow(img.resize((128,128)))
    axes[1,i].set_title(f'ResNet-50\n{rn_pred} ({rn_c:.0%})', fontsize=9, color=rn_color)
    axes[1,i].axis('off')
    
    # 第 3 行: CrossGuard (最下面)
    cg_color = '#2ecc71' if (cg_pred == 'Real' and gt == 0) or (cg_pred == 'AI' and gt == 1) else '#e74c3c'
    axes[2,i].imshow(img.resize((128,128)))
    axes[2,i].set_title(f'CrossGuard\n{cg_pred} ({cg_c:.0%})', fontsize=9, color=cg_color)
    axes[2,i].axis('off')

plt.tight_layout()
plt.savefig('figures/qualitative.png', dpi=300, bbox_inches='tight')
