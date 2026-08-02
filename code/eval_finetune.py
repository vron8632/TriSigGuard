#!/usr/bin/env python3
"""TriSigGuard — Fine-tune 模型评估"""
import sys, torch, time, os
sys.path.insert(0, '.')
import cfg
from models import SPNExtractor, MultiScaleDCTAttention, FusionLayer
from models.adapter import WatermarkBranch
from data.dataset import GenImageDataset, JointTrainDataset
from torch.utils.data import DataLoader
from train import extract_watermark_evidence
from sklearn.metrics import accuracy_score
import numpy as np

device = torch.device('cuda')
SAVE = cfg.SAVE_DIR
t0 = time.time()

print('='*50)
print('  TriSigGuard — Fine-tune 评估')
print('='*50)

# 加载模型
print('\n[1/3] 加载模型...')
spn = SPNExtractor(fp_dim=128, base_ch=64, num_blocks=2, expand_ratio=4).to(device)
freq = MultiScaleDCTAttention(in_ch=64, freq_dim=64).to(device)
fusion = FusionLayer(evidence_dim=386, num_classes=3).to(device)
fusion.load_state_dict(torch.load(os.path.join(SAVE, 'fusion_finetune_epoch2.pth'), map_location='cpu'))
spn.load_state_dict(torch.load(os.path.join(SAVE, 'spn_finetune_epoch2.pth'), map_location='cpu'))
freq.load_state_dict(torch.load(os.path.join(SAVE, 'freq_finetune_epoch2.pth'), map_location='cpu'))
spn.eval(); freq.eval(); fusion.eval()
wm = WatermarkBranch(cfg.OMNIGUARD_CKPT, device)
print('  模型加载完成')

# COCO val
print('\n[2/3] COCO val...')
ds2 = JointTrainDataset(cfg.COCO_VAL_DIR, img_size=256, num_samples=500)
loader2 = DataLoader(ds2, batch_size=8, num_workers=2)
pred2, lab2 = [], []
for b in loader2:
    img, sec, ver = b['image'].to(device), b['secret'].to(device), b['verdict'].to(device)
    with torch.no_grad():
        _, sn, _, _, q, af = extract_watermark_evidence(wm, img, sec)
        sf, nm = spn(sn); pce = nm.std(dim=[1,2,3], keepdim=True)
        ff, _, _ = freq(nm)
        lo, _ = fusion({'active_feat':af,'quality':q}, {'spn_feat':sf,'pce':pce}, ff)
        pred2.append(lo.argmax(dim=1).cpu()); lab2.append(ver.cpu())
coco = accuracy_score(torch.cat(lab2).numpy(), torch.cat(pred2).numpy())*100
print(f'  ACC = {coco:.1f}%')

# BigGAN val
print('\n[3/3] BigGAN val (6K 从未见过)...')
ds3 = GenImageDataset(cfg.GENIMAGE_DIR, generator='BigGAN', split='val')
loader3 = DataLoader(ds3, batch_size=8, num_workers=2)
pred3, lab3 = [], []
for b in loader3:
    img, sec, ver = b['image'].to(device), b['secret'].to(device), b['verdict'].to(device)
    with torch.no_grad():
        _, sn, _, _, q, af = extract_watermark_evidence(wm, img, sec)
        sf, nm = spn(sn); pce = nm.std(dim=[1,2,3], keepdim=True)
        ff, _, _ = freq(nm)
        lo, _ = fusion({'active_feat':af,'quality':q}, {'spn_feat':sf,'pce':pce}, ff)
        pred3.append(lo.argmax(dim=1).cpu()); lab3.append(ver.cpu())
bg = accuracy_score(torch.cat(lab3).numpy(), torch.cat(pred3).numpy())*100
print(f'  ACC = {bg:.1f}% ({len(torch.cat(lab3))} 张)')

print(f'\n{"="*50}')
print(f'  结果汇总')
print(f'{"="*50}')
print(f'  COCO val:        {coco:.1f}%')
print(f'  BigGAN val:      {bg:.1f}%')
print(f'  ──────────────────────────')
print(f'  Fine-tune前:     45.4%')
print(f'  Fine-tune后:     {bg:.1f}%')
print(f'  提升:            +{bg-45.4:.1f}%')
print(f'  耗时: {time.time()-t0:.0f}s')
print(f'{"="*50}')
