#!/usr/bin/env python3
"""
CrossGuard: t-SNE 特征可视化
需要 GPU 运行: python figures/tsne.py
"""
import torch, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../code'))
import cfg
from models import SPNExtractor, MultiScaleDCTAttention, FusionLayer
from models.adapter import WatermarkBranch
from data.dataset import JointTrainDataset
from torch.utils.data import DataLoader
from train import extract_watermark_evidence
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE = cfg.SAVE_DIR
print(f'Device: {device}')

# 加载模型
spn = SPNExtractor(fp_dim=128, base_ch=64, num_blocks=2, expand_ratio=4).to(device)
freq = MultiScaleDCTAttention(in_ch=64, freq_dim=64).to(device)
fusion = FusionLayer(evidence_dim=386, num_classes=3).to(device)
for m, n in [(spn, 'spn_best_P3'), (freq, 'freq_best_P3'), (fusion, 'fusion_best_P3')]:
    p = os.path.join(SAVE, f'{n}.pth')
    if os.path.exists(p):
        m.load_state_dict(torch.load(p, map_location='cpu'))
        print(f'Loaded {n}')
for m in [spn, freq, fusion]: m.eval()
wm = WatermarkBranch(cfg.OMNIGUARD_CKPT, device) if os.path.exists(cfg.OMNIGUARD_CKPT) else None

# 提取特征
ds = JointTrainDataset(cfg.COCO_VAL_DIR, img_size=256, num_samples=500)
loader = DataLoader(ds, batch_size=8, num_workers=2)

features, labels = [], []
with torch.no_grad():
    for batch in loader:
        img, sec, ver = batch['image'].to(device), batch['secret'].to(device), batch['verdict'].to(device)
        if wm:
            _, sn, _, _, q, af = extract_watermark_evidence(wm, img, sec)
        else:
            af, q, sn = torch.randn(img.size(0), 192, device=device), torch.full((img.size(0),), 0.5, device=device), img
        sf, nm = spn(sn)
        ff, _, _ = freq(nm)
        # 把 noise_map std 从 4D 压到 2D
        nm_std = nm.std(dim=[1,2,3], keepdim=True).view(-1, 1)
        ev = torch.cat([af, sf, ff, nm_std, q.view(-1,1)], dim=1)
        features.append(ev.cpu()); labels.append(ver.cpu())

feat = torch.cat(features).numpy()
lab = torch.cat(labels).numpy()

# t-SNE
print('Running t-SNE...')
emb = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(feat)

# 绘图
colors = {0: '#2ecc71', 1: '#f39c12', 2: '#e74c3c'}
names = {0: 'Authentic', 1: 'Suspicious', 2: 'Forgery'}
plt.figure(figsize=(7, 5))
for l in [0, 1, 2]:
    mask = lab == l
    plt.scatter(emb[mask,0], emb[mask,1], c=colors[l], label=names[l], alpha=0.6, s=15, edgecolors='none')
plt.legend(fontsize=11, loc='best')
plt.title('t-SNE of Fusion Embeddings', fontsize=13)
plt.xticks([]); plt.yticks([])
plt.tight_layout()
plt.savefig('figures/tsne.png', dpi=300)
