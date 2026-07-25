#!/usr/bin/env python3
"""
CrossGuard: 实验数据图生成脚本
用法: python scripts/comparison.py
"""
import matplotlib.pyplot as plt
import numpy as np
import json, os, sys

# ── 数据 ──
# CrossGuard 最佳结果 (from eval_P3_20260724_224706.json)
crossguard = {
    'COCO': 100.0,
    'JPEG q=75': 100.0,
    'JPEG q=50': 100.0,
    'JPEG q=30': 86.0,
}

# ResNet-50 结果 (from results/resnet50_baseline.json)
resnet50 = {
    'COCO': 99.9,
    'JPEG q=75': 97.5,
    'JPEG q=50': 95.1,
    'JPEG q=30': 90.4,
}

# Fine-tune 后结果
finetune = {
    'BigGAN (zero-shot)': 45.4,
    'BigGAN (fine-tune)': 99.9,
}

# ── 图1: 消融研究 ──
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

# (a) JPEG 鲁棒性对比
ax = axes[0]
tests = list(crossguard.keys())
x = np.arange(len(tests))
w = 0.3
b1 = ax.bar(x - w/2, [crossguard[t] for t in tests], w, label='CrossGuard (Ours)', color='#2ecc71', edgecolor='white')
b2 = ax.bar(x + w/2, [resnet50[t] for t in tests], w, label='ResNet-50', color='#3498db', edgecolor='white')
ax.set_xticks(x)
ax.set_xticklabels(tests, fontsize=9)
ax.set_ylabel('Accuracy (%)', fontsize=10)
ax.set_title('(a) JPEG Robustness', fontsize=11)
ax.legend(fontsize=8)
ax.set_ylim(75, 102)
for b in b1:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f'{b.get_height():.0f}%', ha='center', va='bottom', fontsize=8)
for b in b2:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f'{b.get_height():.1f}%', ha='center', va='bottom', fontsize=8)

# (b) 消融研究 (从之前的评估结果)
ax = axes[1]
abl = ['Full', 'wo/ Freq', 'wo/ SPN', 'wo/ WM']
abl_acc = [100.0, 54.0, 50.5, 100.0]
colors_abl = ['#2ecc71', '#e74c3c', '#e74c3c', '#95a5a6']
bars = ax.bar(abl, abl_acc, color=colors_abl, edgecolor='white', width=0.5)
ax.set_ylabel('Accuracy (%)', fontsize=10)
ax.set_title('(b) Ablation Study', fontsize=11)
ax.set_ylim(0, 110)
for i, (b, v) in enumerate(zip(bars, abl_acc)):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+1, f'{v:.0f}%', ha='center', va='bottom', fontsize=9,
            fontweight='bold' if i < 2 else 'normal')
# 标注下降幅度
ax.annotate('↓46%', xy=(1, 54), xytext=(1, 35), ha='center', fontsize=9, color='#e74c3c',
            arrowprops=dict(arrowstyle='->', color='#e74c3c'))
ax.annotate('↓49.5%', xy=(2, 50.5), xytext=(2, 35), ha='center', fontsize=9, color='#e74c3c',
            arrowprops=dict(arrowstyle='->', color='#e74c3c'))

# (c) Cross-model 泛化
ax = axes[2]
labels = ['Zero-shot\n(BigGAN)', 'Fine-tune\n(BigGAN)']
vals = [45.4, 99.9]
bars = ax.bar(labels, vals, color=['#e74c3c', '#2ecc71'], edgecolor='white', width=0.5)
ax.set_ylabel('Accuracy (%)', fontsize=10)
ax.set_title('(c) Cross-Model Generalization', fontsize=11)
ax.set_ylim(0, 110)
for b, v in zip(bars, vals):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+1, f'{v:.1f}%', ha='center', va='bottom', fontsize=9)
ax.annotate('+54.5%', xy=(1, 99.9), xytext=(0.5, 72), fontsize=10, color='#27ae60',
            ha='center', arrowprops=dict(arrowstyle='->', color='#27ae60'))

plt.tight_layout()
plt.savefig('figures/experiment_results.png', dpi=300, bbox_inches='tight')

# ── 图2: t-SNE (需要运行时从模型提取特征) ──
print('\n⚠️  t-SNE 图需要 GPU 运行 tsne.py 生成')
print('   运行: python figures/tsne.py')
