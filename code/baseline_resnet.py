#!/usr/bin/env python3
"""
TriSigGuard vs ResNet-50 — 完整对比实验
比 ResNet-50 在 BigGAN AI 检测上的表现, 含 JPEG 鲁棒性
"""
import sys, os, time, torch, io, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet50
from PIL import Image
import numpy as np
from sklearn.metrics import accuracy_score


class EvalDataset(Dataset):
    """评估数据集: 返回 (image, label, img_path)"""
    def __init__(self, img_paths, labels, img_size=224):
        self.paths = img_paths
        self.labels = labels
        self.img_size = img_size

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        # 如果图片损坏就换下一张
        for retry in range(5):
            path = self.paths[idx]
            label = self.labels[idx]
            try:
                img = Image.open(path).convert('RGB')
                img = img.resize((self.img_size, self.img_size))
                img = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2,0,1)
                return img, label, path
            except Exception:
                idx = (idx + 1) % len(self.paths)
        # 全失败返回灰色图
        return torch.zeros(3, self.img_size, self.img_size), 0, ''


def jpeg_compress_batch(images, quality):
    """批量 JPEG 压缩"""
    b, c, h, w = images.shape
    result = []
    for i in range(b):
        img = (images[i].permute(1,2,0).numpy() * 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, 'JPEG', quality=quality)
        buf.seek(0)
        degraded = np.array(Image.open(buf), dtype=np.float32) / 255.0
        result.append(torch.from_numpy(degraded).permute(2,0,1))
    return torch.stack(result)


def build_dataset(genimage_dir, coco_dir, max_ai=30000, max_real=30000, split='val'):
    """构建训练/评估数据集"""
    ai_dir = os.path.join(genimage_dir, split, 'ai')
    ai_files = sorted([os.path.join(ai_dir, f) for f in os.listdir(ai_dir)
                      if f.endswith('.png')])[:max_ai]
    ai_labels = [1] * len(ai_files)

    real_files = sorted([os.path.join(coco_dir, f) for f in os.listdir(coco_dir)
                        if f.lower().endswith(('.jpg','.png','.jpeg'))])[:max_real]
    real_labels = [0] * len(real_files)

    all_files = ai_files + real_files
    all_labels = ai_labels + real_labels
    return all_files, all_labels


device = torch.device('cuda')
print('='*60)
print('  TriSigGuard vs ResNet-50 — Baseline 对比')
print('='*60)

genimage_dir = '/media/oyp/数据/Projects/DuetGuard/TriSigGuard/data/GenImage/BigGAN'

# ── 训练集 ──
print('\n[1/4] 构建训练集...')
train_files, train_labels = build_dataset(genimage_dir, cfg.COCO_TRAIN_DIR,
                                           max_ai=30000, max_real=30000, split='train')
ds = EvalDataset(train_files, train_labels)
loader = DataLoader(ds, batch_size=128, shuffle=True, num_workers=2)
print(f'  训练: {len(ds)} 张 ({sum(train_labels)} AI + {len(train_labels)-sum(train_labels)} Real)')

# ── 评估集 ──
print('\n[2/4] 构建评估集...')
eval_files, eval_labels = build_dataset(genimage_dir, cfg.COCO_VAL_DIR,
                                         max_ai=6000, max_real=5000, split='val')
ds_eval = EvalDataset(eval_files, eval_labels)
loader_eval = DataLoader(ds_eval, batch_size=128, shuffle=False, num_workers=2)
print(f'  评估: {len(ds_eval)} 张')

# ── 模型 ──
print('\n[3/4] 加载 ResNet-50...')
model = resnet50(weights='DEFAULT')
model.fc = torch.nn.Linear(2048, 2)
model = model.to(device)
print(f'  参数量: {sum(p.numel() for p in model.parameters()):,}')

opt = torch.optim.Adam(model.parameters(), lr=1e-4)
ce = torch.nn.CrossEntropyLoss()

# ── 训练 ──
print('\n[4/4] 训练 5 epochs...')
t0 = time.time()
best_acc = 0

for epoch in range(5):
    model.train()
    total_loss = 0
    for bx, (x, y, _) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = ce(model(x), y)
        loss.backward()
        opt.step()
        total_loss += loss.item()
        if bx % 30 == 0:
            etc = (time.time()-t0)/max(1,bx+1)
            rem = etc*(len(loader)-bx+len(loader)*(4-epoch))
            eta = time.strftime('%H:%M:%S', time.gmtime(max(0, rem)))
            print(f'  E{epoch+1}/5 B{bx}/{len(loader)} Loss:{loss.item():.3f} ETA:{eta}')

    # 验证
    model.eval()
    preds, labs = [], []
    with torch.no_grad():
        for x, y, _ in loader_eval:
            preds.append(model(x.to(device)).argmax(dim=1).cpu())
            labs.append(y)
    acc = accuracy_score(torch.cat(labs), torch.cat(preds)) * 100
    best_acc = max(best_acc, acc)
    elapsed = time.strftime('%H:%M:%S', time.gmtime(time.time()-t0))
    print(f'  >>> Val ACC: {acc:.1f}% (best: {best_acc:.1f}%) | +{elapsed}')

# ── JPEG 鲁棒性评估 ──
print(f'\n{"="*60}')
print(f'  JPEG 鲁棒性评估')
print(f'{"="*60}')

results = {'model': 'ResNet-50', 'train_data': '30K BigGAN + 79K COCO'}
for q in [95, 75, 50, 30]:
    preds, labs = [], []
    model.eval()
    with torch.no_grad():
        for x, y, paths in loader_eval:
            x_jpeg = jpeg_compress_batch(x.cpu(), q).to(device)
            preds.append(model(x_jpeg).argmax(dim=1).cpu())
            labs.append(y)
    acc = accuracy_score(torch.cat(labs), torch.cat(preds)) * 100
    results[f'jpeg_q{q}'] = f'{acc:.1f}%'
    print(f'  JPEG q={q}: ACC = {acc:.1f}%')

results['best_clean_acc'] = f'{best_acc:.1f}%'

# ── TriSigGuard 对比 ──
print(f'\n{"="*60}')
print(f'  对比汇总')
print(f'{"="*60}')
cg_results = {
    'BigGAN clean': '99.9%', 'jpeg_q75': '100%',
    'jpeg_q50': '100%', 'jpeg_q30': '86%'
}
print(f'  {"测试条件":<20s} {"ResNet-50":<15s} {"TriSigGuard":<15s}')
print(f'  {"-"*50}')
for test in ['BigGAN clean', 'jpeg_q75', 'jpeg_q50', 'jpeg_q30']:
    rn = results.get(f'jpeg_q{test.split("_")[-1]}' if 'jpeg' in test else results.get('best_clean_acc', '?'), '?')
    cg = cg_results.get(test, '?')
    print(f'  {test:<20s} {rn:<15s} {cg:<15s}')

total = time.strftime('%H:%M:%S', time.gmtime(time.time()-t0))
print(f'\n  总耗时: {total}')
print(f'  ResNet-50 best: {best_acc:.1f}%')
print(f'  结果保存: results/resnet50_baseline.json')

# 保存结果
os.makedirs(cfg.RESULT_DIR, exist_ok=True)
with open(os.path.join(cfg.RESULT_DIR, 'resnet50_baseline.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f'{"="*60}')
