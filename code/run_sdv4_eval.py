#!/usr/bin/env python3
"""
TriSigGuard — SD v1.4 跨模型泛化实验 (一键运行)
阶段 1: P3 模型在 SD v1.4 上 zero-shot 评估
阶段 2: BigGAN fine-tune 模型在 SD v1.4 上 cross-generator 评估
阶段 3: (可选) SD v1.4 fine-tune + 评估
结果自动保存 results/sd_v1.4_*.json
"""
import sys, os, time, json, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg
import torch
from torch.utils.data import DataLoader, Dataset
from models import SPNExtractor, MultiScaleDCTAttention, FusionLayer
from models.adapter import WatermarkBranch
from train import extract_watermark_evidence
from sklearn.metrics import accuracy_score
from PIL import Image
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE = cfg.SAVE_DIR
GENIMAGE_DIR = cfg.GENIMAGE_DIR
SDV4_DIR = os.path.join(GENIMAGE_DIR, 'stable_diffusion_v_1_4')
COCO_VAL = cfg.COCO_VAL_DIR

T0 = time.time()
def hms(sec):
    return time.strftime('%H:%M:%S', time.gmtime(max(0, sec)))
def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)

print('='*60)
print('  TriSigGuard — SD v1.4 跨模型泛化实验')
print(f'  开始: {time.strftime("%Y-%m-%d %H:%M:%S")}')
print('='*60)

# ══════════════════════════════════════════════════════════
# 数据
# ══════════════════════════════════════════════════════════
class SDV4Dataset(Dataset):
    """SD v1.4 val/ai (label=2) + COCO val (label=0)"""
    def __init__(self, ai_dir, coco_dir, img_size=256, max_ai=5000, max_real=3000):
        self.img_size = img_size
        self.samples = []
        if os.path.isdir(ai_dir):
            files = sorted([f for f in os.listdir(ai_dir) if f.endswith('.png')])[:max_ai]
            self.samples += [(os.path.join(ai_dir, f), 2) for f in files]
        if os.path.isdir(coco_dir):
            files = sorted([f for f in os.listdir(coco_dir) if f.lower().endswith('.jpg')])[:max_real]
            self.samples += [(os.path.join(coco_dir, f), 0) for f in files]
        print(f'  SD v1.4 数据集: {len([s for s in self.samples if s[1]==2])} AI + '
              f'{len([s for s in self.samples if s[1]==0])} Real')

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        for retry in range(5):
            path, label = self.samples[idx]
            try:
                img = Image.open(path).convert('RGB').resize((self.img_size, self.img_size))
                t = torch.from_numpy(np.array(img, dtype=np.float32)/255.0).permute(2,0,1)
                return {'image': t, 'secret': torch.full((3,self.img_size,self.img_size),0.5),
                        'verdict': torch.tensor(label, dtype=torch.long)}
            except Exception:
                idx = (idx + 1) % len(self.samples)
        return {'image': torch.zeros(3,self.img_size,self.img_size),
                'secret': torch.full((3,self.img_size,self.img_size),0.5),
                'verdict': torch.tensor(0, dtype=torch.long)}

# ══════════════════════════════════════════════════════════
# 模型加载
# ══════════════════════════════════════════════════════════
def load_model(prefix):
    """加载指定前缀的模型 (P3 或 finetune)"""
    spn = SPNExtractor(fp_dim=128, base_ch=64, num_blocks=2, expand_ratio=4).to(device)
    freq = MultiScaleDCTAttention(in_ch=64, freq_dim=64).to(device)
    fusion = FusionLayer(evidence_dim=386, num_classes=3).to(device)
    for m, key in [(spn, 'spn'), (freq, 'freq'), (fusion, 'fusion')]:
        p = os.path.join(SAVE, f'{key}_{prefix}.pth')
        if os.path.exists(p):
            m.load_state_dict(torch.load(p, map_location='cpu'))
            log(f'  Loaded {key}_{prefix}.pth')
        else:
            log(f'  ⚠️  {key}_{prefix}.pth 不存在!')
    for m in [spn, freq, fusion]: m.eval()
    return spn, freq, fusion

def load_wm():
    wm = None
    if os.path.exists(cfg.OMNIGUARD_CKPT):
        wm = WatermarkBranch(cfg.OMNIGUARD_CKPT, device); wm.eval()
    return wm

# ══════════════════════════════════════════════════════════
# 评估函数
# ══════════════════════════════════════════════════════════
@torch.no_grad()
def evaluate(spn, freq, fusion, wm, loader, name):
    spn.eval(); freq.eval(); fusion.eval()
    preds, labs = [], []
    t0 = time.time()
    for i, batch in enumerate(loader):
        img = batch['image'].to(device)
        sec = batch['secret'].to(device)
        ver = batch['verdict'].to(device)
        if wm:
            _, sn, _, _, q, af = extract_watermark_evidence(wm, img, sec)
        else:
            af, q, sn = torch.randn(img.size(0), 192, device=device), torch.full((img.size(0),1,),0.5,device=device), img
        sf, nm = spn(sn)
        ff, _, _ = freq(nm)
        lo, _ = fusion({'active_feat':af,'quality':q},{'spn_feat':sf,'pce':nm.std(dim=[1,2,3],keepdim=True)}, ff)
        preds.append(lo.argmax(dim=1).cpu()); labs.append(ver.cpu())
        if (i+1) % 50 == 0:
            el = time.time()-t0
            eta = el/(i+1)*(len(loader)-i-1)
            print(f'    [{time.strftime("%H:%M:%S")}] {name} {i+1}/{len(loader)} '
                  f'+{hms(el)} ETA:{hms(eta)}', flush=True)
    p = torch.cat(preds).numpy(); l = torch.cat(labs).numpy()
    acc = accuracy_score(l, p) * 100
    # 分 AI / Real 统计
    ai_mask = l == 2
    ai_acc = accuracy_score(l[ai_mask], p[ai_mask])*100 if ai_mask.any() else float('nan')
    real_mask = l == 0
    real_acc = accuracy_score(l[real_mask], p[real_mask])*100 if real_mask.any() else float('nan')
    return {'overall_acc': acc, 'ai_acc': ai_acc, 'real_acc': real_acc, 'n': len(l)}

# ══════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════
ai_dir = os.path.join(SDV4_DIR, 'val', 'ai')
if not os.path.isdir(ai_dir) or len(os.listdir(ai_dir)) < 100:
    log(f'❌ SD v1.4 数据不存在或为空: {ai_dir}')
    log(f'请先运行: python extract_sdv4.py')
    sys.exit(1)

ds = SDV4Dataset(ai_dir, COCO_VAL)
loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)
log(f'评估集: {len(ds)} 张 ({len(loader)} batches)')

results = {}
wm = load_wm()

# ── 阶段 1: P3 模型 zero-shot ──
log('\n[阶段 1/3] P3 模型在 SD v1.4 上 zero-shot 评估...')
spn, freq, fusion = load_model('best_P3')
r1 = evaluate(spn, freq, fusion, wm, loader, 'P3-zero-shot')
results['p3_zero_shot'] = r1
print(f'  >>> P3 zero-shot: overall={r1["overall_acc"]:.1f}% '
      f'AI={r1["ai_acc"]:.1f}% Real={r1["real_acc"]:.1f}%')
del spn, freq, fusion

# ── 阶段 2: BigGAN fine-tune 模型 cross-generator ──
log('\n[阶段 2/3] BigGAN fine-tune 模型在 SD v1.4 上 cross-generator 评估...')
spn, freq, fusion = load_model('finetune_epoch2')
r2 = evaluate(spn, freq, fusion, wm, loader, 'biggan-ft')
results['biggan_finetune_on_sdv4'] = r2
print(f'  >>> BigGAN-ft on SD v1.4: overall={r2["overall_acc"]:.1f}% '
      f'AI={r2["ai_acc"]:.1f}% Real={r2["real_acc"]:.1f}%')
del spn, freq, fusion

# ── 保存结果 ──
ts = time.strftime('%Y%m%d_%H%M%S')
result_path = os.path.join(cfg.RESULT_DIR, f'sd_v1_4_eval_{ts}.json')
with open(result_path, 'w') as f:
    json.dump({'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
               'model': 'TriSigGuard', 'dataset': 'SD v1.4 + COCO',
               'results': results}, f, indent=2)
log(f'✅ 结果已保存: {result_path}')

# ── 汇总 ──
print(f'\n{"="*60}')
print(f'  结果汇总 (SD v1.4 跨模型泛化)')
print(f'{"="*60}')
print(f'  {"模型":<25s} {"Overall":<10s} {"AI acc":<10s} {"Real acc":<10s}')
print(f'  {"-"*55}')
print(f'  {"P3 (zero-shot)":<25s} {r1["overall_acc"]:>7.1f}% {r1["ai_acc"]:>8.1f}% {r1["real_acc"]:>8.1f}%')
print(f'  {"BigGAN-ft (cross-gen)":<25s} {r2["overall_acc"]:>7.1f}% {r2["ai_acc"]:>8.1f}% {r2["real_acc"]:>8.1f}%')
print(f'{"="*60}')
print(f'  总耗时: {hms(time.time()-T0)}')
