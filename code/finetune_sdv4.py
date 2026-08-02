#!/usr/bin/env python3
"""
TriSigGuard — SD v1.4 fine-tune (1 epoch) + 评估
流程: P3 → fine-tune SD v1.4 (1 epoch) → 在 SD v1.4 held-out 上评估
"""
import sys, os, time, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg
import torch
from torch.utils.data import DataLoader, Dataset
from models import SPNExtractor, MultiScaleDCTAttention, FusionLayer
from models.adapter import WatermarkBranch
from train import extract_watermark_evidence
from sklearn.metrics import accuracy_score
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE = cfg.SAVE_DIR
SDV4_DIR = os.path.join(cfg.GENIMAGE_DIR, 'stable_diffusion_v_1_4')
COCO_TRAIN = cfg.COCO_TRAIN_DIR
COCO_VAL = cfg.COCO_VAL_DIR

T0 = time.time()
def hms(s): return time.strftime('%H:%M:%S', time.gmtime(max(0, s)))
def log(m): print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)

print('='*60)
print('  TriSigGuard — SD v1.4 Fine-tune')
print(f'  开始: {time.strftime("%Y-%m-%d %H:%M:%S")}')
print('='*60)

# ══════════ 数据 (训练 80% / 评估 20%, 无泄露) ══════════
class SDV4FTDataset(Dataset):
    def __init__(self, ai_dir, coco_dir, img_size=256, max_ai=4000, max_real=4000, seed=42):
        self.img_size = img_size
        rng = random.Random(seed)
        ai_all = sorted([f for f in os.listdir(ai_dir) if f.endswith('.png')])
        rng.shuffle(ai_all)
        self.ai_train = ai_all[:int(len(ai_all)*0.8)]
        self.ai_eval = ai_all[int(len(ai_all)*0.8):]
        real_all = sorted([f for f in os.listdir(coco_dir) if f.lower().endswith('.jpg')])
        rng.shuffle(real_all)
        self.real_train = real_all[:int(len(real_all)*0.8)]
        self.real_eval = real_all[int(len(real_all)*0.8):]
        self.ai_dir = ai_dir; self.coco_dir = coco_dir
        self.samples = [(os.path.join(self.ai_dir, f), 2) for f in self.ai_train[:max_ai]]
        self.samples += [(os.path.join(self.coco_dir, f), 0) for f in self.real_train[:max_real]]
        rng.shuffle(self.samples)
        print(f'  训练: {len(self.samples)} ({len(self.ai_train[:max_ai])} AI + {len(self.real_train[:max_real])} Real)')

    def get_eval(self):
        ev = [(os.path.join(self.ai_dir, f), 2) for f in self.ai_eval]
        ev += [(os.path.join(self.coco_dir, f), 0) for f in self.real_eval]
        return ev

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        for _ in range(5):
            p, label = self.samples[idx]
            try:
                img = Image.open(p).convert('RGB').resize((self.img_size, self.img_size))
                t = torch.from_numpy(np.array(img, dtype=np.float32)/255.0).permute(2,0,1)
                return {'image': t, 'secret': torch.full((3,self.img_size,self.img_size),0.5),
                        'verdict': torch.tensor(label, dtype=torch.long)}
            except Exception:
                idx = (idx+1) % len(self.samples)
        return {'image': torch.zeros(3,self.img_size,self.img_size),
                'secret': torch.full((3,self.img_size,self.img_size),0.5),
                'verdict': torch.tensor(0, dtype=torch.long)}

class EvalDS(Dataset):
    def __init__(self, samples, img_size=256):
        self.s = samples; self.isz = img_size
    def __len__(self): return len(self.s)
    def __getitem__(self, idx):
        p, label = self.s[idx]
        for _ in range(5):
            try:
                img = Image.open(p).convert('RGB').resize((self.isz, self.isz))
                t = torch.from_numpy(np.array(img, dtype=np.float32)/255.0).permute(2,0,1)
                return {'image': t, 'secret': torch.full((3,self.isz,self.isz),0.5),
                        'verdict': torch.tensor(label, dtype=torch.long)}
            except Exception:
                idx = (idx+1) % len(self.s)
        return {'image': torch.zeros(3,self.isz,self.isz),
                'secret': torch.full((3,self.isz,self.isz),0.5),
                'verdict': torch.tensor(0, dtype=torch.long)}

# ══════════ 加载 P3 模型 ══════════
log('加载 P3 模型...')
spn = SPNExtractor(fp_dim=128, base_ch=64, num_blocks=2, expand_ratio=4).to(device)
freq = MultiScaleDCTAttention(in_ch=64, freq_dim=64).to(device)
fusion = FusionLayer(evidence_dim=386, num_classes=3).to(device)
for m, key in [(spn,'spn'),(freq,'freq'),(fusion,'fusion')]:
    p = os.path.join(SAVE, f'{key}_best_P3.pth')
    if os.path.exists(p): m.load_state_dict(torch.load(p, map_location='cpu'))
wm = WatermarkBranch(cfg.OMNIGUARD_CKPT, device) if os.path.exists(cfg.OMNIGUARD_CKPT) else None

# ══════════ 数据 ══════════
ai_dir = os.path.join(SDV4_DIR, 'val', 'ai')
ds = SDV4FTDataset(ai_dir, COCO_TRAIN)
loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=2)
eval_samples = ds.get_eval()
ds_eval = EvalDS(eval_samples)
loader_eval = DataLoader(ds_eval, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=2)
log(f'评估集: {len(ds_eval)} ({sum(1 for s in eval_samples if s[1]==2)} AI + {sum(1 for s in eval_samples if s[1]==0)} Real)')

# ══════════ Fine-tune (2 epochs) ══════════
spn.train(); freq.train(); fusion.train()
opt = torch.optim.AdamW([
    {'params': fusion.parameters(), 'lr': 5e-4},
    {'params': spn.parameters(), 'lr': 5e-5},
    {'params': freq.parameters(), 'lr': 2e-4},
], weight_decay=1e-5)
ce = torch.nn.CrossEntropyLoss()
EPOCHS = 2
best_acc = 0

for epoch in range(EPOCHS):
    t_ep = time.time()
    cor = tot = 0; loss_sum = 0
    for i, batch in enumerate(loader):
        img = batch['image'].to(device)
        sec = batch['secret'].to(device)
        ver = batch['verdict'].to(device)
        opt.zero_grad()
        with torch.no_grad():
            if wm:
                _, sn, _, _, q, af = extract_watermark_evidence(wm, img, sec)
            else:
                af, q, sn = torch.randn(img.size(0),192,device=device), torch.full((img.size(0),1,),0.5,device=device), img
        with torch.cuda.amp.autocast(enabled=(device.type=='cuda')):
            sf, nm = spn(sn); ff, _, _ = freq(nm)
            lo, _ = fusion({'active_feat':af,'quality':q},{'spn_feat':sf,'pce':nm.std(dim=[1,2,3],keepdim=True)}, ff)
            loss = ce(lo, ver)
        loss.backward(); opt.step()
        loss_sum += loss.item()
        cor += (lo.argmax(1)==ver).sum().item(); tot += ver.size(0)
        if (i+1) % 50 == 0:
            el = time.time()-t_ep
            eta = el/(i+1)*(len(loader)-i-1)
            print(f'    E{epoch+1}/{EPOCHS} B{i+1}/{len(loader)} Loss:{loss.item():.3f} '
                  f'Acc:{cor/tot*100:.0f}% +{hms(el)} ETA:{hms(eta)}', flush=True)
    acc = cor/tot*100
    log(f'Epoch {epoch+1}: Train Acc={acc:.1f}% Loss={loss_sum/len(loader):.4f} ({hms(time.time()-t_ep)})')
    # 保存
    for m, key in [(fusion,'fusion'),(spn,'spn'),(freq,'freq')]:
        torch.save(m.state_dict(), os.path.join(SAVE, f'{key}_sdv4_ft_epoch{epoch+1}.pth'))
    # 评估
    spn.eval(); freq.eval(); fusion.eval()
    preds, labs = [], []
    with torch.no_grad():
        for b in loader_eval:
            img = b['image'].to(device); sec = b['secret'].to(device); ver = b['verdict'].to(device)
            if wm:
                _, sn, _, _, q, af = extract_watermark_evidence(wm, img, sec)
            else:
                af, q, sn = torch.randn(img.size(0),192,device=device), torch.full((img.size(0),1,),0.5,device=device), img
            sf, nm = spn(sn); ff, _, _ = freq(nm)
            lo, _ = fusion({'active_feat':af,'quality':q},{'spn_feat':sf,'pce':nm.std(dim=[1,2,3],keepdim=True)}, ff)
            preds.append(lo.argmax(1).cpu()); labs.append(ver.cpu())
    p = torch.cat(preds).numpy(); l = torch.cat(labs).numpy()
    oa = accuracy_score(l,p)*100
    ai_acc = accuracy_score(l[l==2], p[l==2])*100 if (l==2).any() else 0
    real_acc = accuracy_score(l[l==0], p[l==0])*100 if (l==0).any() else 0
    log(f'  >>> SD v1.4 held-out: Overall={oa:.1f}% AI={ai_acc:.1f}% Real={real_acc:.1f}%')
    if oa > best_acc:
        best_acc = oa
        for m, key in [(fusion,'fusion'),(spn,'spn'),(freq,'freq')]:
            torch.save(m.state_dict(), os.path.join(SAVE, f'{key}_sdv4_ft_best.pth'))
        log('  🏆 New best saved')
    spn.train(); freq.train(); fusion.train()

# ══════════ 汇总 ══════════
ts = time.strftime('%Y%m%d_%H%M%S')
result = {'model':'TriSigGuard','dataset':'SD v1.4','fine_tune_epochs':EPOCHS,
          'zero_shot':{'overall':38.2,'ai':1.5,'real':99.5},
          'after_finetune':{'overall':best_acc,'best_acc':best_acc},
          'timestamp':time.strftime('%Y-%m-%d %H:%M:%S')}
rp = os.path.join(cfg.RESULT_DIR, f'sd_v1_4_finetune_{ts}.json')
with open(rp,'w') as f: json.dump(result, f, indent=2)
print(f'\n{"="*60}')
print(f'  汇总: SD v1.4 fine-tune')
print(f'{"="*60}')
print(f'  Zero-shot:      overall=38.2% AI=1.5% (from previous eval)')
print(f'  After fine-tune: overall={best_acc:.1f}%')
print(f'  结果保存: {rp}')
print(f'  总耗时: {hms(time.time()-T0)}')
print(f'{"="*60}')
