#!/usr/bin/env python3
"""
TriSigGuard — 跨模型泛化 fine-tune
用 GenImage(BigGAN) 数据 fine-tune 已训练的 P3 模型
每个 epoch 后: 保存全部 3 个权重 + 在 held-out 上评估
"""
import sys, os, time, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import numpy as np

from models import SPNExtractor, MultiScaleDCTAttention, FusionLayer
from models.adapter import WatermarkBranch
import cfg


class GenImageFinetuneDataset(Dataset):
    def __init__(self, genimage_dir, coco_dir, img_size=256,
                 split='train', max_per_class=None, is_eval=False):
        self.img_size = img_size
        self.samples = []
        ai_dir = os.path.join(genimage_dir, split, 'ai')
        if os.path.isdir(ai_dir):
            all_ai = sorted(os.listdir(ai_dir))
            if is_eval:
                ai_files = all_ai
            else:
                split_idx = int(len(all_ai) * 0.8)
                ai_files = all_ai[:split_idx] if split == 'train' else all_ai[split_idx:]
            if max_per_class and len(ai_files) > max_per_class:
                import random; ai_files = random.sample(ai_files, max_per_class)
            ai_files = [os.path.join(ai_dir, f) for f in ai_files]
            self.samples += [(f, 2) for f in ai_files]

        all_real = sorted([f for f in os.listdir(coco_dir)
                          if f.lower().endswith(('.jpg','.png','.jpeg'))])
        if is_eval:
            real_files = all_real
        else:
            split_idx = int(len(all_real) * 0.8)
            real_files = all_real[:split_idx] if split == 'train' else all_real[split_idx:]
        real_files = [os.path.join(coco_dir, f) for f in real_files]
        self.samples += [(f, 0) for f in real_files]

        import random; random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        for retry in range(3):
            path, label = self.samples[idx]
            try:
                img = Image.open(path).convert('RGB')
                img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
                img = np.array(img, dtype=np.float32) / 255.0
                img = torch.from_numpy(img).permute(2, 0, 1)
                break
            except Exception:
                idx = (idx + 1) % len(self.samples)
        else:
            img = torch.full((3, self.img_size, self.img_size), 0.5)
            label = 0
        return {
            'image': img,
            'secret': torch.full((3, self.img_size, self.img_size), 0.5),
            'tamper_mask': torch.zeros(1, self.img_size, self.img_size),
            'verdict': torch.tensor(label, dtype=torch.long),
        }


@torch.no_grad()
def evaluate(wm, spn, freq, fusion, loader, device):
    """在 loader 上评估, 返回准确率"""
    from train import extract_watermark_evidence
    spn.eval(); freq.eval(); fusion.eval()
    cor, tot = 0, 0
    for batch in loader:
        img = batch['image'].to(device)
        sec = batch['secret'].to(device)
        ver = batch['verdict'].to(device)
        if wm is not None:
            _, sn, _, _, q, af = extract_watermark_evidence(wm, img, sec)
        else:
            af = torch.randn(img.size(0), cfg.ACT_FEAT_DIM, device=device)
            q = torch.full((img.size(0),), 0.5, device=device)
            sn = img
        sf, nm = spn(sn)
        ff, _, _ = freq(nm)
        lo, _ = fusion({'active_feat': af, 'quality': q},
                       {'spn_feat': sf, 'pce': nm.std(dim=[1,2,3], keepdim=True)}, ff)
        cor += (lo.argmax(dim=1) == ver).sum().item()
        tot += ver.size(0)
    spn.train(); freq.train(); fusion.train()
    return cor / max(tot, 1) * 100


def main():
    print('=' * 60)
    print('  TriSigGuard — GenImage Fine-Tune')
    print('  每 epoch: 保存权重 + 评估 held-out')
    print('=' * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── 数据 ──
    genimage_dir = '/media/oyp/数据/Projects/DuetGuard/TriSigGuard/data/GenImage/BigGAN'
    ds_train = GenImageFinetuneDataset(genimage_dir, cfg.COCO_TRAIN_DIR,
        img_size=cfg.IMAGE_SIZE, split='train', max_per_class=30000, is_eval=True)
    loader = DataLoader(ds_train, batch_size=cfg.BATCH_SIZE, shuffle=True,
                        num_workers=2, pin_memory=True)

    # 评估集 (从未见过的 held-out)
    ds_eval_ai = GenImageFinetuneDataset(genimage_dir, cfg.COCO_VAL_DIR,
        img_size=cfg.IMAGE_SIZE, split='val', is_eval=True)
    loader_eval = DataLoader(ds_eval_ai, batch_size=cfg.BATCH_SIZE,
                             shuffle=False, num_workers=2)

    print(f'  Train: {len(ds_train)} images, {len(loader)} batches/epoch')
    print(f'  Eval:  {len(ds_eval_ai)} images ({len(loader_eval)} batches)')

    # ── 模型 ──
    from train import extract_watermark_evidence
    wm = WatermarkBranch(cfg.OMNIGUARD_CKPT, device) if os.path.exists(cfg.OMNIGUARD_CKPT) else None
    if wm: wm.eval()

    spn = SPNExtractor(fp_dim=cfg.FP_DIM, base_ch=64, num_blocks=2, expand_ratio=4).to(device)
    freq = MultiScaleDCTAttention(in_ch=64, freq_dim=cfg.FREQ_DIM).to(device)
    fusion = FusionLayer(evidence_dim=cfg.EVIDENCE_DIM, num_classes=cfg.NUM_CLASSES).to(device)

    for name in ['fusion_best_P3', 'spn_best_P3', 'freq_best_P3']:
        p = os.path.join(cfg.SAVE_DIR, f'{name}.pth')
        if os.path.exists(p):
            state = torch.load(p, map_location='cpu', weights_only=True)
            {'fusion': fusion, 'spn': spn, 'freq': freq}[name.split('_')[0]].load_state_dict(state)
    spn.train(); freq.train(); fusion.train()

    # ── 优化器 ──
    opt = torch.optim.AdamW([
        {'params': fusion.parameters(), 'lr': 5e-4},
        {'params': spn.parameters(), 'lr': 5e-5},
        {'params': freq.parameters(), 'lr': 2e-4},
    ], weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))
    ce_loss = torch.nn.CrossEntropyLoss()

    # ── 训练 ──
    epochs = 10
    t_start = time.time()
    zs_biggan = 45.4  # zero-shot baseline
    best_eval = 0

    print(f'\n[Training] {epochs} epochs...\n')
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()

        for batch_idx, batch in enumerate(loader):
            images = batch['image'].to(device)
            secrets = batch['secret'].to(device)
            verdict = batch['verdict'].to(device)
            opt.zero_grad()

            with torch.no_grad():
                if wm is not None:
                    _, snoisy, _, _, quality, active_feat = \
                        extract_watermark_evidence(wm, images, secrets)
                else:
                    active_feat = torch.randn(images.size(0), cfg.ACT_FEAT_DIM, device=device)
                    quality = torch.full((images.size(0),), 0.5, device=device)
                    snoisy = images

            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                spn_feat, noise_map = spn(snoisy)
                pce = noise_map.std(dim=[1,2,3], keepdim=True)
                freq_fp, _, _ = freq(noise_map)
                logits, _ = fusion({'active_feat': active_feat, 'quality': quality},
                                   {'spn_feat': spn_feat, 'pce': pce}, freq_fp)
                loss = ce_loss(logits, verdict)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            epoch_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == verdict).sum().item()
            total += verdict.size(0)

            if batch_idx % 20 == 0:
                acc = correct / max(total, 1) * 100
                etc = (time.time() - t0) / max(1, batch_idx + 1)
                # 本 epoch 剩余 + 剩余 epoch 的估算总剩余
                epoch_remain_s = etc * (len(loader) - batch_idx)
                total_remain_s = epoch_remain_s + etc * len(loader) * (epochs - epoch - 1)
                eta_epoch = time.strftime('%H:%M:%S', time.gmtime(max(0, epoch_remain_s)))
                eta_total = time.strftime('%H:%M:%S', time.gmtime(max(0, total_remain_s)))
                elapsed = time.strftime('%H:%M:%S', time.gmtime(time.time() - t0))
                print(f'  [{time.strftime("%H:%M:%S")}] '
                      f'E{epoch+1}/{epochs} B{batch_idx}/{len(loader)} '
                      f'Loss:{loss.item():.3f} Acc:{acc:.0f}% '
                      f'+{elapsed} E:(epoch){eta_epoch}/(total){eta_total}')

        epoch_acc = correct / max(total, 1) * 100
        epoch_time = time.strftime('%H:%M:%S', time.gmtime(time.time() - t0))
        total_time = time.strftime('%H:%M:%S', time.gmtime(time.time() - t_start))
        print(f'\n>>> Epoch {epoch+1}/{epochs} | '
              f'Train Loss:{epoch_loss/len(loader):.4f} Train Acc:{epoch_acc:.1f}% | '
              f'{epoch_time} | Total:{total_time}')

        # 保存权重
        torch.save(fusion.state_dict(), os.path.join(cfg.SAVE_DIR, f'fusion_finetune_epoch{epoch+1}.pth'))
        torch.save(spn.state_dict(),    os.path.join(cfg.SAVE_DIR, f'spn_finetune_epoch{epoch+1}.pth'))
        torch.save(freq.state_dict(),   os.path.join(cfg.SAVE_DIR, f'freq_finetune_epoch{epoch+1}.pth'))

        # ── Held-out 评估 ──
        print(f'  Evaluating on held-out ({len(ds_eval_ai)} images)...')
        eval_acc = evaluate(wm, spn, freq, fusion, loader_eval, device)
        imp = eval_acc - zs_biggan
        best_eval = max(best_eval, eval_acc)
        print(f'  >>> Held-out ACC: {eval_acc:.1f}% (zero-shot: {zs_biggan:.1f}%, 提升: +{imp:.1f}%)')
        if eval_acc >= best_eval:
            torch.save(fusion.state_dict(), os.path.join(cfg.SAVE_DIR, f'fusion_finetune_best.pth'))
            torch.save(spn.state_dict(),    os.path.join(cfg.SAVE_DIR, f'spn_finetune_best.pth'))
            torch.save(freq.state_dict(),   os.path.join(cfg.SAVE_DIR, f'freq_finetune_best.pth'))
            print(f'  🏆 New best! Saved as *_finetune_best.pth')
        print()

    # 最终保存
    for name, mod in [('fusion', fusion), ('spn', spn), ('freq', freq)]:
        torch.save(mod.state_dict(), os.path.join(cfg.SAVE_DIR, f'{name}_finetune_final.pth'))

    total_hms = time.strftime('%H:%M:%S', time.gmtime(time.time() - t_start))
    print(f'{"="*60}')
    print(f'  Fine-tune 完成! Total: {total_hms} | Best held-out ACC: {best_eval:.1f}%')
    print(f'  (zero-shot baseline: {zs_biggan:.1f}%)')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
