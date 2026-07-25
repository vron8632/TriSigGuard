#!/usr/bin/env python3
"""
SPN 对比预训练 — 复用 apjf_src/train_spn.py 逻辑
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torch.utils.data import DataLoader, Dataset
import numpy as np
from PIL import Image

from models.spn_extractor import SPNExtractor
import cfg

COCO_TRAIN_DIR = cfg.COCO_TRAIN_DIR
IMAGE_SIZE = cfg.IMAGE_SIZE
FP_DIM = cfg.FP_DIM
SPN_PRETRAIN_EPOCHS = cfg.SPN_PRETRAIN_EPOCHS
SPN_PRETRAIN_BATCH = cfg.SPN_PRETRAIN_BATCH
SPN_PRETRAIN_LR = cfg.SPN_PRETRAIN_LR
WEIGHT_DECAY = cfg.WEIGHT_DECAY
SPN_CKPT = cfg.SPN_CKPT


class ContrastiveDataset(Dataset):
    """SPN 对比学习数据集: 正样本=同一图+固定噪声, 负样本=不同图"""
    def __init__(self, root_dir, img_size=256, num_samples=10000, noise_std=0.01):
        self.img_size = img_size
        self.noise_std = noise_std
        self.files = [os.path.join(root_dir, f) for f in sorted(os.listdir(root_dir))
                      if f.lower().endswith(('.jpg','.png','.jpeg'))]
        if num_samples and num_samples < len(self.files):
            idx = np.random.choice(len(self.files), num_samples, replace=False)
            self.files = [self.files[i] for i in idx]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        img = np.array(img, dtype=np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)

        # 正样本: +固定噪声
        noise = torch.randn_like(img) * self.noise_std
        img_pos = img + noise

        return {'anchor': img, 'positive': img_pos}

    @staticmethod
    def collate_fn(batch):
        anchors = torch.stack([b['anchor'] for b in batch])
        positives = torch.stack([b['positive'] for b in batch])
        return anchors, positives


class InfoNCELoss(torch.nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.t = temperature

    def forward(self, anchor_feat, pos_feat):
        # L2 归一化
        af = torch.nn.functional.normalize(anchor_feat, dim=1)
        pf = torch.nn.functional.normalize(pos_feat, dim=1)

        # 相似度矩阵
        sim = af @ pf.T / self.t
        labels = torch.arange(af.size(0), device=af.device)
        loss = torch.nn.functional.cross_entropy(sim, labels)
        return loss


def main():
    print('=' * 60)
    print('  SPN Contrastive Pretraining')
    print(f'  Data: {COCO_TRAIN_DIR}')
    print(f'  Epochs: {SPN_PRETRAIN_EPOCHS} | Batch: {SPN_PRETRAIN_BATCH}')
    print('=' * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'  Device: {device}')

    # 数据
    ds = ContrastiveDataset(COCO_TRAIN_DIR, img_size=SPN_PRETRAIN_IMG_SIZE, num_samples=10000)
    loader = DataLoader(ds, batch_size=SPN_PRETRAIN_BATCH, shuffle=True,
                        num_workers=2, pin_memory=True,
                        collate_fn=ContrastiveDataset.collate_fn)
    print(f'  Dataset: {len(ds)} pairs, {len(loader)} batches/epoch')

    # 模型
    spn = SPNExtractor(fp_dim=FP_DIM, base_ch=64, num_blocks=2).to(device)
    spn.train()
    print(f'  SPN params: {sum(p.numel() for p in spn.parameters()):,}')

    # 优化器
    opt = torch.optim.AdamW(spn.parameters(), lr=SPN_PRETRAIN_LR, weight_decay=WEIGHT_DECAY)
    criterion = InfoNCELoss(temperature=0.07)

    # 训练
    t_start = time.time()
    best_loss = float('inf')
    for epoch in range(SPN_PRETRAIN_EPOCHS):
        epoch_loss = 0.0
        epoch_t0 = time.time()

        for batch_idx, (anchors, positives) in enumerate(loader):
            anchors = anchors.to(device)
            positives = positives.to(device)

            opt.zero_grad()
            anchor_fp, _ = spn(anchors)
            pos_fp, _ = spn(positives)
            loss = criterion(anchor_fp, pos_fp)
            loss.backward()
            opt.step()

            epoch_loss += loss.item()

            if batch_idx % 20 == 0:
                etc = (time.time() - epoch_t0) / max(1, batch_idx + 1)
                remaining = etc * (len(loader) - batch_idx)
                print(f'  [{time.strftime("%H:%M:%S")}] '
                      f'E{epoch+1:3d}/{SPN_PRETRAIN_EPOCHS} '
                      f'Batch {batch_idx:4d}/{len(loader)} '
                      f'Loss: {loss.item():.4f} '
                      f'ETA: {remaining:.0f}s')

        avg_loss = epoch_loss / len(loader)
        epoch_time = time.time() - epoch_t0
        elapsed = (time.time() - t_start) / 60

        print(f'\n>>> Epoch {epoch+1:3d}/{SPN_PRETRAIN_EPOCHS} | '
              f'Loss: {avg_loss:.4f} | '
              f'Time: {epoch_time:.0f}s | Total: {elapsed:.1f}m\n')

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(spn.state_dict(), SPN_CKPT)
            print(f'  [Save] New best model -> {SPN_CKPT}')

    # 最终保存
    torch.save(spn.state_dict(), SPN_CKPT)
    total_time = (time.time() - t_start) / 60
    print(f'\nDone! Total: {total_time:.1f}m | Best loss: {best_loss:.4f}')
    print(f'Model saved to: {SPN_CKPT}')


if __name__ == '__main__':
    main()
