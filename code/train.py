#!/usr/bin/env python3
"""
TriSigGuard 三支柱联合训练
阶段: P0=快速验证, P3=三支柱联合训练, FULL=跨模型全量训练
支持断点续训，每阶段结果独立保存
"""
import sys, os, time, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from models import SPNExtractor, MultiScaleDCTAttention, FusionLayer
from models.adapter import WatermarkBranch
from data.dataset import JointTrainDataset, GenImageDataset, CrossModelEvalDataset
from losses import TriSigGuardLoss
import cfg

PHASE = cfg.PHASE
BATCH_SIZE = cfg.BATCH_SIZE
FP16 = cfg.FP16
IMAGE_SIZE = cfg.IMAGE_SIZE
SAVE_DIR = cfg.SAVE_DIR
LOG_DIR = cfg.LOG_DIR
OMNIGUARD_CKPT = cfg.OMNIGUARD_CKPT
SPN_CKPT = cfg.SPN_CKPT
FP_DIM = cfg.FP_DIM
FREQ_DIM = cfg.FREQ_DIM
ACT_FEAT_DIM = cfg.ACT_FEAT_DIM
NUM_CLASSES = cfg.NUM_CLASSES
EVIDENCE_DIM = cfg.EVIDENCE_DIM
COCO_TRAIN_DIR = cfg.COCO_TRAIN_DIR
COCO_VAL_DIR = cfg.COCO_VAL_DIR
GENIMAGE_DIR = cfg.GENIMAGE_DIR
LR_SPN = cfg.LR_SPN
LR_FUSION = cfg.LR_FUSION
LR_FREQ = cfg.LR_FREQ
WEIGHT_DECAY = cfg.WEIGHT_DECAY
GRAD_CLIP_NORM = cfg.GRAD_CLIP_NORM
LAMBDA_QUAL = cfg.LAMBDA_QUAL
LAMBDA_FP = cfg.LAMBDA_FP
LAMBDA_CONSIST = cfg.LAMBDA_CONSIST
LAMBDA_FREQ = cfg.LAMBDA_FREQ
RESUME = cfg.RESUME
EPOCHS_P0 = cfg.EPOCHS_P0
EPOCHS_P3 = cfg.EPOCHS_P3
EPOCHS_FULL = cfg.EPOCHS_FULL


def build_model(device, phase):
    """构建三支柱模型"""
    ckpt = OMNIGUARD_CKPT
    if not os.path.exists(ckpt):
        print(f'[WARNING] OmniGuard checkpoint not found: {ckpt}')
        print('Using mock watermark branch for testing')
        wm = None
    else:
        wm = WatermarkBranch(ckpt, device)
        wm.eval()

    spn = SPNExtractor(fp_dim=FP_DIM, base_ch=64, num_blocks=2, expand_ratio=4).to(device)
    if os.path.exists(SPN_CKPT):
        spn.load_state_dict(torch.load(SPN_CKPT, map_location='cpu', weights_only=True))
        print(f'  [SPN] Loaded pretrained from {SPN_CKPT}')

    if phase in ('P3', 'FULL'):
        for p in spn.parameters():
            p.requires_grad = True
        spn.train()
        print(f'  [SPN] UNFROZEN (trainable)')
    else:
        for p in spn.parameters():
            p.requires_grad = False
        spn.eval()

    freq_branch = MultiScaleDCTAttention(in_ch=64, freq_dim=FREQ_DIM).to(device)
    if phase in ('P3', 'FULL'):
        freq_branch.train()
        print(f'  [Freq] Trainable')

    fusion = FusionLayer(evidence_dim=EVIDENCE_DIM, num_classes=NUM_CLASSES).to(device)

    if RESUME and phase in ('P3', 'FULL'):
        ckpt_files = sorted(glob.glob(os.path.join(SAVE_DIR, f'trisigguard_{phase}_epoch*.pth')))
        if ckpt_files:
            latest_ckpt = ckpt_files[-1]
            ckpt_data = torch.load(latest_ckpt, map_location='cpu', weights_only=True)
            fusion.load_state_dict(ckpt_data['fusion'])
            spn.load_state_dict(ckpt_data['spn'])
            freq_branch.load_state_dict(ckpt_data['freq_branch'])
            epoch = ckpt_data['epoch']
            print(f'  [RESUME] Loaded checkpoint epoch {epoch} from {os.path.basename(latest_ckpt)}')
        else:
            print(f'  [RESUME] No checkpoint found, starting from scratch')

    return wm, spn, freq_branch, fusion


def build_optimizers(spn, freq_branch, fusion, phase):
    params = [{'params': fusion.parameters(), 'lr': LR_FUSION}]
    if phase in ('P3', 'FULL'):
        params.append({'params': spn.parameters(), 'lr': LR_SPN})
        params.append({'params': freq_branch.parameters(), 'lr': LR_FREQ})
    return torch.optim.AdamW(params, weight_decay=WEIGHT_DECAY)


@torch.no_grad()
def extract_watermark_evidence(wm, images, secrets):
    if wm is None:
        B = images.size(0)
        diff_map = torch.randn(B, 3, IMAGE_SIZE, IMAGE_SIZE, device=images.device)
        active_feat = torch.randn(B, ACT_FEAT_DIM, device=images.device)
        quality = torch.full((B,), 0.9, device=images.device)
        stego = images.clone()
        recovered = torch.zeros_like(images)
        return stego, images, recovered, diff_map, quality, active_feat

    stego, stego_noisy, recovered = wm.forward(images, secrets, apply_noise=True)
    diff_map = (recovered - secrets).abs()
    quality = 1.0 - diff_map.mean(dim=[1, 2, 3])
    quality = quality.clamp(0, 1)
    active_feat = torch.nn.functional.adaptive_avg_pool2d(diff_map, (8, 8))
    active_feat = active_feat.reshape(images.size(0), -1)
    return stego, stego_noisy, recovered, diff_map, quality, active_feat


def train_epoch(loader, wm, spn, freq_branch, fusion, opt, criterion,
                scaler, device, epoch, writer, global_step, phase):
    if phase in ('P3', 'FULL'):
        spn.train()
        freq_branch.train()
    fusion.train()

    total_loss = 0.0
    correct = 0
    total = 0
    n_batches = 0
    t0 = time.time()

    for batch in loader:
        images = batch['image'].to(device)
        secrets = batch['secret'].to(device)
        tamper_mask = batch['tamper_mask'].to(device)
        verdict = batch['verdict'].to(device)

        opt.zero_grad()

        with torch.no_grad():
            stego, snoisy, rec, diff_active, quality, active_feat = \
                extract_watermark_evidence(wm, images, secrets)

        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda' and FP16)):
            spn_ref_feat, noise_map_clean = spn(images)
            spn_feat, noise_map = spn(snoisy)
            pce = noise_map.std(dim=[1, 2, 3], keepdim=True)

            freq_fp, freq_alpha, freq_logit = freq_branch(noise_map)

            active_ev = {'active_feat': active_feat, 'quality': quality}
            passive_ev = {'spn_feat': spn_feat, 'pce': pce}
            logits, uncertainty = fusion(active_ev, passive_ev, freq_fp)

            outputs = {
                'stego': stego, 'recovered_secret': rec,
                'diff_map_active': diff_active,
                'spn_feat': spn_feat, 'noise_map': noise_map,
                'freq_fp': freq_fp, 'freq_logit': freq_logit, 'freq_alpha': freq_alpha,
                'fusion_logits': logits, 'uncertainty': uncertainty,
            }
            targets = {
                'cover': images, 'secret': secrets,
                'spn_ref': spn_ref_feat,
                'tamper_mask': tamper_mask, 'verdict': verdict,
            }
            losses = criterion(outputs, targets)

            # 计算准确率
            pred = logits.argmax(dim=1)
            correct += (pred == verdict).sum().item()
            total += verdict.size(0)

        scaler.scale(losses['L_total']).backward()
        if GRAD_CLIP_NORM > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                list(spn.parameters()) + list(fusion.parameters()) + list(freq_branch.parameters()),
                GRAD_CLIP_NORM)
        scaler.step(opt)
        scaler.update()

        total_loss += losses['L_total'].item()
        n_batches += 1

        if global_step % 20 == 0:
            batch_acc = (correct / max(total, 1)) * 100
            etc = (time.time() - t0) / max(1, global_step - (epoch * len(loader)))
            remaining_s = etc * (len(loader) * (phase_epochs(phase) - epoch) - global_step)
            eta_hms = time.strftime('%H:%M:%S', time.gmtime(max(0, remaining_s)))
            elapsed_hms = time.strftime('%H:%M:%S', time.gmtime(time.time() - t0))
            print(f'  [{time.strftime("%H:%M:%S")}] Step {global_step:5d} | '
                  f'Loss:{losses["L_total"].item():.3f} | '
                  f'Acc:{batch_acc:.0f}% | '
                  f'CE:{losses["L_fusion"].item():.3f} FP:{losses["L_fp"].item():.3f} '
                  f'Freq:{losses["L_freq"].item():.3f} | '
                  f'+{elapsed_hms} ETA:{eta_hms}')
            writer.add_scalar('train/L_total', losses['L_total'].item(), global_step)
            writer.add_scalar('train/L_fusion', losses['L_fusion'].item(), global_step)
            writer.add_scalar('train/L_fp', losses['L_fp'].item(), global_step)
            writer.add_scalar('train/L_freq', losses['L_freq'].item(), global_step)
            writer.add_scalar('train/L_consist', losses['L_consist'].item(), global_step)

        global_step += 1

    epoch_acc = (correct / max(total, 1)) * 100
    return total_loss / max(n_batches, 1), global_step, epoch_acc


def phase_epochs(phase):
    return {'P0': EPOCHS_P0, 'P3': EPOCHS_P3, 'FULL': EPOCHS_FULL}.get(phase, 50)


def main():
    print('=' * 60)
    print(f'  TriSigGuard v1.0 — 三支柱联合训练')
    print(f'  Phase: {PHASE} | Device: cuda' if torch.cuda.is_available()
          else f'  Phase: {PHASE} | Device: CPU (slower)')
    print(f'  Epochs: {phase_epochs(PHASE)} | Batch: {BATCH_SIZE} | FP16: {FP16}')
    print(f'  Evidence dim: {EVIDENCE_DIM} '
          f'(act={ACT_FEAT_DIM} + spn={FP_DIM} + freq={FREQ_DIM} + 2)')
    print('=' * 60)

    if PHASE == 'FULL' and os.path.exists(GENIMAGE_DIR):
        print(f'[Data] Using GenImage: {GENIMAGE_DIR}')
        ds = JointTrainDataset(GENIMAGE_DIR, img_size=IMAGE_SIZE,
                                num_samples=50000, dataset_type='genimage',
                                tamper_prob=0.3)
    else:
        print(f'[Data] Using COCO: {COCO_TRAIN_DIR}')
        n = 500 if PHASE == 'P0' else 10000
        ds = JointTrainDataset(COCO_TRAIN_DIR, img_size=IMAGE_SIZE,
                                num_samples=n, dataset_type='coco')

    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=2, pin_memory=True, drop_last=True)
    print(f'[Data] {len(ds)} images, {len(loader)} batches/epoch')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    wm, spn, freq_branch, fusion = build_model(device, PHASE)

    t_params = sum(p.numel() for p in fusion.parameters() if p.requires_grad)
    t_params += sum(p.numel() for p in spn.parameters() if p.requires_grad)
    t_params += sum(p.numel() for p in freq_branch.parameters() if p.requires_grad)
    print(f'[Model] Trainable params: {t_params:,}')

    criterion = TriSigGuardLoss(
        lambda_qual=LAMBDA_QUAL, lambda_fp=LAMBDA_FP,
        lambda_consist=LAMBDA_CONSIST, lambda_freq=LAMBDA_FREQ)
    opt = build_optimizers(spn, freq_branch, fusion, PHASE)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda' and FP16))
    writer = SummaryWriter(os.path.join(LOG_DIR, f'trisigguard_{PHASE}'))

    start_epoch = 0
    best_loss = float('inf')
    if RESUME and PHASE in ('P3', 'FULL'):
        ckpt_files = sorted(glob.glob(os.path.join(SAVE_DIR, f'trisigguard_{PHASE}_epoch*.pth')))
        if ckpt_files:
            latest_ckpt = ckpt_files[-1]
            ckpt_data = torch.load(latest_ckpt, map_location='cpu', weights_only=True)
            start_epoch = ckpt_data['epoch']
            opt.load_state_dict(ckpt_data['optimizer'])
            scaler.load_state_dict(ckpt_data['scaler'])
            best_loss = ckpt_data.get('best_loss', float('inf'))
            print(f'[RESUME] Restored optimizer, continuing from epoch {start_epoch}')

    total_epochs = phase_epochs(PHASE)
    global_step = start_epoch * len(loader)
    t_start = time.time()

    print(f'\n[Training] Starting from epoch {start_epoch+1}/{total_epochs}...')
    for epoch in range(start_epoch, total_epochs):
        epoch_t0 = time.time()
        avg_loss, global_step, epoch_acc = train_epoch(
            loader, wm, spn, freq_branch, fusion, opt, criterion, scaler,
            device, epoch, writer, global_step, PHASE,
        )
        epoch_time = time.time() - epoch_t0
        elapsed = (time.time() - t_start) / 60
        epoch_hms = time.strftime('%H:%M:%S', time.gmtime(epoch_time))
        total_hms = time.strftime('%H:%M:%S', time.gmtime(time.time() - t_start))

        print(f'\n>>> Epoch {epoch+1:3d}/{total_epochs} | '
              f'Loss:{avg_loss:.3f} | Acc:{epoch_acc:.1f}% | '
              f'{epoch_hms} | Total:{total_hms}\n')

        writer.add_scalar('epoch/loss', avg_loss, epoch)
        writer.add_scalar('epoch/accuracy', epoch_acc, epoch)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(fusion.state_dict(),
                       os.path.join(SAVE_DIR, f'fusion_best_{PHASE}.pth'))
            torch.save(spn.state_dict(),
                       os.path.join(SAVE_DIR, f'spn_best_{PHASE}.pth'))
            torch.save(freq_branch.state_dict(),
                       os.path.join(SAVE_DIR, f'freq_best_{PHASE}.pth'))
            print(f'  [Save] New best model (loss={avg_loss:.4f})')

        if (epoch + 1) % 5 == 0 or epoch == total_epochs - 1:
            ckpt_path = os.path.join(SAVE_DIR, f'trisigguard_{PHASE}_epoch{epoch+1:03d}.pth')
            torch.save({
                'epoch': epoch + 1,
                'fusion': fusion.state_dict(),
                'spn': spn.state_dict(),
                'freq_branch': freq_branch.state_dict(),
                'optimizer': opt.state_dict(),
                'scaler': scaler.state_dict(),
                'best_loss': best_loss,
                'phase': PHASE,
            }, ckpt_path)
            print(f'  [Checkpoint] Saved to {os.path.basename(ckpt_path)}')

        ckpt_files = sorted(glob.glob(os.path.join(SAVE_DIR, f'trisigguard_{PHASE}_epoch*.pth')))
        for f in ckpt_files[:-3]:
            os.remove(f)

    torch.save(fusion.state_dict(), os.path.join(SAVE_DIR, f'fusion_final_{PHASE}.pth'))
    torch.save(spn.state_dict(), os.path.join(SAVE_DIR, f'spn_final_{PHASE}.pth'))
    torch.save(freq_branch.state_dict(), os.path.join(SAVE_DIR, f'freq_final_{PHASE}.pth'))
    writer.close()

    total_time_hms = time.strftime('%H:%M:%S', time.gmtime(time.time() - t_start))
    print(f'\n{"="*60}')
    print(f'  Training complete! Total: {total_time_hms}')
    print(f'  Best loss: {best_loss:.4f}')
    print(f'{"="*60}')
    return best_loss


if __name__ == '__main__':
    # 允许通过命令行参数覆盖 cfg.PHASE
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=str, default=None,
                        choices=['P0', 'P3', 'FULL', None],
                        help='Override cfg.PHASE')
    args = parser.parse_args()
    if args.phase is not None:
        cfg.PHASE = args.phase
        # 重新加载全局引用
        global_vars = globals()
        global_vars['PHASE'] = args.phase
    main()
