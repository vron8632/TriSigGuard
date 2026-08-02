#!/usr/bin/env python3
"""
TriSigGuard 评估脚本
评估: 跨模型泛化、JPEG 鲁棒性、消融实验
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from PIL import Image
import io

from models import SPNExtractor, MultiScaleDCTAttention, FusionLayer
from models.adapter import WatermarkBranch
from data.dataset import GenImageDataset, CrossModelEvalDataset, JointTrainDataset
import cfg

# 便捷引用
SAVE_DIR = cfg.SAVE_DIR
RESULT_DIR = cfg.RESULT_DIR
FP_DIM = cfg.FP_DIM
FREQ_DIM = cfg.FREQ_DIM
ACT_FEAT_DIM = cfg.ACT_FEAT_DIM
NUM_CLASSES = cfg.NUM_CLASSES
EVIDENCE_DIM = cfg.EVIDENCE_DIM
COCO_VAL_DIR = cfg.COCO_VAL_DIR
GENIMAGE_DIR = cfg.GENIMAGE_DIR
IMAGE_SIZE = cfg.IMAGE_SIZE
BATCH_SIZE = cfg.BATCH_SIZE
OMNIGUARD_CKPT = cfg.OMNIGUARD_CKPT
FP16 = cfg.FP16


def load_trained_model(device, phase='P3'):
    """加载已训练的三支柱模型"""
    from train import extract_watermark_evidence

    # OmniGuard
    wm_ckpt = OMNIGUARD_CKPT
    if os.path.exists(wm_ckpt):
        wm = WatermarkBranch(wm_ckpt, device)
    else:
        wm = None

    # SPN
    spn = SPNExtractor(fp_dim=FP_DIM, base_ch=64, num_blocks=2, expand_ratio=4).to(device)
    spn_ckpt = os.path.join(SAVE_DIR, f'spn_best_{phase}.pth')
    if os.path.exists(spn_ckpt):
        spn.load_state_dict(torch.load(spn_ckpt, map_location='cpu', weights_only=True))
        print(f'[SPN] Loaded from {spn_ckpt}')
    spn.eval()

    # Freq
    freq_branch = MultiScaleDCTAttention(in_ch=64, freq_dim=FREQ_DIM).to(device)
    freq_ckpt = os.path.join(SAVE_DIR, f'freq_best_{phase}.pth')
    if os.path.exists(freq_ckpt):
        freq_branch.load_state_dict(torch.load(freq_ckpt, map_location='cpu', weights_only=True))
        print(f'[Freq] Loaded from {freq_ckpt}')
    freq_branch.eval()

    # Fusion
    fusion = FusionLayer(evidence_dim=EVIDENCE_DIM, num_classes=NUM_CLASSES).to(device)
    fusion_ckpt = os.path.join(SAVE_DIR, f'fusion_best_{phase}.pth')
    if os.path.exists(fusion_ckpt):
        fusion.load_state_dict(torch.load(fusion_ckpt, map_location='cpu', weights_only=True))
        print(f'[Fusion] Loaded from {fusion_ckpt}')
    fusion.eval()

    return wm, spn, freq_branch, fusion


def jpeg_compress(images, quality=75):
    """可微分的 JPEG 压缩（通过 PIL 近似）"""
    B, C, H, W = images.shape
    results = []
    for i in range(B):
        # [0,1] -> [0,255] uint8
        img = (images[i].cpu().permute(1,2,0).numpy() * 0.5 + 0.5) * 255
        img = np.clip(img, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format='JPEG', quality=quality)
        buf.seek(0)
        degraded = np.array(Image.open(buf)) / 127.5 - 1.0
        results.append(torch.from_numpy(degraded).permute(2,0,1).float())
    return torch.stack(results).to(images.device)


@torch.no_grad()
def evaluate_model(wm, spn, freq_branch, fusion, loader, device, attack_fn=None):
    """评估模型在数据集上的性能"""
    preds, labels, uncertainties = [], [], []
    times = []

    for batch in loader:
        images = batch['image'].to(device)
        secrets = batch['secret'].to(device)
        verdict = batch['verdict'].to(device)

        # 可选攻击
        if attack_fn is not None:
            images = attack_fn(images)

        t0 = time.time()

        # Active
        _, snoisy, rec, diff_active, quality, active_feat = \
            extract_watermark_evidence_fast(wm, images, secrets)

        # SPN
        spn_feat, noise_map = spn(snoisy)
        pce = noise_map.std(dim=[1, 2, 3], keepdim=True)

        # Freq
        freq_fp, _, _ = freq_branch(noise_map)

        # Fusion
        active_ev = {'active_feat': active_feat, 'quality': quality}
        passive_ev = {'spn_feat': spn_feat, 'pce': pce}
        logits, uncertainty = fusion(active_ev, passive_ev, freq_fp)

        times.append(time.time() - t0)

        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)

        preds.append(pred.cpu())
        labels.append(verdict.cpu())
        uncertainties.append(uncertainty.cpu())

    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    uncertainties = torch.cat(uncertainties).numpy()
    avg_time = np.mean(times)

    acc = accuracy_score(labels, preds)
    # 二分类 AUC (将 label>0 视为伪造)
    if len(np.unique(labels > 0)) > 1:
        auc = roc_auc_score(labels > 0, preds > 0)
    else:
        auc = float('nan')

    return {
        'accuracy': float(acc),
        'auc': float(auc),
        'avg_time_ms': float(avg_time * 1000),
        'uncertainty_mean': float(uncertainties.mean()),
        'n_samples': len(labels),
    }


@torch.no_grad()
def extract_watermark_evidence_fast(wm, images, secrets):
    """快速提取水印证据（无梯度版本）"""
    from train import extract_watermark_evidence
    return extract_watermark_evidence(wm, images, secrets)


def run_evaluation(args):
    """运行完整评估"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    phase = args.get('phase', 'P3')

    print(f'\n{"="*60}')
    print(f'  TriSigGuard Evaluation (phase={phase})')
    print(f'  Device: {device}')
    print(f'{"="*60}')

    # 加载模型
    from train import extract_watermark_evidence as ewe
    global extract_watermark_evidence_fast
    extract_watermark_evidence_fast = ewe

    wm, spn, freq_branch, fusion = load_trained_model(device, phase)
    if wm is None:
        print('[WARNING] No OmniGuard, using mock watermark branch')

    results = {}

    # ── E1: COCO 评估 ──
    print('\n--- E1: COCO Baseline ---')
    ds = JointTrainDataset(COCO_VAL_DIR, img_size=256, num_samples=500,
                            dataset_type='coco')
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)
    res = evaluate_model(wm, spn, freq_branch, fusion, loader, device)
    results['coco'] = res
    print(f'  Accuracy: {res["accuracy"]*100:.1f}% | '
          f'AUC: {res["auc"]*100:.1f}% | '
          f'Latency: {res["avg_time_ms"]:.1f}ms')

    # ── E2: GenImage 跨模型评估 ──
    if os.path.exists(GENIMAGE_DIR):
        print('\n--- E2: GenImage Cross-Model Evaluation ---')
        generators = ['Midjourney', 'SD_V1.4', 'SD_V1.5', 'ADM',
                       'GLIDE', 'Wukong', 'VQDM', 'BigGAN']
        gen_results = {}
        for gen in generators:
            ds = GenImageDataset(GENIMAGE_DIR, generator=gen, split='val')
            if len(ds) == 0:
                continue
            loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)
            res = evaluate_model(wm, spn, freq_branch, fusion, loader, device)
            gen_results[gen] = res
            print(f'  {gen:15s}: ACC={res["accuracy"]*100:.1f}% AUC={res["auc"]*100:.2f}%')

        # 平均跨模型性能
        accs = [r['accuracy'] for r in gen_results.values()]
        results['genimage'] = {
            'per_generator': gen_results,
            'mean_accuracy': float(np.mean(accs)),
            'std_accuracy': float(np.std(accs)),
        }
        print(f'  --- Cross-Model Avg: {np.mean(accs)*100:.1f}% ± {np.std(accs)*100:.1f}%')

    # ── E3: JPEG 鲁棒性 ──
    print('\n--- E3: JPEG Robustness ---')
    ds = JointTrainDataset(COCO_VAL_DIR, img_size=256, num_samples=200,
                            dataset_type='coco')
    for q in [95, 75, 50, 30]:
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2)
        res = evaluate_model(wm, spn, freq_branch, fusion, loader, device,
                            attack_fn=lambda x, q=q: jpeg_compress(x, q))
        results[f'jpeg_q{q}'] = res
        print(f'  JPEG q={q}: ACC={res["accuracy"]*100:.1f}%')

    # ── E4: 消融研究 ──
    print('\n--- E4: Ablation Study ---')

    # 使用完整融合层 + 各分支置零来测试贡献度
    loader_ab = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2)

    for ablation_name, zero_freq, zero_spn, zero_wm in [
        ('full',          False, False, False),
        ('wo_freq',       True,  False, False),
        ('wo_spn',        False, True,  False),
        ('wo_watermark',  False, False, True),
    ]:
        preds, lbls = [], []
        for batch in loader_ab:
            images = batch['image'].to(device)
            secrets = batch['secret'].to(device)
            verdict = batch['verdict'].to(device)

            # 主动分支
            if zero_wm:
                active_feat = torch.randn(images.size(0), ACT_FEAT_DIM, device=device)
                quality = torch.full((images.size(0),), 0.5, device=device)
                spn_input = images  # 无水印时用原图
            else:
                with torch.no_grad():
                    _, snoisy, rec, diff_active, quality, active_feat = \
                        extract_watermark_evidence_fast(wm, images, secrets)
                spn_input = snoisy

            # SPN 分支
            if zero_spn:
                spn_feat = torch.zeros(images.size(0), FP_DIM, device=device)
                pce = torch.zeros(images.size(0), 1, device=device)
                noise_map_for_freq = torch.zeros(images.size(0), 64, IMAGE_SIZE, IMAGE_SIZE, device=device)
            else:
                spn_feat, noise_map_for_freq = spn(spn_input)
                pce = noise_map_for_freq.std(dim=[1, 2, 3], keepdim=True)

            # 频域分支
            if zero_freq:
                freq_fp = torch.zeros(images.size(0), FREQ_DIM, device=device)
            else:
                freq_fp, _, _ = freq_branch(noise_map_for_freq)

            active_ev = {'active_feat': active_feat, 'quality': quality}
            passive_ev = {'spn_feat': spn_feat, 'pce': pce}
            logits, _ = fusion(active_ev, passive_ev, freq_fp)
            preds.append(logits.argmax(dim=1).cpu())
            lbls.append(verdict.cpu())

        preds = torch.cat(preds).numpy()
        lbls = torch.cat(lbls).numpy()
        acc = accuracy_score(lbls, preds)
        results[f'ablation_{ablation_name}'] = {'accuracy': float(acc)}
        print(f'  {ablation_name:20s}: ACC={acc*100:.1f}%')

    # ── 结果保存 ──
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    result_path = os.path.join(RESULT_DIR, f'eval_{phase}_{timestamp}.json')
    with open(result_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'\n[Save] Results saved to {result_path}')
    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', default='P3', choices=['P0', 'P3', 'FULL'])
    args = parser.parse_args()
    run_evaluation({'phase': args.phase})
