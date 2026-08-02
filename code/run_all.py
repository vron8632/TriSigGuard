#!/usr/bin/env python3
"""
TriSigGuard — 一键运行实验
用法: python run_all.py [--phase P0|P3|FULL]

流程:
  1. SPN 预训练 (如有需要)
  2. 三支柱联合训练
  3. 跨模型评估
  4. JPEG 鲁棒性评估
  5. 消融研究

断点续训: 每 5 epoch 自动保存 checkpoint，重新运行会自动恢复
"""
import sys, os, time, argparse, json, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg

# 便捷引用
SAVE_DIR = cfg.SAVE_DIR
RESULT_DIR = cfg.RESULT_DIR
LOG_DIR = cfg.LOG_DIR
COCO_TRAIN_DIR = cfg.COCO_TRAIN_DIR
COCO_VAL_DIR = cfg.COCO_VAL_DIR
GENIMAGE_DIR = cfg.GENIMAGE_DIR
AIGC_DIR = cfg.AIGC_DIR
CASIA_DIR = cfg.CASIA_DIR
COLUMBIA_DIR = cfg.COLUMBIA_DIR
OMNIGUARD_CKPT = cfg.OMNIGUARD_CKPT
SPN_CKPT = cfg.SPN_CKPT


def log(msg):
    print(f'\n[{time.strftime("%H:%M:%S")}] {"="*60}')
    print(f'  {msg}')
    print(f'{"="*60}\n')


def run_cmd(cmd, desc=''):
    """运行命令并实时输出"""
    log(f'Running: {desc or cmd}')
    print(f'  $ {cmd}')
    t0 = time.time()
    result = subprocess.run(cmd, shell=True, capture_output=False, text=True)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f'\n[ERROR] Command failed with return code {result.returncode} '
              f'after {elapsed:.0f}s')
        sys.exit(result.returncode)
    print(f'\n  [OK] Completed in {elapsed:.0f}s')
    return result


def check_data():
    """检查数据可用性"""
    log('Checking data availability')
    checks = [
        ('COCO train', COCO_TRAIN_DIR),
        ('COCO val', COCO_VAL_DIR),
        ('GenImage', GENIMAGE_DIR),
        ('AIGC Test', AIGC_DIR),
        ('CASIA', CASIA_DIR),
        ('Columbia', COLUMBIA_DIR),
        ('OmniGuard', OMNIGUARD_CKPT),
    ]
    all_ok = True
    for name, path in checks:
        exists = os.path.exists(path)
        print(f'  {"✅" if exists else "❌"} {name}: {path}')
        if not exists:
            all_ok = False
    return all_ok


def step_spn_pretrain(phase='P0'):
    """Step 1: SPN 预训练 (P0/P3 跳过, 仅在 --spn-only 模式执行)"""
    if phase in ('P0', 'P3'):
        log(f'{phase} mode: skipping SPN pretraining (SPN will be fine-tuned during joint training)')
        return

    ckpt_path = os.path.join(SAVE_DIR, 'spn_extractor.pth')
    if os.path.exists(ckpt_path):
        log(f'SPN pretrained checkpoint exists at {ckpt_path}, skipping')
        return

    log('Step 1/4: SPN Contrastive Pretraining')
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train_spn import main as spn_main
    spn_main()
    log('SPN pretraining complete')


def step_joint_train(phase):
    """Step 2: 三支柱联合训练"""
    log(f'Step 2/4: Triple-Pillar Joint Training (phase={phase})')

    # 检查是否有已完成训练的 checkpoint
    final_ckpt = os.path.join(SAVE_DIR, f'fusion_final_{phase}.pth')
    if os.path.exists(final_ckpt):
        log(f'Final checkpoint exists at {final_ckpt}, skipping training')
        return

    # 运行训练
    train_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train.py')
    run_cmd(
        f'python -u {train_script} --phase {phase}',
        desc=f'Training phase {phase} ({phase_epochs(phase)} epochs)'
    )


def phase_epochs(phase):
    epochs = {'P0': 5, 'P3': 50, 'FULL': 80}
    return epochs.get(phase, 50)


def step_evaluate(phase):
    """Step 3: 跨模型评估"""
    log('Step 3/4: Cross-Model Evaluation')
    eval_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluate.py')
    run_cmd(f'python -u {eval_script} --phase {phase}',
            desc='Running full evaluation suite')


def step_summary(phase, t_total):
    """Step 4: 结果汇总"""
    log('Step 4/4: Results Summary')

    # 查找最新的评估结果
    import glob
    eval_files = sorted(glob.glob(os.path.join(RESULT_DIR, f'eval_{phase}_*.json')))
    if eval_files:
        latest = eval_files[-1]
        with open(latest) as f:
            results = json.load(f)
        print(f'\n  📊 Latest evaluation results ({os.path.basename(latest)}):')
        for key, val in results.items():
            if isinstance(val, dict):
                if 'accuracy' in val:
                    print(f'    {key:25s}: ACC={val["accuracy"]*100:.1f}%')
                elif 'mean_accuracy' in val:
                    print(f'    {key:25s}: ACC={val["mean_accuracy"]*100:.1f}% ± {val["std_accuracy"]*100:.1f}%')

    print(f'\n  ⏱  Total experiment time: {time.strftime("%H:%M:%S", time.gmtime(t_total))}')
    print(f'\n  📁 Results:     {RESULT_DIR}')
    print(f'  📁 Checkpoints: {SAVE_DIR}')
    print(f'  📁 Logs:        {LOG_DIR}')
    print(f'\n  ✅ All experiments complete!\n')


def main():
    parser = argparse.ArgumentParser(description='TriSigGuard: One-Click Experiment Suite')
    parser.add_argument('--phase', default='P0', choices=['P0', 'P3', 'FULL'],
                        help='Training phase (default: P0 for quick test)')
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip training, run evaluation only')
    parser.add_argument('--spn-only', action='store_true',
                        help='Run SPN pretraining only')
    args = parser.parse_args()

    t_start = time.time()

    print(f'\n{"█"*60}')
    print(f'  TriSigGuard — 三支柱跨模型深度伪造检测')
    print(f'  阶段: {args.phase} | GPU: RTX 4060 Ti (16GB)')
    print(f'  时间: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'{"█"*60}\n')

    # 检查数据
    check_data()

    if args.spn_only:
        step_spn_pretrain()
        return

    if not args.skip_training:
        # SPN 预训练（P0 跳过）
        step_spn_pretrain(args.phase)

        # 联合训练
        step_joint_train(args.phase)
    else:
        log('Skipping training (--skip-training)')

    # 评估
    step_evaluate(args.phase)

    # 汇总
    t_total = time.time() - t_start
    step_summary(args.phase, t_total)


if __name__ == '__main__':
    main()
