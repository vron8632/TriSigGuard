"""
OmniGuard 水印分支适配器 — 复用 apjf_src 实现
"""
import sys, os
import torch
import torch.nn as nn

# 添加 OmniGuard 路径到 sys.path (复用已有权重)
OMNIGUARD_PATH = os.path.join(
    os.path.dirname(__file__),
    '../../../baselines/OmniGuard'
)
OMNIGUARD_PATH = os.path.normpath(OMNIGUARD_PATH)
sys.path.insert(0, OMNIGUARD_PATH)

# 延迟导入: 只在需要时加载
_omni_imported = False
_OmniGuardModel = None
_common = None


def _lazy_import():
    global _omni_imported, _OmniGuardModel, _common
    if _omni_imported:
        return
    try:
        import modules.Unet_common as common
        from model_invert import Model as OmniGuardModel
        _common = common
        _OmniGuardModel = OmniGuardModel
        _omni_imported = True
    except ImportError as e:
        raise ImportError(
            f'OmniGuard import failed. Make sure {OMNIGUARD_PATH} exists.\n'
            f'Original error: {e}'
        )


class WatermarkBranch(nn.Module):
    """OmniGuard 主动水印分支包装器"""
    def __init__(self, checkpoint_path=None, device='cuda'):
        super().__init__()
        _lazy_import()

        # OmniGuard 初始化需要切换工作目录
        old_cwd = os.getcwd()
        os.chdir(OMNIGUARD_PATH)
        self.model = _OmniGuardModel()
        os.chdir(old_cwd)

        self.dwt = _common.DWT()
        self.iwt = _common.IWT()
        self.device = device

        if checkpoint_path and os.path.exists(checkpoint_path):
            self._load_checkpoint(checkpoint_path)

        self.to(device)

    def _load_checkpoint(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        new_state = {}
        for k, v in ckpt['net'].items():
            if 'tmp_var' in k:
                continue
            new_key = k[len('module.'):] if k.startswith('module.') else k
            new_state[new_key] = v
        missing, unexpected = self.model.load_state_dict(new_state, strict=False)
        if missing:
            print(f'[WatermarkBranch] {len(missing)} missing keys')
        if unexpected:
            print(f'[WatermarkBranch] {len(unexpected)} unexpected keys')

    def encode(self, cover, secret):
        with torch.no_grad():
            cover_f = self.dwt(cover)
            secret_f = self.dwt(secret)
            stego, _, _, _ = self.model(cover_f, secret_f)
        return stego

    def decode(self, stego):
        with torch.no_grad():
            stego_f = self.dwt(stego)
            rev = self.model(stego_f, rev=True)
            secret_rev = rev.narrow(1, 0, 12)
            secret_rev = self.iwt(secret_rev)
        return secret_rev

    def forward(self, cover, secret, apply_noise=False):
        with torch.no_grad():
            stego = self.encode(cover, secret)
        if apply_noise:
            stego_noisy = stego + torch.randn_like(stego) * 0.01
            stego_noisy = torch.clamp(stego_noisy, 0, 1)
        else:
            stego_noisy = stego
        with torch.no_grad():
            recovered_secret = self.decode(stego_noisy)
        return stego, stego_noisy, recovered_secret

    def extract_diff_map(self, stego, secret):
        recovered = self.decode(stego)
        diff = torch.abs(recovered - secret).mean(dim=1, keepdim=True)
        return diff
