"""
三支柱联合损失: 水印+SPN+频域+融合分类
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TriSigGuardLoss(nn.Module):
    def __init__(self, lambda_qual=0.1, lambda_fp=0.5,
                 lambda_consist=0.3, lambda_freq=0.2):
        super().__init__()
        self.lambda_qual = lambda_qual
        self.lambda_fp = lambda_fp
        self.lambda_consist = lambda_consist
        self.lambda_freq = lambda_freq
        self.mse = nn.MSELoss()

    def forward(self, outputs, targets):
        """
        outputs: {
            'stego', 'recovered_secret', 'diff_map_active',
            'spn_feat', 'noise_map',
            'freq_fp', 'freq_logit', 'freq_alpha',
            'fusion_logits', 'uncertainty'
        }
        targets: {
            'cover', 'secret', 'spn_ref', 'tamper_mask', 'verdict'
        }
        """
        # L1: 水印重建
        L_secret = self.mse(outputs['recovered_secret'], targets['secret'])

        # L2: 图像质量
        L_qual = self.mse(outputs['stego'], targets['cover'])

        # L3: SPN 指纹一致性
        if 'spn_ref' in targets and targets['spn_ref'] is not None:
            L_fp = self.mse(outputs['spn_feat'], targets['spn_ref'])
        else:
            L_fp = torch.tensor(0.0, device=outputs['stego'].device)

        # L4: 主被动一致性（dual-mask consistency）
        if 'tamper_mask' in targets and targets['tamper_mask'] is not None:
            L_consist = self.mse(
                outputs['diff_map_active'], targets['tamper_mask']
            )
        else:
            passive_mask = outputs['noise_map'].mean(dim=1, keepdim=True)
            passive_mask = torch.sigmoid(passive_mask - passive_mask.mean())
            L_consist = self.mse(outputs['diff_map_active'], passive_mask)

        # L5: 频域辅助分类
        if 'freq_logit' in outputs and outputs['freq_logit'] is not None:
            if 'verdict' in targets and targets['verdict'] is not None:
                # 将 3-class verdict 映射到 2-class (真实 vs 伪造)
                freq_target = (targets['verdict'] > 0).long()
                L_freq = F.cross_entropy(outputs['freq_logit'], freq_target)
            else:
                L_freq = torch.tensor(0.0, device=outputs['stego'].device)
        else:
            L_freq = torch.tensor(0.0, device=outputs['stego'].device)

        # L6: 融合分类
        if 'fusion_logits' in outputs and 'verdict' in targets:
            L_fusion = F.cross_entropy(outputs['fusion_logits'], targets['verdict'])
        else:
            L_fusion = torch.tensor(0.0, device=outputs['stego'].device)

        L_total = (L_secret
                   + self.lambda_qual * L_qual
                   + self.lambda_fp * L_fp
                   + self.lambda_consist * L_consist
                   + self.lambda_freq * L_freq
                   + L_fusion)

        return {
            'L_secret': L_secret,
            'L_qual': L_qual,
            'L_fp': L_fp,
            'L_consist': L_consist,
            'L_freq': L_freq,
            'L_fusion': L_fusion,
            'L_total': L_total,
        }
