"""
三支柱融合层: Active(水印) + Passive(SPN) + Frequency(DCT)
输入证据维度 = 192 + 128 + 64 + 2 = 386
"""
import torch
import torch.nn as nn


class FusionLayer(nn.Module):
    def __init__(self, evidence_dim=386, num_classes=3):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(evidence_dim, 192),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(192, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )
        self.uncertainty = nn.Sequential(
            nn.Linear(evidence_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, active_ev, passive_ev, freq_fp):
        """
        Args:
            active_ev: dict with 'active_feat' (B,192), 'quality' (B,1)
            passive_ev: dict with 'spn_feat' (B,128), 'pce' (B,1)
            freq_fp: (B, freq_dim) 频域指纹
        Returns:
            logits: (B, num_classes)
            uncertainty: (B, 1)
        """
        evidence = torch.cat([
            active_ev['active_feat'],
            passive_ev['spn_feat'],
            freq_fp,
            passive_ev['pce'].view(-1, 1),
            active_ev['quality'].view(-1, 1),
        ], dim=1)

        logits = self.fusion(evidence)
        uncertainty = torch.sigmoid(self.uncertainty(evidence))
        return logits, uncertainty
