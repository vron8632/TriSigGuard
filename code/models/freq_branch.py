"""
MultiScaleDCTAttention v3 — 复用 icassp_freqfusion 代码
在 SPN noise_map 上提取多尺度 DCT 频域指纹
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

_DCT_BASIS_CACHE = {}

def _get_dct_basis(n, device):
    key = (n, str(device))
    if key in _DCT_BASIS_CACHE:
        return _DCT_BASIS_CACHE[key]
    basis = torch.zeros(n, n, device=device)
    for i in range(n):
        for j in range(n):
            if i == 0:
                basis[i, j] = math.sqrt(1/n) * math.cos((2*j+1)*i*math.pi/(2*n))
            else:
                basis[i, j] = math.sqrt(2/n) * math.cos((2*j+1)*i*math.pi/(2*n))
    _DCT_BASIS_CACHE[key] = basis
    return basis

def _zigzag(k):
    z = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,
         12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,
         28,35,42,49,56,57,50,43,36,29,22,15,23,30,
         37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]
    return z[:k]

def dct_extract(noise_map, block_size, n_coeffs):
    """对 noise_map 做分块 DCT，提取 zigzag 排序的前 n_coeffs 个系数"""
    B, C, H, W = noise_map.shape
    pad_h = (block_size - H % block_size) % block_size
    pad_w = (block_size - W % block_size) % block_size
    x = F.pad(noise_map, (0, pad_w, 0, pad_h))
    B, C, H, W = x.shape
    dct_basis = _get_dct_basis(block_size, x.device)
    patches = x.reshape(B, C, H//block_size, block_size, W//block_size, block_size)
    patches = patches.permute(0, 1, 2, 4, 3, 5).contiguous()
    patches = patches.reshape(B, C, -1, block_size, block_size)
    dct_coeff = torch.matmul(dct_basis, patches)
    dct_coeff = torch.matmul(dct_coeff, dct_basis.T)
    idx = _zigzag(n_coeffs)
    coeffs = dct_coeff.reshape(B, C, -1, block_size * block_size)
    coeffs = coeffs[:, :, :, idx]
    coeffs = coeffs.mean(dim=2)
    return coeffs.reshape(B, -1)


class MultiScaleDCTAttention(nn.Module):
    """
    多尺度 DCT 注意力: 8×8 / 16×16 / 32×32 三个尺度
    输入: noise_map (B,64,H,W)
    输出: freq_fp (B, freq_dim), alpha (B,3), freq_logit (B,2)
    """
    def __init__(self, in_ch=64, freq_dim=64):
        super().__init__()
        # 三个尺度的投影头
        self.proj_8  = nn.Sequential(
            nn.Linear(in_ch * 16, 256), nn.ReLU(inplace=True),
            nn.LayerNorm(256), nn.Linear(256, 128), nn.ReLU(inplace=True),
        )
        self.proj_16 = nn.Sequential(
            nn.Linear(in_ch * 32, 256), nn.ReLU(inplace=True),
            nn.LayerNorm(256), nn.Linear(256, 128), nn.ReLU(inplace=True),
        )
        self.proj_32 = nn.Sequential(
            nn.Linear(in_ch * 64, 256), nn.ReLU(inplace=True),
            nn.LayerNorm(256), nn.Linear(256, 128), nn.ReLU(inplace=True),
        )
        # 尺度注意力融合
        self.scale_attn = nn.Sequential(
            nn.Linear(384, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 3), nn.Softmax(dim=1),
        )
        # 频域分类器（辅助损失用）
        self.freq_classifier = nn.Linear(128, 2)
        # 频域指纹头
        self.freq_head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(inplace=True),
            nn.Linear(128, freq_dim),
        )

    def forward(self, noise_map):
        c_8  = dct_extract(noise_map, 8, 16)
        c_16 = dct_extract(noise_map, 16, 32)
        c_32 = dct_extract(noise_map, 32, 64)

        f_8  = self.proj_8(c_8)
        f_16 = self.proj_16(c_16)
        f_32 = self.proj_32(c_32)

        ctx = torch.cat([f_8, f_16, f_32], dim=1)
        alpha = self.scale_attn(ctx)
        fused = alpha[:, 0:1] * f_8 + alpha[:, 1:2] * f_16 + alpha[:, 2:3] * f_32
        freq_logit = self.freq_classifier(fused)
        freq_fp = self.freq_head(fused)
        return freq_fp, alpha, freq_logit
