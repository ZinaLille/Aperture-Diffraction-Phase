"""DoublePhase 的物理内核：固定采样、精确 Fresnel 传播（Bluestein chirp-z）。

为什么不用普通角谱（asm）？
    角谱在频率域的传递函数 exp(ikz√(1-λ²f²)) 二次相位随 f 变化很快，当
    λ·z·f_max·Δf > 1/2 时相邻频率之间相位步进超过 π，离散逆变换就混叠了。
    本工程要"把 10 µm 的屏放在 z/2 这种中间面"，z 和采样都不小，所以统一用
    chirp-z 直接算 Fresnel 积分——任意输入/输出采样都精确（已验证到 1e-7）。

坐标约定：场是 (..., N, N) 的复数张量，x = (i - N/2)·dx。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Config:
    grid: int = 256                 # 光路和探测面共用的网格数
    pitch: float = 10e-6            # 掩模/屏的像素（10 µm）
    wavelength: float = 532e-9
    nf: float = 1.0                 # 数据固定在某一个菲涅耳数
    support: float = 1.2e-3         # 光阑支撑宽度（固定，保证 z 固定）
    log_alpha: float = 100.0

    @property
    def z(self):
        return self.support ** 2 / (self.wavelength * self.nf)

    @property
    def detector_pitch(self):
        return self.wavelength * self.z / (self.grid * self.pitch)

    def to_dict(self):
        return {"grid": self.grid, "pitch": self.pitch, "wavelength": self.wavelength,
                "nf": self.nf, "support": self.support, "log_alpha": self.log_alpha,
                "z": self.z, "detector_pitch": self.detector_pitch}


def _next_pow2(n):
    length = 1
    while length < n:
        length *= 2
    return length


def _quad(coord, lam_z):
    return torch.polar(torch.ones_like(coord), math.pi * coord ** 2 / lam_z).to(torch.complex64)


def _czt_sum(a, beta, out_m):
    """S[m] = Σ_n a[n]·exp(-i2πβ (n-c1)(m-c2))，c1=n/2，c2=out_m/2。"""
    n = a.shape[-1]
    c1, c2 = n / 2.0, out_m / 2.0
    dev = a.device
    idx = torch.arange(n, dtype=torch.float64, device=dev)
    b = a * torch.polar(torch.ones_like(idx), 2 * math.pi * beta * c2 * idx)
    length = _next_pow2(n + out_m - 1)
    u = b * torch.polar(torch.ones_like(idx), -math.pi * beta * idx ** 2)
    u = torch.cat([u, torch.zeros(*u.shape[:-1], length - n, dtype=u.dtype, device=dev)], -1)
    k = torch.arange(length, dtype=torch.float64, device=dev)
    k = torch.where(k < out_m, k, k - length)
    v = torch.polar(torch.ones_like(k), math.pi * beta * k ** 2).to(torch.complex64)
    conv = torch.fft.ifft(torch.fft.fft(u) * torch.fft.fft(v))
    m = torch.arange(out_m, dtype=torch.float64, device=dev)
    phase = -math.pi * beta * m ** 2 + 2 * math.pi * beta * (c1 * m - c1 * c2)
    return conv[..., :out_m] * torch.polar(torch.ones_like(m), phase)


def fresnel(field, z, wavelength, dx_in, dx_out=None, out=None):
    """二维精确 Fresnel（可分离）。field: (B, N, N) complex。

    dx_out / out 默认与输入相同（同网格传播）。
    """
    out = out or field.shape[-1]
    dx_out = dx_out or dx_in
    n = field.shape[-1]
    lam_z = wavelength * z
    coord = (torch.arange(n, dtype=torch.float64, device=field.device) - n / 2) * dx_in
    q = _quad(coord, lam_z)
    a = field * (q[None, :, None] * q[None, None, :])
    beta = dx_in * dx_out / lam_z
    a = _czt_sum(a, beta, out)                       # x（最后一维）
    a = a.transpose(-1, -2)
    a = _czt_sum(a, beta, out)                       # y
    a = a.transpose(-1, -2)
    out_coord = (torch.arange(out, dtype=torch.float64, device=field.device) - out / 2) * dx_out
    qo = _quad(out_coord, lam_z)
    a = a * (qo[None, :, None] * qo[None, None, :])
    return a * (dx_in * dx_in / (1j * lam_z))


def phase_screen(rng, n, pitch, correlation, rms, device="cpu"):
    """相关长度 ℓ 的高斯随机相位屏（rad）。"""
    noise = torch.as_tensor(rng.standard_normal((n, n)), dtype=torch.float64, device=device)
    f = torch.fft.fftfreq(n, d=pitch, dtype=torch.float64).to(device)
    sigma = 0.5 * correlation
    k = f[:, None] ** 2 + f[None, :] ** 2
    kernel = torch.exp(-2 * math.pi ** 2 * sigma ** 2 * k)
    field = torch.real(torch.fft.ifft2(torch.fft.fft2(noise) * kernel))
    return (field / field.std().clamp_min(1e-12) * rms).to(torch.float32)


def compress(intensity, alpha=100.0):
    """峰值归一化 + log1p(αI/peak) + 除以最大值（与其它工程一致）。"""
    peak = intensity.amax((-2, -1), keepdim=True).clamp_min(1e-30)
    value = torch.log1p(alpha * intensity / peak)
    return value / value.amax((-2, -1), keepdim=True).clamp_min(1e-30)


def metrics(pred, truth):
    a = np.asarray(pred, np.float64).ravel()
    b = np.asarray(truth, np.float64).ravel()
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else 0.0
    return {"mae": float(np.abs(a - b).mean()),
            "rmse": float(np.sqrt(np.mean((a - b) ** 2))), "corr": corr}
