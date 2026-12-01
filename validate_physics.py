"""验证物理内核：①一维 chirp-z 对暴力矩阵 ②二维 chirp-z 对暴力矩阵 ③能量守恒"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics as ph  # noqa: E402

torch.manual_seed(0)
LAM = 532e-9


def check_1d():
    n, m = 64, 32
    dx_in, dx_out, z = 10e-6, 5e-4, 3.0
    x_in = (np.arange(n) - n / 2) * dx_in
    x_out = (np.arange(m) - m / 2) * dx_out
    a = torch.randn(n, dtype=torch.complex64)
    mat = (np.exp(1j * np.pi * (x_out[:, None] - x_in[None, :]) ** 2 / (LAM * z))
           * (dx_in / np.sqrt(1j * LAM * z)))
    ref = torch.as_tensor(mat @ a.numpy())
    got = ph._czt_sum(a * ph._quad(torch.as_tensor(x_in), LAM * z), dx_in * dx_out / (LAM * z), m)
    got = got * ph._quad(torch.as_tensor(x_out), LAM * z) * torch.as_tensor(
        dx_in / np.sqrt(1j * LAM * z), dtype=torch.complex64)
    return float((got - ref).abs().max() / ref.abs().max())


def check_2d():
    n, dx, z = 12, 10e-6, 0.3
    x = (np.arange(n) - n / 2) * dx
    X1, Y1 = np.meshgrid(x, x, indexing="ij")
    X2, Y2 = np.meshgrid(x, x, indexing="ij")
    kernel = np.exp(1j * np.pi * ((X2[..., None, None] - X1[None, None]) ** 2
                                  + (Y2[..., None, None] - Y1[None, None]) ** 2) / (LAM * z))
    kernel = kernel.reshape(n * n, n * n) * (dx * dx / (1j * LAM * z))
    rng = np.random.RandomState(0)
    field = (rng.randn(n * n) + 1j * rng.randn(n * n)).astype(np.complex64).reshape(n, n)
    ref = (kernel @ field.ravel()).reshape(n, n)
    got = ph.fresnel(torch.as_tensor(field)[None], z, LAM, dx)[0].numpy()
    return float(np.abs(got - ref).max() / np.abs(ref).max())


def check_energy():
    n, dx, z = 256, 10e-6, 0.2
    yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    field = (((yy - n // 2) ** 2 + (xx - n // 2) ** 2) < (n // 8) ** 2).to(torch.complex64)[None]
    out = ph.fresnel(field, z, LAM, dx)
    e_in = float((field.abs() ** 2).sum()) * dx * dx
    e_out = float((out.abs() ** 2).sum()) * dx * dx
    return e_out / e_in


if __name__ == "__main__":
    e1, e2 = check_1d(), check_2d()
    ratio = check_energy()
    print(f"① 1D chirp-z vs 矩阵：相对误差 {e1:.2e}")
    print(f"② 2D chirp-z vs 矩阵：相对误差 {e2:.2e}")
    print(f"③ 同网格传播能量比：{ratio:.4f}")
    print("结论：", "通过" if (e1 < 1e-5 and e2 < 1e-5 and abs(ratio - 1) < 1e-3) else "需要检查")
