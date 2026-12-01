"""生成「体积雾」数据：沿光路放 n_layers 块薄相位屏，末端传播到探测面。

物理模型（BPM，beam propagation method）：

    E_0 = A
    E_{k+1} = P_{Δt}[ E_k · e^{i φ_k} ]        k = 0..N-2
    I      = | P_{z-ΣΔt}[ E_{N-1} · e^{i φ_{N-1}} ] |²

    单层相位：φ_k(x) ~ 高斯随机场，相关长度 ℓ、rms σ_layer
    层间距  ：Δt = (z/2)/(N-1)      （雾占据光路前半段 [0, z/2]）
    总相位  ：σ_total = sqrt(N)·σ_layer
    散射角  ：θ_s ≈ λ/(πℓ)，N 层后光晕 ≈ z·θ_s·sqrt(N)

用法：
    python generate.py --samples 400 --layers 5 --rms 0.6 --correlation-um 120 --out data/fog5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import physics as ph


def make_aperture(rng, cfg, dense_ratio=0.35):
    """光阑：若干圆/矩形，或设计产物风格的密集条纹；整体落在 support 内。"""
    n = cfg.grid
    yy, xx = np.mgrid[:n, :n]
    c = n / 2
    half = cfg.support / cfg.pitch / 2
    a = np.zeros((n, n), np.float32)
    if rng.rand() < dense_ratio:
        # 密集条纹（和 design.py 的产物同分布）
        field = np.zeros((n, n))
        for _ in range(rng.randint(2, 4)):
            theta = rng.uniform(0, np.pi)
            period = rng.uniform(3.0, 12.0)
            field += rng.uniform(0.5, 1.0) * np.cos(
                2 * np.pi * (np.cos(theta) * xx + np.sin(theta) * yy) / period)
        mask = (np.abs(yy - c) < half * 0.95) & (np.abs(xx - c) < half * 0.95)
        threshold = np.quantile(field[mask], 1 - rng.uniform(0.3, 0.5))
        a[mask] = (field[mask] > threshold).astype(np.float32)
        return a
    for _ in range(rng.randint(1, 4)):
        if rng.rand() < 0.5:
            cy, cx = c + rng.uniform(-0.45, 0.45, 2) * half
            rad = rng.uniform(0.15, 0.42) * half
            a[((yy - cy) ** 2 + (xx - cx) ** 2) < rad ** 2] = 1
        else:
            cy, cx = c + rng.uniform(-0.4, 0.4, 2) * half
            hy, hx = rng.uniform(0.12, 0.38, 2) * half
            a[(np.abs(yy - cy) < hy) & (np.abs(xx - cx) < hx)] = 1
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--layers", type=int, default=5, help="雾的分层数（数据真值用）")
    parser.add_argument("--rms", type=float, default=0.6, help="每层相位 rms（rad）")
    parser.add_argument("--correlation-um", type=float, default=120.0)
    parser.add_argument("--support-mm", type=float, default=1.2)
    parser.add_argument("--nf", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/fog5")
    args = parser.parse_args()

    cfg = ph.Config(support=args.support_mm * 1e-3, nf=args.nf)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"输出目录已存在：{out}")
    out.mkdir(parents=True)

    print(f"z={cfg.z:.3f} m, 探测面像素={cfg.detector_pitch*1e3:.3f} mm, "
          f"层数={args.layers}, 每层 rms={args.rms}, ℓ={args.correlation_um} µm", flush=True)

    # 雾：整份数据共用同一套相位屏（固定介质）
    positions = np.linspace(0, cfg.z / 2, args.layers)
    layers = [ph.phase_screen(rng, cfg.grid, cfg.pitch, args.correlation_um * 1e-6,
                              args.rms, device) for _ in range(args.layers)]
    np.save(out / "fog_layers.npy", torch.stack(layers).cpu().numpy())

    apertures = np.lib.format.open_memmap(out / "apertures.npy", mode="w+",
                                          dtype="float32",
                                          shape=(args.samples, cfg.grid, cfg.grid))
    patterns = np.lib.format.open_memmap(out / "patterns.npy", mode="w+",
                                         dtype="float32",
                                         shape=(args.samples, cfg.grid, cfg.grid))
    started = time.time()
    for i in range(args.samples):
        aperture = torch.as_tensor(make_aperture(rng, cfg), device=device)
        apertures[i] = aperture.cpu().numpy()
        field = aperture.to(torch.complex64)[None]
        for k, layer in enumerate(layers):
            field = field * torch.polar(torch.ones_like(layer),
                                        layer.to(torch.float32))[None]
            target = positions[k + 1] if k + 1 < len(positions) else cfg.z
            dt = target - positions[k]
            if dt > 1e-9:
                is_last = k + 1 == len(layers)
                field = ph.fresnel(field, dt, cfg.wavelength, cfg.pitch,
                                   cfg.detector_pitch if is_last else None,
                                   cfg.grid if is_last else None)
        patterns[i] = ph.compress(field.abs() ** 2, cfg.log_alpha)[0].cpu().numpy()
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{args.samples}  ({time.time() - started:.0f}s)", flush=True)

    rng_split = np.random.RandomState(args.seed + 1)
    ids = rng_split.permutation(args.samples)
    n_test = max(1, int(round(args.samples * 0.1)))
    n_val = max(1, int(round(args.samples * 0.1)))
    splits = {"test": np.sort(ids[:n_test]), "val": np.sort(ids[n_test:n_test + n_val]),
              "train": np.sort(ids[n_test + n_val:])}
    np.savez(out / "splits.npz", **splits)

    manifest = {"status": "complete", "stage": "volume_fog",
                "config": cfg.to_dict(), "samples": args.samples, "seed": args.seed,
                "fog": {"layers": args.layers, "rms_per_layer": args.rms,
                        "correlation_um": args.correlation_um,
                        "positions_m": positions.tolist(),
                        "total_rms": float(np.sqrt(args.layers) * args.rms)},
                "split_counts": {k: int(len(v)) for k, v in splits.items()},
                "note": "雾占据光路 [0, z/2]，是固定介质（所有样本共用同一套相位屏）。"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print(f"完成：{out}")


if __name__ == "__main__":
    main()
