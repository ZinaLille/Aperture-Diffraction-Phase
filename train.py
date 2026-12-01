"""在体积雾数据上拟合 1 块或 2 块相位屏（固定平面），看谁更接近真实雾。

    1 屏： E = P_z[ A · e^{iφ0} ]
    2 屏： E = P_{z/2}[ P_{z/2}[ A · e^{iφ0} ] · e^{iφ1} ]

用法：
    python train.py --data data/fog5 --planes 1 --out runs/fog5_p1
    python train.py --data data/fog5 --planes 2 --out runs/fog5_p2
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import physics as ph


def build_forward(aperture, screens, cfg, planes):
    """屏幕均匀分布在 0, z/K, ..., (K-1)z/K；每段传播 z/K。"""
    unit = torch.ones(aperture.shape, dtype=torch.float32, device=aperture.device)
    k = len(screens)
    # 屏幕铺在 [0, z/2]（雾所在的区间）；最后一段固定 z/2
    step = (cfg.z / 2 / (k - 1)) if k > 1 else cfg.z
    field = aperture.to(torch.complex64) * torch.polar(unit, screens[0])
    for i in range(1, k):
        field = ph.fresnel(field, step, cfg.wavelength, cfg.pitch)
        field = field * torch.polar(unit, screens[i])
    tail = cfg.z - (k - 1) * step
    return ph.fresnel(field, tail, cfg.wavelength, cfg.pitch,
                      cfg.detector_pitch, cfg.grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--planes", type=int, default=2,
                        help="屏幕数量 K；均匀分布在 0..(K-1)z/K")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    root = Path(args.data)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    cfg = ph.Config(**{k: manifest["config"][k] for k in
                       ("grid", "pitch", "wavelength", "nf", "support", "log_alpha")})
    apertures = np.load(root / "apertures.npy")
    patterns = np.load(root / "patterns.npy")
    with np.load(root / "splits.npz") as s:
        splits = {k: s[k].copy() for k in s.files}

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "cpu" if args.device == "cpu" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"输出目录已存在：{out}")
    out.mkdir(parents=True)
    torch.manual_seed(args.seed)

    screens = [torch.nn.Parameter(torch.zeros(cfg.grid, cfg.grid, device=device))
               for _ in range(args.planes)]
    opt = torch.optim.Adam(screens, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * 0.1)

    def evaluate(ids):
        mae, corr = [], []
        with torch.no_grad():
            for start in range(0, len(ids), args.batch_size):
                chunk = ids[start:start + args.batch_size]
                a = torch.as_tensor(apertures[chunk], device=device)
                target = torch.as_tensor(patterns[chunk], device=device)
                pred = ph.compress(build_forward(a, screens, cfg, args.planes).abs() ** 2,
                                   cfg.log_alpha)
                mae.append((pred - target).abs().flatten(1).mean(1).cpu())
                for k in range(len(chunk)):
                    corr.append(ph.metrics(pred[k].cpu().numpy(),
                                           target[k].cpu().numpy())["corr"])
        return float(torch.cat(mae).mean()), float(np.mean(corr))

    rng = np.random.RandomState(args.seed)
    train_ids = splits["train"]
    history = []
    started = time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(train_ids)
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            chunk = order[start:start + args.batch_size]
            a = torch.as_tensor(apertures[chunk], device=device)
            target = torch.as_tensor(patterns[chunk], device=device)
            pred = ph.compress(build_forward(a, screens, cfg, args.planes).abs() ** 2,
                               cfg.log_alpha)
            loss = (pred - target).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(screens, 1.0)
            opt.step()
            with torch.no_grad():
                for s in screens:
                    s.clamp_(-torch.pi, torch.pi)
            total += float(loss.detach()) * len(chunk)
        sched.step()
        row = {"epoch": epoch + 1, "train_l1": total / len(train_ids)}
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            vm, vc = evaluate(splits["val"])
            row.update({"val_l1": vm, "val_corr": vc})
            print(f"epoch {epoch + 1}/{args.epochs}  train {row['train_l1']:.3e}  "
                  f"val {vm:.3e}  corr {vc:.3f}  ({time.time() - started:.0f}s)", flush=True)
        history.append(row)

    test_mae, test_corr = evaluate(splits["test"])
    np.save(out / "screens.npy", np.stack([s.detach().cpu().numpy() for s in screens]))
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_l1", "val_l1", "val_corr"])
        writer.writeheader()
        writer.writerows(history)
    result = {"planes": args.planes, "data": str(root),
              "test": {"mae": test_mae, "corr": test_corr},
              "screen_rms": [float(s.std()) for s in screens],
              "config": cfg.to_dict(), "seconds": time.time() - started}
    (out / "selection.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"\n完成：{out}")
    print(f"  {args.planes} 屏：test MAE {test_mae:.3e}  corr {test_corr:.4f}  "
          f"各屏 rms {[round(v, 2) for v in result['screen_rms']]}")


if __name__ == "__main__":
    main()
