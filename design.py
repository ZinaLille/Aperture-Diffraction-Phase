"""用拟合好的 1/2 块相位屏做反设计：给定目标图样，解出光阑。

    min_A  || |P[A]|/s − T ||²_ROI  + 0.02·ROI外能量 + 0.002·二值 + 2.0·(fill−0.4)²

正向就是训练时的那套（1 屏或 2 屏 + 精确传播），梯度精确，没有代理误差。

用法：
    python design.py --run runs/fog5_p2 --char Z --modulation gray --out design_runs/Z_p2
    python design.py --run runs/fog5_p1 --char Z --modulation gray --out design_runs/Z_p1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import physics as ph  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def glyph_target(char, size, font_path):
    font = ImageFont.truetype(font_path, int(size))
    image = Image.new("L", (int(size * 1.6), int(size * 1.6)), 0)
    draw = ImageDraw.Draw(image)
    bbox = draw.textbbox((0, 0), char, font=font)
    draw.text((size * 0.8 - (bbox[0] + bbox[2]) / 2, size * 0.8 - (bbox[1] + bbox[3]) / 2),
              char, fill=255, font=font)
    array = np.asarray(image, np.float32) / 255.0
    ys, xs = np.nonzero(array > 0.05)
    if len(ys):
        array = array[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return array


def build_scene(cfg, args):
    """目标放进探测面的右上象限（ROI 偏轴，孪生像会落到对跖侧）。"""
    n = cfg.grid
    glyph = glyph_target(args.char, args.target_size, args.font)
    gh, gw = glyph.shape
    box = max(gh, gw) + 2 * args.margin
    r0, c0 = n // 2 - box // 2 - 8, n // 2 + 8
    canvas = np.zeros((n, n), np.float32)
    oy, ox = r0 + (box - gh) // 2, c0 + (box - gw) // 2
    canvas[oy:oy + gh, ox:ox + gw] = glyph
    roi = (r0, r0 + box, c0, c0 + box)
    return {"canvas": canvas, "target": canvas[roi[0]:roi[1], roi[2]:roi[3]],
            "roi": roi, "box": box}


def aperture_from_theta(theta, modulation, hard=False):
    if modulation == "phase":
        return torch.polar(torch.ones_like(theta), theta)
    soft = torch.sigmoid(theta)
    if modulation == "gray" or not hard:
        return soft
    return (soft > 0.5).to(soft.dtype) + (soft - soft.detach() if hard else 0.0)


def forward(aperture, screens, cfg, planes):
    unit = torch.ones(aperture.shape, dtype=torch.float32, device=aperture.device)
    k = len(screens)
    # 屏幕铺在 [0, z/2]（雾所在的区间）；最后一段固定 z/2
    step = (cfg.z / 2 / (k - 1)) if k > 1 else cfg.z
    field = (aperture.to(torch.complex64) * torch.polar(unit, screens[0]))[None]
    for i in range(1, k):
        field = ph.fresnel(field, step, cfg.wavelength, cfg.pitch)
        field = field * torch.polar(unit, screens[i])[None]
    tail = cfg.z - (k - 1) * step
    return ph.fresnel(field, tail, cfg.wavelength, cfg.pitch,
                      cfg.detector_pitch, cfg.grid)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="train.py 的输出目录（含 screens.npy）")
    ap.add_argument("--char", default="Z")
    ap.add_argument("--font", default=r"C:\Windows\Fonts\arialbd.ttf")
    ap.add_argument("--target-size", type=int, default=52)
    ap.add_argument("--margin", type=int, default=6)
    ap.add_argument("--modulation", choices=("gray", "binary", "phase"), default="gray")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run = Path(args.run)
    info = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    cfg = ph.Config(**{k: info["config"][k] for k in
                       ("grid", "pitch", "wavelength", "nf", "support", "log_alpha")})
    planes = info["planes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"输出目录已存在：{out}")
    out.mkdir(parents=True)
    torch.manual_seed(args.seed)

    screens = [torch.as_tensor(s, device=device) for s in np.load(run / "screens.npy")]
    scene = build_scene(cfg, args)
    r0, r1, c0, c1 = scene["roi"]
    target = torch.as_tensor(scene["target"], device=device)
    target_norm = target.norm().clamp_min(1e-12)
    mask = torch.zeros(cfg.grid, cfg.grid, device=device)
    mask[r0:r1, c0:c1] = 1.0
    roi_mask = mask[r0:r1, c0:c1]

    # 光阑只能落在支撑（support）内，与训练数据的分布一致；否则优化器会把
    # 光阑铺满整个 256² 视场，把能量打到视场四角。
    half = int(round(cfg.support / cfg.pitch / 2))
    centre = cfg.grid // 2
    support = torch.zeros(cfg.grid, cfg.grid, device=device)
    support[centre - half:centre + half, centre - half:centre + half] = 1.0

    theta = torch.zeros(cfg.grid, cfg.grid, device=device, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.1)
    hist = {"step": [], "data": [], "outside": []}
    for step in range(args.steps):
        frac = step / max(args.steps - 1, 1)
        hard = args.modulation == "binary" and frac >= 0.55
        aperture = aperture_from_theta(theta, args.modulation, hard) * support
        intensity = forward(aperture, screens, cfg, planes).abs().square()
        amplitude = intensity.sqrt()
        roi_amp = amplitude[r0:r1, c0:c1]
        # 峰值归一化：ROI 暗的时候尺度不会塌成 0，否则「ROI 外能量」会被放大成天文数字，
        # 优化器会通过把整个掩模压暗来降低损失（这是之前设计不收敛的直接原因）。
        scale = amplitude.amax().clamp_min(1e-12)
        norm = amplitude / scale
        log_k = 8.0
        data = (roi_mask * (torch.log1p(log_k * norm[r0:r1, c0:c1])
                            - torch.log1p(log_k * target)) ** 2).sum() / roi_mask.sum()
        outside = ((1 - mask) * norm ** 2).sum() / mask.sum()
        loss = data + 0.02 * outside
        if args.modulation != "phase":
            loss = loss + 0.002 * (aperture * (1 - aperture)).mean() \
                + 2.0 * (aperture.mean() - 0.4) ** 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([theta], 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            theta.clamp_(-5.0, 5.0)
        if step % 25 == 0 or step == args.steps - 1:
            hist["step"].append(step)
            hist["data"].append(float(data.detach()))
            hist["outside"].append(float(outside.detach()))

    with torch.no_grad():
        aperture = aperture_from_theta(theta, args.modulation,
                                       args.modulation == "binary") * support
        intensity = forward(aperture, screens, cfg, planes).abs().square()
        amplitude = intensity.sqrt()
        scale = (amplitude[r0:r1, c0:c1].norm() / target_norm).clamp_min(1e-12)
        fit = (amplitude[r0:r1, c0:c1] / scale).cpu().numpy()
        target_np = scene["target"]
        corr = float(np.corrcoef(fit.ravel(), target_np.ravel())[0, 1])
        mae = float(np.abs(fit - target_np).mean())
        aperture_np = aperture.cpu().numpy()
        intensity_np = intensity.cpu().numpy()

    np.save(out / "aperture.npy", aperture_np)
    np.save(out / "pattern.npy", intensity_np)
    np.save(out / "target.npy", scene["canvas"])
    peak = max(float(intensity_np[r0:r1, c0:c1].max()), 1e-12)
    disp = np.log1p(100 * intensity_np / peak) / math.log1p(100)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    if np.iscomplexobj(aperture_np):
        aperture_show, aperture_cmap, aperture_range = np.angle(aperture_np), "twilight", (-np.pi, np.pi)
        aperture_title = "光阑（相位）"
    else:
        aperture_show, aperture_cmap, aperture_range = aperture_np, "gray", (0, 1)
        aperture_title = "光阑（透过率）"
    for ax, value, title, cmap, (vmin, vmax) in [
            (axes[0], scene["canvas"], "目标画布", "inferno", (0, 1)),
            (axes[1], disp[r0:r1, c0:c1], "设计图样（ROI）", "inferno", (0, 1)),
            (axes[2], aperture_show, aperture_title, aperture_cmap, aperture_range),
            (axes[3], disp, "全视场", "inferno", (0, 1))]:
        ax.imshow(value, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"planes={planes}  corr={corr:.3f}  MAE={mae:.3f}")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=120)
    plt.close(fig)

    result = {"run": str(run), "planes": planes, "char": args.char,
              "modulation": args.modulation,
              "metrics": {"corr_amplitude": corr, "mae_amplitude": mae,
                          "roi_energy_fraction": float(
                              intensity_np[r0:r1, c0:c1].sum() / max(intensity_np.sum(), 1e-30))},
              "steps": args.steps, "seed": args.seed}
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    print(f"完成：{out}")
    print(f"  {planes} 屏：corr {corr:.4f}  MAE {mae:.4f}")


if __name__ == "__main__":
    main()
