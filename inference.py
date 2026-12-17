# -*- coding: utf-8 -*-
"""Single-pass mask-free inference for PGMP (DMP-Former) on dental CBCT 2D slices (.npy in HU)."""
import argparse
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from networks.jit_mar import JiT_B_16_MAR


def load_pgmp(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    sd = ckpt.get("net", ckpt) if isinstance(ckpt, dict) else ckpt
    sd = {k.removeprefix("module."): v for k, v in sd.items() if not k.removeprefix("module.").startswith("repa_projector.")}
    model = JiT_B_16_MAR(in_channels=1, input_size=512)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("repa_projector.")]
    assert not missing and not unexpected, f"Weight mismatch: missing={missing}, unexpected={unexpected}"
    return model.to(device).eval()


def normalize_hu(hu: np.ndarray) -> np.ndarray:
    return (np.clip(hu, -1024.0, 3072.0).astype(np.float32) + 1024.0) / 4096.0


def denormalize_hu(norm: np.ndarray) -> np.ndarray:
    return np.clip(norm, 0.0, 1.0).astype(np.float32) * 4096.0 - 1024.0


@torch.no_grad()
def restore_slice(model: torch.nn.Module, hu_ma: np.ndarray, device: torch.device, preserve_metal_hu: float = 2800.0):
    h, w = hu_ma.shape
    x = torch.from_numpy(normalize_hu(hu_ma))[None, None].to(device)
    if (h, w) != (512, 512):
        x_in = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
    else:
        x_in = x
    t = torch.zeros((1,), device=device, dtype=x_in.dtype)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    pred = model(x_in, t, x_in)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    if (h, w) != (512, 512):
        pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)
    hu_out = denormalize_hu(pred[0, 0].cpu().numpy())
    if preserve_metal_hu is not None:
        metal = hu_ma >= preserve_metal_hu
        hu_out[metal] = hu_ma[metal]
    return hu_out, ms


def compute_psnr(pred_hu: np.ndarray, gt_hu: np.ndarray) -> float:
    p = normalize_hu(pred_hu)
    g = normalize_hu(gt_hu)
    mse = float(np.mean((p - g) ** 2, dtype=np.float64))
    return float(-10.0 * np.log10(max(mse, 1e-12)))


def peri_metal_streak_std(hu: np.ndarray, metal_mask: np.ndarray) -> float:
    m = metal_mask.astype(np.uint8)
    outer = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49)))
    inner = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    ring = (outer > 0) & (inner == 0)
    hp = hu - cv2.GaussianBlur(hu, (0, 0), 3.0)
    return float(np.std(hp[ring])) if ring.any() else float("nan")


def main():
    ap = argparse.ArgumentParser(description="PGMP single-pass mask-free dental CBCT MAR inference")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to pgmp_dmpformer_pretrained.pth")
    ap.add_argument("--input_dir", type=Path, required=True, help="Directory with *_ma.npy (paired) or *.npy (clinical)")
    ap.add_argument("--output_dir", type=Path, required=True, help="Output directory for restored .npy and .png")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = load_pgmp(args.checkpoint, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ma_files = sorted(args.input_dir.glob("*_ma.npy"))
    if not ma_files:
        ma_files = [p for p in sorted(args.input_dir.glob("*.npy")) if not p.name.endswith(("_gt.npy", "_mask.npy"))]

    psnrs, times = [], []
    for fp in ma_files:
        hu_ma = np.load(fp, allow_pickle=False).astype(np.float32).squeeze()
        hu_pred, ms = restore_slice(model, hu_ma, device)
        times.append(ms)
        stem = fp.stem.removesuffix("_ma")
        np.save(args.output_dir / f"{stem}_pgmp.npy", hu_pred, allow_pickle=False)

        gt_p = fp.with_name(f"{stem}_gt.npy")
        if gt_p.exists():
            hu_gt = np.load(gt_p, allow_pickle=False).astype(np.float32).squeeze()
            psnr_in = compute_psnr(hu_ma, hu_gt)
            psnr_out = compute_psnr(hu_pred, hu_gt)
            psnrs.append(psnr_out)
            print(f"[PAIRED] {stem}: Input PSNR={psnr_in:.2f} dB -> PGMP PSNR={psnr_out:.2f} dB ({ms:.1f} ms)")
            fig, axes = plt.subplots(1, 3, figsize=(9, 3), dpi=130)
            for ax, im, ttl in zip(axes, [hu_ma, hu_pred, hu_gt], [f"Input ({psnr_in:.2f} dB)", f"PGMP ({psnr_out:.2f} dB)", "Ground Truth"]):
                ax.imshow(np.clip(im, -600, 2200), cmap="gray"); ax.set_title(ttl, fontsize=9); ax.axis("off")
        else:
            m_mask = hu_ma >= 2800.0
            s_in = peri_metal_streak_std(hu_ma, m_mask)
            s_out = peri_metal_streak_std(hu_pred, m_mask)
            print(f"[CLINICAL] {stem}: Streak Std {s_in:.1f} -> {s_out:.1f} HU ({ms:.1f} ms)")
            fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), dpi=130)
            for ax, im, ttl in zip(axes, [hu_ma, hu_pred], [f"Real Clinical MA ({s_in:.1f} HU)", f"PGMP Restored ({s_out:.1f} HU)"]):
                ax.imshow(np.clip(im, -600, 2200), cmap="gray"); ax.set_title(ttl, fontsize=9); ax.axis("off")
        plt.tight_layout()
        plt.savefig(args.output_dir / f"{stem}_compare.png", dpi=130)
        plt.close(fig)

    if psnrs:
        print(f"Summary ({len(psnrs)} paired slices): Mean PSNR = {np.mean(psnrs):.2f} dB | Mean GPU time = {np.mean(times[1:] or times):.1f} ms/slice")
    elif times:
        print(f"Summary ({len(times)} clinical slices): Mean GPU time = {np.mean(times[1:] or times):.1f} ms/slice")


if __name__ == "__main__":
    main()
