# -*- coding: utf-8 -*-
"""Reference implementations of R1 evaluation metrics:
- Distance-stratified tissue-gated anatomical Canny False Edge Rate (FER) & Edge Recall
- Peri-metal streak residual std & cortical bone Tenengrad sharpness
- Layer-wise SVD effective rank & high-frequency radial spectral energy ratio
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt


def tissue_gated_fer_and_recall(pred_hu: np.ndarray, gt_hu: np.ndarray, metal_mask: np.ndarray, voxel_mm: float = 0.25):
    """Compute concentric-zone (0-3 mm, 3-8 mm, >8 mm) tissue-gated Canny FER and Recall."""
    def norm01(x):
        return np.clip((x + 1024.0) / 4096.0, 0.0, 1.0).astype(np.float32)

    p_u8 = np.rint(cv2.GaussianBlur(norm01(pred_hu), (0, 0), 1.2) * 255.0).astype(np.uint8)
    g_u8 = np.rint(cv2.GaussianBlur(norm01(gt_hu), (0, 0), 1.2) * 255.0).astype(np.uint8)
    tissue = gt_hu > -300.0
    p_edge = (cv2.Canny(p_u8, 35, 80) > 0) & tissue
    g_edge = (cv2.Canny(g_u8, 35, 80) > 0) & tissue

    dist_mm = distance_transform_edt(~(metal_mask > 0)) * voxel_mm
    d_gt = distance_transform_edt(~g_edge)
    d_pr = distance_transform_edt(~p_edge)

    out = {}
    for name, lo, hi in [("0-3mm", 0.0, 3.0), ("3-8mm", 3.0, 8.0), (">8mm", 8.0, np.inf)]:
        z = (dist_mm > lo) & (dist_mm <= hi)
        pe, ge = p_edge & z, g_edge & z
        fp = int((pe & (d_gt > 1.5)).sum())
        miss = int((ge & (d_pr > 1.5)).sum())
        out[name] = {
            "fer": fp / max(int(pe.sum()), 1),
            "recall": 1.0 - miss / max(int(ge.sum()), 1),
        }
    return out


def clinical_physics_metrics(hu: np.ndarray, metal_mask: np.ndarray):
    """Compute peri-metal streak residual std (3-24 px annulus) and cortical bone Tenengrad sharpness."""
    m = (metal_mask > 0).astype(np.uint8)
    outer = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49)))
    inner = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    ring = (outer > 0) & (inner == 0)
    hp = hu - cv2.GaussianBlur(hu, (0, 0), 3.0)
    streak_std = float(np.std(hp[ring])) if ring.any() else float("nan")

    bone = (hu > 350.0) & (m == 0)
    gx = cv2.Sobel(hu, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(hu, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(np.sqrt(gx[bone] ** 2 + gy[bone] ** 2))) if bone.any() else float("nan")
    return {"streak_std_hu": streak_std, "bone_tenengrad": tenengrad}


@torch.no_grad()
def token_effective_rank_and_hf_ratio(tokens: torch.Tensor):
    """Shannon-entropy SVD effective rank and 2D radial FFT high-frequency energy ratio."""
    x = tokens.float()
    if x.ndim == 3:
        side = round(x.shape[1] ** 0.5)
        x = x.transpose(1, 2).reshape(1, -1, side, side)
    x = F.adaptive_avg_pool2d(x, (32, 32))
    grid = F.adaptive_avg_pool2d(x, (16, 16)).flatten(2)[0].T
    grid = grid - grid.mean(0, keepdim=True)
    eig = torch.linalg.eigvalsh(grid @ grid.T).clamp_min(0)
    eig = torch.where(eig >= eig.max() * 1e-7, eig, torch.zeros_like(eig))
    s = eig.sqrt()
    p = s / s.sum().clamp_min(1e-12)
    erank = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))
    power = torch.fft.fft2(x - x.mean((-2, -1), keepdim=True)).abs().square()
    freq = torch.fft.fftfreq(32, device=x.device)
    hf = (freq[:, None] ** 2 + freq[None, :] ** 2) >= 0.25 ** 2
    hf_ratio = float(power[..., hf].sum() / power.sum().clamp_min(1e-12))
    return {"effective_rank": erank, "hf_energy_ratio": hf_ratio}
