from __future__ import annotations

import torch
import torch.nn.functional as F


def rgb_to_hsv(rgb: torch.Tensor) -> torch.Tensor:
    maxc, _ = rgb.max(dim=-1)
    minc, _ = rgb.min(dim=-1)
    v = maxc
    delta = maxc - minc
    s = delta / maxc.clamp_min(1e-6)
    rc = (maxc - rgb[..., 0]) / delta.clamp_min(1e-6)
    gc = (maxc - rgb[..., 1]) / delta.clamp_min(1e-6)
    bc = (maxc - rgb[..., 2]) / delta.clamp_min(1e-6)
    h = torch.zeros_like(maxc)
    h = torch.where((rgb[..., 0] == maxc) & (delta > 0), bc - gc, h)
    h = torch.where((rgb[..., 1] == maxc) & (delta > 0), 2.0 + rc - bc, h)
    h = torch.where((rgb[..., 2] == maxc) & (delta > 0), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    return torch.stack([h, s, v], dim=-1)


def saturation_loss(rgb: torch.Tensor, threshold: float = 0.75) -> torch.Tensor:
    return F.relu(rgb_to_hsv(rgb)[..., 1] - threshold).mean()


def saturation_metrics(rgb: torch.Tensor) -> dict[str, float]:
    sat = rgb_to_hsv(rgb.detach())[..., 1]
    return {"mean_saturation": float(sat.mean().cpu()), "sat_outlier_ratio": float((sat > 0.9).float().mean().cpu()), "mean_albedo": float(rgb.detach().mean().cpu())}
