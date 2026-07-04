"""Minimal differentiable Gaussian/point splat renderer.

This is a fallback renderer designed for tests and smoke runs. It renders all
selected Gaussians in one pass, preserving the DCGS requirement for render_all.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .gaussian_model import GaussianModel, GaussianSubset


@dataclass
class OrbitCamera:
    azimuth: torch.Tensor
    elevation: torch.Tensor
    distance: torch.Tensor
    resolution: int = 128


def fixed_camera(name: str = "front", resolution: int = 128, device: str = "cpu") -> OrbitCamera:
    lookup = {"front": 0.0, "back": 3.14159265, "left": 1.57079633, "right": -1.57079633}
    return OrbitCamera(torch.tensor([lookup[name]], device=device), torch.zeros(1, device=device), torch.ones(1, device=device) * 2.7, resolution)


def random_camera(batch_size: int, resolution: int = 128, device: str = "cpu") -> OrbitCamera:
    az = (torch.rand(batch_size, device=device) * 2.0 - 1.0) * 3.14159265
    el = (torch.rand(batch_size, device=device) - 0.5) * 0.35
    return OrbitCamera(az, el, torch.ones(batch_size, device=device) * 2.7, resolution)


class GaussianRenderer:
    def __init__(self, resolution: int = 128, background: float = 0.92) -> None:
        self.resolution = int(resolution)
        self.background = float(background)

    def _rotate(self, points: torch.Tensor, camera: OrbitCamera) -> torch.Tensor:
        ca, sa = torch.cos(camera.azimuth), torch.sin(camera.azimuth)
        ce, se = torch.cos(camera.elevation), torch.sin(camera.elevation)
        row0 = torch.stack([ca, torch.zeros_like(ca), sa], dim=-1)
        row1 = torch.stack([sa * se, ce, -ca * se], dim=-1)
        row2 = torch.stack([-sa * ce, se, ca * ce], dim=-1)
        rot = torch.stack([row0, row1, row2], dim=-2)
        return torch.einsum("bij,nj->bni", rot, points)

    def render_subset(self, subset: GaussianSubset, camera: OrbitCamera) -> dict[str, torch.Tensor]:
        res = int(camera.resolution or self.resolution)
        batch = int(camera.azimuth.numel())
        device = subset.xyz.device
        center = (subset.xyz.detach().amax(dim=0) + subset.xyz.detach().amin(dim=0)) * 0.5
        extent = (subset.xyz.detach() - center).abs().amax().clamp_min(1e-6)
        pts = self._rotate((subset.xyz - center) / (extent * 1.25), camera)
        xy = pts[..., :2]
        z = pts[..., 2:3]
        z_norm = (z - z.amin(dim=1, keepdim=True)) / (z.amax(dim=1, keepdim=True) - z.amin(dim=1, keepdim=True)).clamp_min(1e-6)
        coords = torch.linspace(-1.0, 1.0, res, device=device)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        grid = torch.stack([xx, yy], dim=-1).view(1, 1, res, res, 2)
        xy = xy.view(batch, -1, 1, 1, 2)
        sigma = F.softplus(subset.scale.mean(dim=-1)).view(1, -1, 1, 1, 1).clamp(0.006, 0.12)
        dist2 = ((grid - xy) ** 2).sum(dim=-1, keepdim=True)
        weights = torch.exp(-0.5 * dist2 / (sigma**2)) * torch.sigmoid(subset.opacity).view(1, -1, 1, 1, 1)
        colors = torch.sigmoid(subset.color).view(1, -1, 1, 1, 3)
        alpha = weights.sum(dim=1).clamp(0.0, 1.0)
        rgb = (weights * colors).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)
        rgb = rgb * alpha + self.background * (1.0 - alpha)
        depth = (weights * z_norm.view(batch, -1, 1, 1, 1)).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)
        return {
            "rgb": rgb.permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0),
            "depth": depth.permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0),
            "alpha": alpha.permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0),
        }

    def render_all(self, model: GaussianModel, camera: OrbitCamera) -> dict[str, torch.Tensor]:
        return self.render_subset(model.get_all_gaussians(), camera)

    def render_body_only(self, model: GaussianModel, camera: OrbitCamera) -> dict[str, torch.Tensor]:
        return self.render_subset(model.get_body_gaussians(), camera)

    def render_cloth_only(self, model: GaussianModel, camera: OrbitCamera) -> dict[str, torch.Tensor]:
        return self.render_subset(model.get_cloth_gaussians(), camera)
