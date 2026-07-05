"""Unified body+cloth Gaussian model for DCGS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


@dataclass
class GaussianSubset:
    xyz: torch.Tensor
    scale: torch.Tensor
    rotation: torch.Tensor
    opacity: torch.Tensor
    color: torch.Tensor
    indices: torch.Tensor

    @property
    def means(self) -> torch.Tensor:
        return self.xyz

    @property
    def log_scales(self) -> torch.Tensor:
        return self.scale

    @property
    def quats(self) -> torch.Tensor:
        return self.rotation

    @property
    def opacities(self) -> torch.Tensor:
        return self.opacity.flatten()


class GaussianModel(nn.Module):
    def __init__(self, xyz: torch.Tensor, scale: torch.Tensor, rotation: torch.Tensor, opacity: torch.Tensor, color: torch.Tensor, is_body: torch.Tensor) -> None:
        super().__init__()
        self.xyz = nn.Parameter(xyz.float())
        self.scale = nn.Parameter(scale.float())
        self.rotation = nn.Parameter(rotation.float())
        self.opacity = nn.Parameter(opacity.float())
        self.color = nn.Parameter(color.float())
        self.register_buffer("is_body", is_body.bool())
        self.register_buffer("is_cloth", ~is_body.bool())
        self.freeze_body()

    def freeze_body(self) -> None:
        self._body_frozen = True

    def enable_cloth_optimization(self) -> list[nn.Parameter]:
        return [self.xyz, self.scale, self.rotation, self.opacity, self.color]

    def named_3dgs_parameters(self) -> dict[str, nn.Parameter]:
        return {
            "means": self.xyz,
            "scales": self.scale,
            "quats": self.rotation,
            "opacities": self.opacity,
            "colors": self.color,
        }

    def _subset(self, mask: torch.Tensor) -> GaussianSubset:
        idx = torch.nonzero(mask, as_tuple=False).flatten()
        return GaussianSubset(self.xyz[idx], self.scale[idx], self.rotation[idx], self.opacity[idx], self.color[idx], idx)

    def get_all_gaussians(self) -> GaussianSubset:
        return self._subset(torch.ones_like(self.is_body, dtype=torch.bool))

    def get_body_gaussians(self) -> GaussianSubset:
        return self._subset(self.is_body)

    def get_cloth_gaussians(self) -> GaussianSubset:
        return self._subset(self.is_cloth)

    def zero_body_grad(self) -> None:
        if not self._body_frozen:
            return
        for param in (self.xyz, self.scale, self.rotation, self.opacity, self.color):
            if param.grad is not None:
                param.grad[self.is_body] = 0.0

    def prune_cloth(self, keep_cloth_mask: torch.Tensor) -> None:
        keep = self.is_body.clone()
        cloth_idx = torch.nonzero(self.is_cloth, as_tuple=False).flatten()
        keep[cloth_idx] = keep_cloth_mask.to(keep.device).bool()
        self.keep_gaussians(keep)

    def keep_gaussians(self, keep_mask: torch.Tensor) -> None:
        keep = keep_mask.to(self.xyz.device).bool()
        with torch.no_grad():
            for name in ("xyz", "scale", "rotation", "opacity", "color"):
                old = getattr(self, name)
                setattr(self, name, nn.Parameter(old.detach()[keep].clone()))
            self.is_body = self.is_body[keep]
            self.is_cloth = ~self.is_body

    def append_cloth(
        self,
        xyz: torch.Tensor,
        scale: torch.Tensor,
        rotation: torch.Tensor,
        opacity: torch.Tensor,
        color: torch.Tensor,
    ) -> None:
        if xyz.numel() == 0:
            return
        with torch.no_grad():
            self.xyz = nn.Parameter(torch.cat([self.xyz.detach(), xyz.detach().clone()], dim=0))
            self.scale = nn.Parameter(torch.cat([self.scale.detach(), scale.detach().clone()], dim=0))
            self.rotation = nn.Parameter(torch.cat([self.rotation.detach(), rotation.detach().clone()], dim=0))
            self.opacity = nn.Parameter(torch.cat([self.opacity.detach(), opacity.detach().clone()], dim=0))
            self.color = nn.Parameter(torch.cat([self.color.detach(), color.detach().clone()], dim=0))
            add_body = torch.zeros((xyz.shape[0],), dtype=torch.bool, device=self.is_body.device)
            self.is_body = torch.cat([self.is_body, add_body], dim=0)
            self.is_cloth = ~self.is_body

    def save_ply(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        xyz = self.xyz.detach().cpu().numpy()
        scale = torch.exp(self.scale.detach()).cpu().numpy()
        opacity = torch.sigmoid(self.opacity.detach()).cpu().numpy()
        color = torch.sigmoid(self.color.detach()).cpu().numpy()
        is_body = self.is_body.detach().cpu().numpy().astype(np.uint8)
        with path.open("w", encoding="utf-8") as handle:
            handle.write("ply\nformat ascii 1.0\n")
            handle.write(f"element vertex {len(xyz)}\n")
            for name in ("x", "y", "z", "scale_x", "scale_y", "scale_z", "opacity", "red", "green", "blue", "is_body"):
                typ = "uchar" if name in {"red", "green", "blue", "is_body"} else "float"
                handle.write(f"property {typ} {name}\n")
            handle.write("end_header\n")
            rgb = np.clip(color * 255.0, 0, 255).astype(np.uint8)
            for i in range(len(xyz)):
                handle.write(
                    f"{xyz[i,0]:.8f} {xyz[i,1]:.8f} {xyz[i,2]:.8f} {scale[i,0]:.8f} {scale[i,1]:.8f} {scale[i,2]:.8f} "
                    f"{opacity[i,0]:.8f} {rgb[i,0]} {rgb[i,1]} {rgb[i,2]} {int(is_body[i])}\n"
                )

    @classmethod
    def load_ply(cls, path: str | Path, device: str = "cpu") -> "GaussianModel":
        with Path(path).open("r", encoding="utf-8") as handle:
            lines = handle.readlines()
        end = lines.index("end_header\n")
        data = np.asarray([[float(v) for v in line.split()] for line in lines[end + 1 :]], dtype=np.float32)
        xyz = torch.as_tensor(data[:, 0:3], device=device)
        scale = torch.log(torch.as_tensor(data[:, 3:6], device=device).clamp_min(1e-6))
        opacity = torch.logit(torch.as_tensor(data[:, 6:7], device=device).clamp(1e-4, 1 - 1e-4))
        color = torch.logit(torch.as_tensor(data[:, 7:10] / 255.0, device=device).clamp(1e-4, 1 - 1e-4))
        rot = torch.zeros((len(data), 4), device=device)
        rot[:, 0] = 1.0
        return cls(xyz, scale, rot, opacity, color, torch.as_tensor(data[:, 10] > 0.5, device=device))
