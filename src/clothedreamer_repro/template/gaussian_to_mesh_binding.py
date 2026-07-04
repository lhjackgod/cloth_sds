from __future__ import annotations

import torch


def nearest_gaussian_binding(mesh_vertices: torch.Tensor, gaussian_xyz: torch.Tensor) -> torch.Tensor:
    return torch.cdist(mesh_vertices, gaussian_xyz).argmin(dim=-1)
