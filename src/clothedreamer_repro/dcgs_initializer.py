"""Initialize Disentangled Clothe Gaussian Splatting from body parts."""

from __future__ import annotations

import numpy as np
import torch

from .gaussian_model import GaussianModel
from .smplx_body import BodyMesh
from .smplx_segmentation import selected_vertex_mask


def _sample_vertices(vertices: np.ndarray, normals: np.ndarray, mask: np.ndarray, count: int, offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    ids = np.nonzero(mask)[0]
    if len(ids) == 0:
        ids = np.arange(len(vertices))
    pick = np.random.default_rng(1234).choice(ids, size=count, replace=len(ids) < count)
    return vertices[pick] + normals[pick] * offset, normals[pick]


def initialize_dcgs(body: BodyMesh, selected_part_ids: list[str], config: dict | None = None, device: str = "cpu") -> GaussianModel:
    cfg = config or {}
    n_body = int(cfg.get("num_body_samples", 2000))
    n_cloth = int(cfg.get("num_cloth_samples", max(512, n_body // 3)))
    scale_value = float(cfg.get("initial_scale", 0.018))
    body_xyz, _ = _sample_vertices(body.vertices, body.normals, np.ones(len(body.vertices), dtype=bool), n_body)
    selected = selected_vertex_mask(body.part_labels, selected_part_ids)
    cloth_xyz, _ = _sample_vertices(body.vertices, body.normals, selected, n_cloth, float(cfg.get("cloth_offset_along_normal", 0.025)))
    xyz = torch.as_tensor(np.concatenate([body_xyz, cloth_xyz], axis=0), dtype=torch.float32, device=device)
    scale = torch.full((len(xyz), 3), np.log(max(scale_value, 1e-6)), dtype=torch.float32, device=device)
    rotation = torch.zeros((len(xyz), 4), dtype=torch.float32, device=device)
    rotation[:, 0] = 1.0
    opacity = torch.full((len(xyz), 1), -0.2, dtype=torch.float32, device=device)
    color = torch.empty((len(xyz), 3), dtype=torch.float32, device=device)
    color[:n_body] = torch.logit(torch.tensor([0.72, 0.56, 0.46], device=device).clamp(1e-4, 1 - 1e-4))
    color[n_body:] = torch.logit(torch.tensor([0.50, 0.50, 0.50], device=device).clamp(1e-4, 1 - 1e-4))
    is_body = torch.zeros((len(xyz),), dtype=torch.bool, device=device)
    is_body[:n_body] = True
    return GaussianModel(xyz, scale, rotation, opacity, color, is_body)
