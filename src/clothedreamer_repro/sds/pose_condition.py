"""Pose condition image generation."""

from __future__ import annotations

import torch

from ..gaussian_renderer import OrbitCamera


def render_pose_condition(joints: torch.Tensor, camera: OrbitCamera) -> torch.Tensor:
    # Minimal placeholder: a blank control image keeps the interface stable.
    batch = int(camera.azimuth.numel())
    return torch.zeros((batch, 3, camera.resolution, camera.resolution), dtype=joints.dtype, device=joints.device)
