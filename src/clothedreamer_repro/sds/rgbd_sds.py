"""Bidirectional RGBD SDS used by the DCGS optimizer."""

from __future__ import annotations

import torch

from .stable_diffusion_sds import StableDiffusionSDS


class BidirectionalRGBDSDS:
    def __init__(self, rgb_sds: StableDiffusionSDS | None = None, depth_weight: float = 0.0) -> None:
        self.rgb_sds = rgb_sds or StableDiffusionSDS(mode="dummy")
        self.depth_weight = float(depth_weight)

    def __call__(
        self,
        render_all: dict[str, torch.Tensor],
        render_cloth: dict[str, torch.Tensor],
        whole_prompt: str,
        garment_prompt: str,
        pose_condition: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        loss_avatar = self.rgb_sds(render_all["rgb"], whole_prompt, pose_condition)
        loss_garment = self.rgb_sds(render_cloth["rgb"], garment_prompt, pose_condition)
        loss_depth = torch.zeros((), dtype=loss_avatar.dtype, device=loss_avatar.device)
        if self.depth_weight > 0:
            loss_depth = render_cloth["depth"].var() * self.depth_weight
        return {"loss_avatar": loss_avatar, "loss_garment": loss_garment, "loss_depth": loss_depth, "loss_total": loss_avatar + loss_garment + loss_depth}
