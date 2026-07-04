"""Stage 1 DCGS optimization loop."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

from .garment_parser import GarmentParseResult
from .gaussian_model import GaussianModel
from .gaussian_renderer import GaussianRenderer, fixed_camera, random_camera
from .sds.rgbd_sds import BidirectionalRGBDSDS


def _save_image(tensor: torch.Tensor, path: Path) -> None:
    image = tensor.detach().cpu()[0].clamp(0, 1)
    if image.shape[0] == 1:
        image = image.repeat(3, 1, 1)
    arr = (image.permute(1, 2, 0).numpy() * 255).astype("uint8")
    Image.fromarray(arr).save(path)


class DCGSOptimizer:
    def __init__(self, model: GaussianModel, renderer: GaussianRenderer, parse: GarmentParseResult, config: dict | None = None) -> None:
        self.model = model
        self.renderer = renderer
        self.parse = parse
        self.cfg = config or {}
        self.guidance = BidirectionalRGBDSDS(depth_weight=float(self.cfg.get("depth_weight", 0.0)))

    def _prune_if_needed(self, step: int) -> None:
        cloth = self.model.get_cloth_gaussians()
        if cloth.xyz.numel() == 0:
            return
        if self.parse.loose:
            if step != int(self.cfg.get("loose_prune_iter", 1800)):
                return
            scale_thr = float(self.cfg.get("scale_threshold", 0.007)) * float(self.cfg.get("loose_scale_factor", 0.5))
        else:
            start, end, interval = int(self.cfg.get("prune_start", 1700)), int(self.cfg.get("prune_end", 2100)), int(self.cfg.get("prune_interval", 100))
            if step < start or step > end or step % interval != 0:
                return
            scale_thr = float(self.cfg.get("scale_threshold", 0.007))
        opacity = torch.sigmoid(cloth.opacity.detach()).flatten()
        scale = torch.nn.functional.softplus(cloth.scale.detach()).mean(dim=-1)
        keep = (opacity > float(self.cfg.get("opacity_threshold", 0.03))) | (scale > scale_thr)
        if int(keep.sum()) >= 16:
            self.model.prune_cloth(keep)

    def train(self, out_dir: str | Path) -> dict:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        total_iters = int(self.cfg.get("total_iters", 20))
        save_interval = int(self.cfg.get("save_interval", 10))
        res = int(self.cfg.get("render_resolution", 96))
        lr = float(self.cfg.get("lr", 2e-2))
        optimizer = torch.optim.Adam(self.model.enable_cloth_optimization(), lr=lr)
        log: dict[str, list[float] | int] = {"loss_total": [], "cloth_count": int(self.model.is_cloth.sum())}
        for step in range(total_iters + 1):
            optimizer.zero_grad(set_to_none=True)
            cam = fixed_camera("front", res, str(self.model.xyz.device)) if step == 0 else random_camera(int(self.cfg.get("batch_size", 1)), res, str(self.model.xyz.device))
            all_render = self.renderer.render_all(self.model, cam)
            cloth_render = self.renderer.render_cloth_only(self.model, cam)
            losses = self.guidance(all_render, cloth_render, self.parse.whole_prompt, self.parse.garment_prompt)
            loss = losses["loss_total"]
            log["loss_total"].append(float(loss.detach().cpu()))
            if step == 0 or step == total_iters or (save_interval > 0 and step % save_interval == 0):
                debug_cam = fixed_camera("front", res, str(self.model.xyz.device))
                _save_image(self.renderer.render_all(self.model, debug_cam)["rgb"], out / f"all_{step:04d}.png")
                _save_image(self.renderer.render_body_only(self.model, debug_cam)["rgb"], out / f"body_{step:04d}.png")
                cloth_debug = self.renderer.render_cloth_only(self.model, debug_cam)
                _save_image(cloth_debug["rgb"], out / f"cloth_{step:04d}.png")
                _save_image(cloth_debug["depth"], out / f"depth_{step:04d}.png")
                _save_image(cloth_debug["alpha"], out / f"alpha_{step:04d}.png")
            if step == total_iters:
                break
            loss.backward()
            self.model.zero_body_grad()
            optimizer.step()
            self._prune_if_needed(step)
        self.model.save_ply(out / "final.ply")
        log["cloth_count"] = int(self.model.is_cloth.sum())
        with (out / "training_log.json").open("w", encoding="utf-8") as handle:
            json.dump(log, handle, indent=2)
        return log
