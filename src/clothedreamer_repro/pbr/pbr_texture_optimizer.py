from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..gaussian_renderer import fixed_camera, random_camera
from ..losses.regularizers import total_variation
from ..sds.stable_diffusion_sds import StableDiffusionSDS
from ..template.mesh_loader import save_textured_obj
from .pbr_maps import PBRMaps
from .pbr_renderer import PBRRenderer
from .saturation_regularizer import saturation_loss, saturation_metrics


def _save_map(tensor: torch.Tensor, path: Path) -> None:
    arr = tensor.detach().cpu().clamp(0, 1).numpy()
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    Image.fromarray((arr * 255).astype("uint8")).save(path)


def _save_render(tensor: torch.Tensor, path: Path) -> None:
    arr = tensor.detach().cpu()[0].clamp(0, 1).permute(1, 2, 0).numpy()
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    Image.fromarray((arr * 255).astype("uint8")).save(path)


class PBRTextureOptimizer:
    def __init__(self, mesh, prompt: str, config: dict | None = None, device: str = "cuda:0") -> None:
        self.mesh = mesh
        self.prompt = prompt
        self.cfg = config or {}
        self.device = device
        self.maps = PBRMaps(int(self.cfg.get("texture_resolution", 512)), device=device)
        self.guidance = StableDiffusionSDS(mode=str(self.cfg.get("sds_mode", "dummy")))
        self.renderer = PBRRenderer(mesh, int(self.cfg.get("render_resolution", 256)), device=device)

    def train(self, out_dir: str | Path) -> dict:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        vertices = torch.as_tensor(self.mesh.vertices, dtype=torch.float32, device=self.device)
        opt = torch.optim.Adam(self.maps.parameters(), lr=float(self.cfg.get("lr", 1e-2)))
        steps = int(self.cfg.get("steps", 50))
        save_interval = int(self.cfg.get("save_interval", 25))
        res = int(self.cfg.get("render_resolution", 256))
        lambda_sat = float(self.cfg.get("lambda_sat", 0.1))
        lambda_tv = float(self.cfg.get("lambda_tv", 0.01))
        lambda_material = float(self.cfg.get("lambda_material", 0.05))
        curves = {"loss_total": [], "loss_sds": [], "loss_sat": []}
        for step in range(steps + 1):
            opt.zero_grad(set_to_none=True)
            cam = fixed_camera("front", res, self.device) if step == 0 else random_camera(int(self.cfg.get("batch_size", 1)), res, self.device)
            render = self.renderer.render(vertices, self.maps, cam)
            loss_sds = self.guidance(render["rgb"], self.prompt)
            loss_sat = saturation_loss(self.maps.albedo_map, float(self.cfg.get("saturation_threshold", 0.75)))
            loss_tv = total_variation(self.maps.albedo_map) + total_variation(self.maps.roughness_map)
            metallic_target = 0.35 if any(w in self.prompt.lower() for w in ("metallic", "silver", "gold", "chrome")) else 0.03
            loss_material = (self.maps.metallic_map.mean() - metallic_target) ** 2
            loss = loss_sds + lambda_sat * loss_sat + lambda_tv * loss_tv + lambda_material * loss_material
            curves["loss_total"].append(float(loss.detach().cpu()))
            curves["loss_sds"].append(float(loss_sds.detach().cpu()))
            curves["loss_sat"].append(float(loss_sat.detach().cpu()))
            if step == 0 or step == steps or (save_interval > 0 and step % save_interval == 0):
                _save_render(render["rgb"], out / f"pbr_shaded_{step:04d}.png")
                _save_render(render["albedo_render"], out / f"albedo_render_{step:04d}.png")
                _save_render(render["roughness_render"], out / f"roughness_render_{step:04d}.png")
                _save_render(render["metallic_render"], out / f"metallic_render_{step:04d}.png")
            if step == steps:
                break
            loss.backward()
            opt.step()
            self.maps.clamp_()
        _save_map(self.maps.albedo_map, out / "albedo.png")
        _save_map(self.maps.roughness_map, out / "roughness.png")
        _save_map(self.maps.metallic_map, out / "metallic.png")
        save_textured_obj(self.mesh, out)
        metrics = {**saturation_metrics(self.maps.albedo_map), "loss_curves": curves}
        with (out / "saturation_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
        return metrics
