"""Stage 1 DCGS optimization loop with 3DGS-style training mechanics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from PIL import Image

from .garment_parser import GarmentParseResult
from .gaussian_model import GaussianModel, GaussianSubset
from .gaussian_renderer import GaussianRenderer, fixed_camera, random_camera
from .sds.rgbd_sds import BidirectionalRGBDSDS


def _save_image(tensor: torch.Tensor, path: Path) -> None:
    image = tensor.detach().cpu()[0].clamp(0, 1)
    if image.shape[0] == 1:
        image = image.repeat(3, 1, 1)
    arr = (image.permute(1, 2, 0).numpy() * 255).astype("uint8")
    Image.fromarray(arr).save(path)


class DCGS3DGSOptimizers:
    """gsplat simple_trainer-style one-optimizer-per-Gaussian-parameter setup."""

    def __init__(self, model: GaussianModel, cfg: dict, batch_size: int) -> None:
        self.model = model
        self.cfg = cfg
        self.batch_size = max(1, int(batch_size))
        self.optimizers = self._build()

    def _lr(self, name: str, fallback: float) -> float:
        return float(self.cfg.get(f"{name}_lr", self.cfg.get("lr", fallback))) * math.sqrt(self.batch_size)

    def _build(self) -> dict[str, torch.optim.Optimizer]:
        params = self.model.named_3dgs_parameters()
        lrs = {
            "means": self._lr("means", 1.6e-4),
            "scales": self._lr("scales", 5e-3),
            "quats": self._lr("quats", 1e-3),
            "opacities": self._lr("opacities", 5e-2),
            "colors": self._lr("colors", 2.5e-3),
        }
        optimizers: dict[str, torch.optim.Optimizer] = {}
        fused = bool(self.cfg.get("adam_fused", False)) and self.model.xyz.is_cuda
        for name, param in params.items():
            kwargs = {"lr": lrs[name], "eps": 1e-15, "betas": (0.9, 0.999)}
            if fused:
                kwargs["fused"] = True
            optimizers[name] = torch.optim.Adam([{"params": param, "name": name}], **kwargs)
        return optimizers

    def zero_grad(self) -> None:
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)

    def step(self) -> None:
        for optimizer in self.optimizers.values():
            optimizer.step()

    def rebuild(self) -> None:
        self.optimizers = self._build()


class DCGSDensificationStrategy:
    """Adaptive 3DGS densify/prune that only mutates clothing splats.

    ClotheDreamer uses one Gaussian model for correct body/garment compositing,
    while freezing body splats and only refining clothing splats.
    """

    def __init__(self, cfg: dict, loose: bool) -> None:
        self.cfg = cfg
        self.loose = loose
        self.refine_start = int(cfg.get("densify_start", 300))
        self.refine_stop = int(cfg.get("densify_end", 800))
        self.refine_every = int(cfg.get("densify_interval", 100))
        self.grow_grad2d = float(cfg.get("grow_grad2d", 2e-4))
        self.grow_scale3d = float(cfg.get("grow_scale3d", 0.01))
        self.prune_opa = float(cfg.get("opacity_threshold", 0.03))
        self.max_new_per_step = int(cfg.get("max_new_gaussians_per_step", 4096))
        self.grad2d: torch.Tensor | None = None
        self.count: torch.Tensor | None = None

    def pre_backward(self, render: dict[str, torch.Tensor]) -> None:
        info = render.get("info")
        if not isinstance(info, dict):
            return
        means2d = info.get("means2d")
        if torch.is_tensor(means2d):
            means2d.retain_grad()

    def _ensure_state(self, n: int, device: torch.device) -> None:
        if self.grad2d is None or self.grad2d.numel() != n:
            self.grad2d = torch.zeros(n, device=device)
            self.count = torch.zeros(n, device=device)

    def _update_from_info(self, render: dict[str, torch.Tensor]) -> None:
        info = render.get("info")
        if not isinstance(info, dict):
            return
        means2d = info.get("means2d")
        radii = info.get("radii")
        if not torch.is_tensor(means2d) or means2d.grad is None or not torch.is_tensor(radii):
            return
        n = means2d.shape[-2]
        self._ensure_state(n, means2d.device)
        assert self.grad2d is not None and self.count is not None
        grads = means2d.grad.detach().clone()
        width = float(info.get("width", 1.0))
        height = float(info.get("height", 1.0))
        n_cameras = float(info.get("n_cameras", max(1, grads.shape[0] if grads.ndim == 3 else 1)))
        grads[..., 0] *= width * 0.5 * n_cameras
        grads[..., 1] *= height * 0.5 * n_cameras
        if grads.ndim == 3:
            visible = (radii > 0.0).all(dim=-1) if radii.ndim == 3 else radii > 0.0
            ids = torch.where(visible)[1]
            vals = grads[visible].norm(dim=-1)
        else:
            ids = info.get("gaussian_ids")
            if not torch.is_tensor(ids):
                return
            vals = grads.norm(dim=-1)
        if ids.numel() == 0:
            return
        self.grad2d.index_add_(0, ids.long(), vals)
        self.count.index_add_(0, ids.long(), torch.ones_like(vals))

    def _split_or_duplicate(self, cloth: GaussianSubset, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if int(mask.sum()) == 0:
            empty = cloth.xyz[:0]
            return empty, cloth.scale[:0], cloth.rotation[:0], cloth.opacity[:0], cloth.color[:0]
        ids = torch.nonzero(mask, as_tuple=False).flatten()
        if ids.numel() > self.max_new_per_step:
            _, order = torch.topk((self.grad2d / self.count.clamp_min(1))[ids], self.max_new_per_step)
            ids = ids[order]
        xyz = cloth.xyz[ids].detach()
        scale = cloth.scale[ids].detach()
        std = torch.exp(scale).clamp(1e-4, 0.05)
        noise = torch.randn_like(xyz) * std
        new_xyz = xyz + noise
        new_scale = (scale + math.log(0.8)).clamp(math.log(1e-5), math.log(0.25))
        return new_xyz, new_scale, cloth.rotation[ids].detach(), cloth.opacity[ids].detach(), cloth.color[ids].detach()

    def _paper_prune_mask(self, cloth: GaussianSubset, step: int) -> torch.Tensor | None:
        if cloth.xyz.numel() == 0:
            return None
        if self.loose:
            if step != int(self.cfg.get("loose_prune_iter", 1800)):
                return None
            scale_thr = float(self.cfg.get("scale_threshold", 0.007)) * float(self.cfg.get("loose_scale_factor", 0.5))
        else:
            start = int(self.cfg.get("prune_start", 1700))
            end = int(self.cfg.get("prune_end", 2100))
            interval = int(self.cfg.get("prune_interval", 100))
            if step < start or step > end or step % interval != 0:
                return None
            scale_thr = float(self.cfg.get("scale_threshold", 0.007))
        opacity = torch.sigmoid(cloth.opacity.detach()).flatten()
        scale = torch.exp(cloth.scale.detach()).mean(dim=-1)
        return (opacity > self.prune_opa) | (scale > scale_thr)

    @torch.no_grad()
    def post_backward(self, model: GaussianModel, render: dict[str, torch.Tensor], step: int) -> bool:
        changed = False
        cloth = model.get_cloth_gaussians()
        self._update_from_info(render)
        if cloth.xyz.numel() > 0 and self.grad2d is not None and self.count is not None:
            if self.refine_start <= step <= self.refine_stop and self.refine_every > 0 and step % self.refine_every == 0:
                grad = self.grad2d / self.count.clamp_min(1)
                scale = torch.exp(cloth.scale.detach()).max(dim=-1).values
                grow = grad > self.grow_grad2d
                duplicate = grow & (scale <= self.grow_scale3d)
                split = grow & ~duplicate
                for mask in (duplicate, split):
                    new = self._split_or_duplicate(cloth, mask)
                    if new[0].numel() > 0:
                        model.append_cloth(*new)
                        changed = True
                self.grad2d = None
                self.count = None
        cloth = model.get_cloth_gaussians()
        keep = self._paper_prune_mask(cloth, step)
        if keep is not None and int(keep.sum()) >= 16 and int(keep.sum()) < keep.numel():
            model.prune_cloth(keep)
            changed = True
            self.grad2d = None
            self.count = None
        return changed


class DCGSOptimizer:
    def __init__(self, model: GaussianModel, renderer: GaussianRenderer, parse: GarmentParseResult, config: dict | None = None) -> None:
        self.model = model
        self.renderer = renderer
        self.parse = parse
        self.cfg = config or {}
        self.guidance = BidirectionalRGBDSDS(depth_weight=float(self.cfg.get("depth_weight", 0.0)))
        self.strategy = DCGSDensificationStrategy(self.cfg, loose=self.parse.loose)

    def train(self, out_dir: str | Path) -> dict:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        total_iters = int(self.cfg.get("total_iters", 20))
        save_interval = int(self.cfg.get("save_interval", 10))
        res = int(self.cfg.get("render_resolution", 96))
        batch_size = int(self.cfg.get("batch_size", 1))
        optim = DCGS3DGSOptimizers(self.model, self.cfg, batch_size=batch_size)
        log: dict[str, list[float] | int] = {
            "loss_total": [],
            "cloth_count_start": int(self.model.is_cloth.sum()),
            "cloth_count": int(self.model.is_cloth.sum()),
        }
        for step in range(total_iters + 1):
            optim.zero_grad()
            cam = fixed_camera("front", res, str(self.model.xyz.device)) if step == 0 else random_camera(batch_size, res, str(self.model.xyz.device))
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
            self.strategy.pre_backward(cloth_render)
            loss.backward()
            self.model.zero_body_grad()
            optim.step()
            if self.strategy.post_backward(self.model, cloth_render, step):
                optim.rebuild()
        self.model.save_ply(out / "final.ply")
        log["cloth_count"] = int(self.model.is_cloth.sum())
        with (out / "training_log.json").open("w", encoding="utf-8") as handle:
            json.dump(log, handle, indent=2)
        return log
