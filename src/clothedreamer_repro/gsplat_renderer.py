"""gsplat-backed 3D Gaussian rasterizer for Stage 1.

This renderer adapts the project GaussianModel to nerfstudio-project/gsplat.
It is intended to replace the lightweight fallback renderer when CUDA gsplat is
available in the active Python environment.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .gaussian_model import GaussianModel, GaussianSubset
from .gaussian_renderer import OrbitCamera


@dataclass
class GsplatCameraMatrices:
    viewmats: torch.Tensor
    intrinsics: torch.Tensor


class GsplatGaussianRenderer:
    def __init__(
        self,
        resolution: int = 128,
        background: float = 0.92,
        fov_degrees: float = 49.1,
        near_plane: float = 0.01,
        far_plane: float = 100.0,
        packed: bool = False,
        rasterize_mode: str = "classic",
    ) -> None:
        self.resolution = int(resolution)
        self.background = float(background)
        self.fov_degrees = float(fov_degrees)
        self.near_plane = float(near_plane)
        self.far_plane = float(far_plane)
        self.packed = bool(packed)
        self.rasterize_mode = rasterize_mode
        try:
            import gsplat  # noqa: F401
        except Exception as exc:
            raise RuntimeError("renderer_backend=gsplat requires the gsplat Python package in this environment.") from exc

    def _rotation_rows(self, camera: OrbitCamera) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ca, sa = torch.cos(camera.azimuth), torch.sin(camera.azimuth)
        ce, se = torch.cos(camera.elevation), torch.sin(camera.elevation)
        row0 = torch.stack([ca, torch.zeros_like(ca), sa], dim=-1)
        row1 = torch.stack([sa * se, ce, -ca * se], dim=-1)
        row2 = torch.stack([-sa * ce, se, ca * ce], dim=-1)
        return row0, row1, row2

    def _camera_matrices(self, camera: OrbitCamera, device: torch.device, dtype: torch.dtype) -> GsplatCameraMatrices:
        batch = int(camera.azimuth.numel())
        row0, row1, row2 = self._rotation_rows(camera)
        viewmats = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).repeat(batch, 1, 1)
        viewmats[:, 0, :3] = row0.to(device=device, dtype=dtype)
        viewmats[:, 1, :3] = row1.to(device=device, dtype=dtype)
        viewmats[:, 2, :3] = row2.to(device=device, dtype=dtype)
        viewmats[:, 2, 3] = camera.distance.to(device=device, dtype=dtype)

        res = float(camera.resolution or self.resolution)
        fov = torch.tensor(self.fov_degrees * 3.141592653589793 / 180.0, dtype=dtype, device=device)
        focal = 0.5 * res / torch.tan(0.5 * fov)
        intrinsics = torch.zeros((batch, 3, 3), dtype=dtype, device=device)
        intrinsics[:, 0, 0] = focal
        intrinsics[:, 1, 1] = focal
        intrinsics[:, 0, 2] = res * 0.5
        intrinsics[:, 1, 2] = res * 0.5
        intrinsics[:, 2, 2] = 1.0
        return GsplatCameraMatrices(viewmats=viewmats, intrinsics=intrinsics)

    def _normalized_means(self, subset: GaussianSubset) -> torch.Tensor:
        center = (subset.xyz.detach().amax(dim=0) + subset.xyz.detach().amin(dim=0)) * 0.5
        extent = (subset.xyz.detach() - center).abs().amax().clamp_min(1e-6)
        return (subset.xyz - center) / (extent * 1.25)

    def render_subset(self, subset: GaussianSubset, camera: OrbitCamera) -> dict[str, torch.Tensor]:
        if not subset.xyz.is_cuda:
            raise RuntimeError("renderer_backend=gsplat requires CUDA tensors. Run with --device cuda:0.")
        try:
            import gsplat
        except Exception as exc:
            raise RuntimeError("renderer_backend=gsplat requires the gsplat Python package.") from exc

        res = int(camera.resolution or self.resolution)
        means = self._normalized_means(subset).contiguous()
        quats = F.normalize(subset.rotation, dim=-1, eps=1e-8).contiguous()
        scales = torch.exp(subset.scale).clamp(1e-4, 0.25).contiguous()
        opacities = torch.sigmoid(subset.opacity).flatten().contiguous()
        colors = torch.sigmoid(subset.color).contiguous()
        mats = self._camera_matrices(camera, means.device, means.dtype)
        
        if self.packed:
            backgrounds = torch.full((3,), self.background, dtype=means.dtype, device=means.device)
        else:
            backgrounds = torch.full((int(camera.azimuth.numel()), 3), self.background, dtype=means.dtype, device=means.device)
        try:
            rendered, alpha, info = gsplat.rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=mats.viewmats,
                Ks=mats.intrinsics,
                width=res,
                height=res,
                near_plane=self.near_plane,
                far_plane=self.far_plane,
                packed=self.packed,
                backgrounds=backgrounds,
                render_mode="RGB+ED",
                rasterize_mode=self.rasterize_mode,  # type: ignore[arg-type]
            )
        except RuntimeError as exc:
            if "Ninja is required" in str(exc):
                raise RuntimeError(
                    "gsplat is installed but its CUDA extension is not built. Install ninja in the castex env "
                    "(for example: /root/miniconda3/envs/castex/bin/pip install ninja), then rerun."
                ) from exc
            raise

        rgb = rendered[..., :3]
        depth = rendered[..., 3:4]
        finite = torch.isfinite(depth)
        depth = torch.where(finite, depth, torch.zeros_like(depth))
        if depth.numel() > 0:
            d_min = depth[alpha > 1e-5].min() if torch.any(alpha > 1e-5) else depth.min()
            d_max = depth[alpha > 1e-5].max() if torch.any(alpha > 1e-5) else depth.max()
            depth = (depth - d_min) / (d_max - d_min).clamp_min(1e-6)
        return {
            "rgb": rgb.permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0),
            "depth": depth.permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0),
            "alpha": alpha.permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0),
            "info": info,
        }

    def render_all(self, model: GaussianModel, camera: OrbitCamera) -> dict[str, torch.Tensor]:
        return self.render_subset(model.get_all_gaussians(), camera)

    def render_body_only(self, model: GaussianModel, camera: OrbitCamera) -> dict[str, torch.Tensor]:
        return self.render_subset(model.get_body_gaussians(), camera)

    def render_cloth_only(self, model: GaussianModel, camera: OrbitCamera) -> dict[str, torch.Tensor]:
        return self.render_subset(model.get_cloth_gaussians(), camera)
