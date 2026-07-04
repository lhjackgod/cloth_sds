"""Renderer backend selection for Stage 1."""

from __future__ import annotations

from .gaussian_renderer import GaussianRenderer


def build_gaussian_renderer(config: dict | None = None):
    cfg = config or {}
    backend = str(cfg.get("renderer_backend", "fallback")).lower()
    resolution = int(cfg.get("render_resolution", 96))
    background = float(cfg.get("render_background", 0.92))
    if backend in {"fallback", "simple", "torch", "minimal"}:
        return GaussianRenderer(resolution=resolution, background=background)
    if backend == "gsplat":
        from .gsplat_renderer import GsplatGaussianRenderer

        return GsplatGaussianRenderer(
            resolution=resolution,
            background=background,
            fov_degrees=float(cfg.get("camera_fov_degrees", 49.1)),
            near_plane=float(cfg.get("near_plane", 0.01)),
            far_plane=float(cfg.get("far_plane", 100.0)),
            packed=bool(cfg.get("gsplat_packed", False)),
            rasterize_mode=str(cfg.get("gsplat_rasterize_mode", "classic")),
        )
    raise ValueError(f"Unknown renderer_backend: {backend}")
