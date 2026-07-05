from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image

from ..config import load_config
from ..dcgs_initializer import initialize_dcgs
from ..garment_parser import parse_garment_prompt
from ..gaussian_renderer import fixed_camera
from ..gpt_garment_parser import parse_garment_prompt_gpt
from ..renderer_factory import build_gaussian_renderer
from ..smplx_body import load_smplx_body


def _resolve_data_paths(cfg: dict) -> dict:
    paths = load_config(cfg.get("data_paths_config")) if cfg.get("data_paths_config") else {}
    smplx = paths.get("smplx", {}) if isinstance(paths, dict) else {}
    return {
        "mesh_path": cfg.get("smplx_mesh_path") or smplx.get("mesh_path"),
        "part_labels_path": cfg.get("part_labels_path") or smplx.get("part_labels_path"),
    }


def _save_image(tensor: torch.Tensor, path: Path) -> None:
    image = tensor.detach().cpu()[0].clamp(0, 1)
    if image.shape[0] == 1:
        image = image.repeat(3, 1, 1)
    arr = (image.permute(1, 2, 0).numpy() * 255).astype("uint8")
    Image.fromarray(arr).save(path)


def _stats(model) -> dict:
    with torch.no_grad():
        xyz = model.xyz.detach()
        scale = torch.exp(model.scale.detach())
        opacity = torch.sigmoid(model.opacity.detach())
        color = torch.sigmoid(model.color.detach())
        cloth = model.is_cloth
        body = model.is_body
        return {
            "num_gaussians": int(xyz.shape[0]),
            "num_body_gaussians": int(body.sum()),
            "num_cloth_gaussians": int(cloth.sum()),
            "xyz_min": xyz.amin(dim=0).cpu().tolist(),
            "xyz_max": xyz.amax(dim=0).cpu().tolist(),
            "scale_min": float(scale.min().cpu()),
            "scale_mean": float(scale.mean().cpu()),
            "scale_max": float(scale.max().cpu()),
            "opacity_mean": float(opacity.mean().cpu()),
            "body_opacity_mean": float(opacity[body].mean().cpu()) if bool(body.any()) else None,
            "cloth_opacity_mean": float(opacity[cloth].mean().cpu()) if bool(cloth.any()) else None,
            "body_color_mean": color[body].mean(dim=0).cpu().tolist() if bool(body.any()) else None,
            "cloth_color_mean": color[cloth].mean(dim=0).cpu().tolist() if bool(cloth.any()) else None,
        }


def render_initialized_dcgs(
    *,
    config_path: str | Path,
    prompt: str,
    out_dir: str | Path,
    device: str,
    resolution: int,
    views: list[str],
    renderer_backend: str | None = None,
    use_gpt_parser: bool = False,
    gpt_model: str = "gpt-4.1-mini",
) -> dict:
    cfg = load_config(config_path)
    stage_cfg = dict(cfg.get("stage1", cfg))
    stage_cfg["render_resolution"] = int(resolution)
    if renderer_backend is not None:
        stage_cfg["renderer_backend"] = renderer_backend

    parser_mode = str(stage_cfg.get("prompt_parser", "rule")).lower()
    parse = (
        parse_garment_prompt_gpt(prompt, model=gpt_model, use_gpt=True)
        if use_gpt_parser or parser_mode == "gpt"
        else parse_garment_prompt(prompt)
    )

    paths = _resolve_data_paths(stage_cfg)
    body = load_smplx_body(paths["mesh_path"], paths["part_labels_path"])
    model = initialize_dcgs(body, parse.selected_body_part_ids, stage_cfg, device)
    renderer = build_gaussian_renderer(stage_cfg)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_ply(out / "init.ply")

    view_outputs: dict[str, dict[str, str]] = {}
    for view in views:
        cam = fixed_camera(view, int(resolution), str(model.xyz.device))
        all_render = renderer.render_all(model, cam)
        body_render = renderer.render_body_only(model, cam)
        cloth_render = renderer.render_cloth_only(model, cam)
        paths_for_view = {
            "all_rgb": str(out / f"{view}_all_rgb.png"),
            "body_rgb": str(out / f"{view}_body_rgb.png"),
            "cloth_rgb": str(out / f"{view}_cloth_rgb.png"),
            "cloth_depth": str(out / f"{view}_cloth_depth.png"),
            "cloth_alpha": str(out / f"{view}_cloth_alpha.png"),
        }
        _save_image(all_render["rgb"], Path(paths_for_view["all_rgb"]))
        _save_image(body_render["rgb"], Path(paths_for_view["body_rgb"]))
        _save_image(cloth_render["rgb"], Path(paths_for_view["cloth_rgb"]))
        _save_image(cloth_render["depth"], Path(paths_for_view["cloth_depth"]))
        _save_image(cloth_render["alpha"], Path(paths_for_view["cloth_alpha"]))
        view_outputs[view] = paths_for_view

    result = {
        "out_dir": str(out),
        "renderer_backend": str(stage_cfg.get("renderer_backend", "fallback")),
        "resolution": int(resolution),
        "init_ply": str(out / "init.ply"),
        "parse_result": asdict(parse),
        "gaussian_stats": _stats(model),
        "views": view_outputs,
    }
    with (out / "init_render_result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Render initialized DCGS/3DGS splats without optimization.")
    parser.add_argument("--config", default="step3/configs/clothedreamer_stage1.yaml")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", default="step3/outputs/dcgs_init_render")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--views", default="front,back,left,right")
    parser.add_argument("--renderer_backend", choices=["fallback", "gsplat"])
    parser.add_argument("--use_gpt_parser", action="store_true")
    parser.add_argument("--gpt_model", default="gpt-4.1-mini")
    args = parser.parse_args()
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    result = render_initialized_dcgs(
        config_path=args.config,
        prompt=args.prompt,
        out_dir=args.out,
        device=args.device,
        resolution=args.resolution,
        views=views,
        renderer_backend=args.renderer_backend,
        use_gpt_parser=args.use_gpt_parser,
        gpt_model=args.gpt_model,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
