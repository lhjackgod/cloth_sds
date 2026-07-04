"""Unified ClotheDreamer reproduction pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .config import load_config
from .dcgs_initializer import initialize_dcgs
from .dcgs_optimizer import DCGSOptimizer
from .garment_parser import parse_garment_prompt
from .renderer_factory import build_gaussian_renderer
from .gpt_garment_parser import parse_garment_prompt_gpt
from .id_mask_builder import save_id_mask_artifacts
from .pbr.pbr_texture_optimizer import PBRTextureOptimizer
from .smplx_body import BodyMesh, load_smplx_body
from .template.mesh_loader import load_obj


@dataclass
class PipelineResult:
    out_dir: str
    stage1_ply: str
    parse_result: dict
    id_mask_paths: dict[str, str]
    stage2_dir: str | None = None
    stage2_metrics: dict | None = None
    stage2_skipped: str | None = None


def _nested_data_paths(stage_cfg: dict) -> dict:
    paths = load_config(stage_cfg.get("data_paths_config")) if stage_cfg.get("data_paths_config") else {}
    smplx = paths.get("smplx", {}) if isinstance(paths, dict) else {}
    id_masks = paths.get("id_masks", {}) if isinstance(paths, dict) else {}
    return {
        "mesh_path": stage_cfg.get("smplx_mesh_path") or smplx.get("mesh_path"),
        "part_labels_path": stage_cfg.get("part_labels_path") or smplx.get("part_labels_path"),
        "id_mask_output_dir": stage_cfg.get("id_mask_output_dir") or id_masks.get("output_dir") or "step3/data/id_masks",
    }


def load_body_for_pipeline(stage_cfg: dict) -> BodyMesh:
    paths = _nested_data_paths(stage_cfg)
    return load_smplx_body(paths["mesh_path"], paths["part_labels_path"])


def run_pipeline(
    *,
    config_path: str | Path,
    prompt: str,
    out_dir: str | Path = "step3/outputs/pipeline",
    template_mesh: str | Path | None = None,
    device: str | None = None,
    use_gpt_parser: bool = False,
    gpt_model: str = "gpt-4.1-mini",
    run_stage2: bool = True,
) -> PipelineResult:
    cfg = load_config(config_path)
    stage1_cfg = cfg.get("stage1", cfg)
    stage2_cfg = cfg.get("stage2", {})
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    parser_mode = str(stage1_cfg.get("prompt_parser", "rule")).lower()
    parse = (
        parse_garment_prompt_gpt(prompt, model=gpt_model, use_gpt=True)
        if use_gpt_parser or parser_mode == "gpt"
        else parse_garment_prompt(prompt)
    )

    body = load_body_for_pipeline(stage1_cfg)
    paths = _nested_data_paths(stage1_cfg)
    id_mask_paths = save_id_mask_artifacts(body, parse, paths["id_mask_output_dir"])

    stage1_out = out / "stage1_gaussians"
    model = initialize_dcgs(body, parse.selected_body_part_ids, stage1_cfg, device)
    renderer = build_gaussian_renderer(stage1_cfg)
    DCGSOptimizer(model, renderer, parse, stage1_cfg).train(stage1_out)
    stage1_ply = stage1_out / "final.ply"

    result = PipelineResult(
        out_dir=str(out),
        stage1_ply=str(stage1_ply),
        parse_result=asdict(parse),
        id_mask_paths=id_mask_paths,
    )

    if not run_stage2:
        result.stage2_skipped = "Stage 2 disabled by CLI/config."
    elif template_mesh is None:
        result.stage2_skipped = "PBR refinement requires a garment template mesh with UV."
    elif not str(device).startswith("cuda"):
        result.stage2_skipped = "PBR refinement requires CUDA+nvdiffrast."
    else:
        mesh = load_obj(template_mesh, require_uv=True)
        stage2_out = out / "stage2_textures"
        metrics = PBRTextureOptimizer(mesh, parse.garment_prompt, stage2_cfg, device).train(stage2_out)
        result.stage2_dir = str(stage2_out)
        result.stage2_metrics = metrics

    with (out / "pipeline_result.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(result), handle, indent=2)
    return result
