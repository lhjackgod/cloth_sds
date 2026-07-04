from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..config import load_config
from ..dcgs_initializer import initialize_dcgs
from ..dcgs_optimizer import DCGSOptimizer
from ..garment_parser import parse_garment_prompt
from ..renderer_factory import build_gaussian_renderer
from ..gpt_garment_parser import parse_garment_prompt_gpt
from ..id_mask_builder import save_id_mask_artifacts
from ..smplx_body import load_smplx_body


def _resolve_data_paths(cfg: dict) -> dict:
    paths = load_config(cfg.get("data_paths_config")) if cfg.get("data_paths_config") else {}
    smplx = paths.get("smplx", {}) if isinstance(paths, dict) else {}
    id_masks = paths.get("id_masks", {}) if isinstance(paths, dict) else {}
    return {
        "mesh_path": cfg.get("smplx_mesh_path") or smplx.get("mesh_path"),
        "part_labels_path": cfg.get("part_labels_path") or smplx.get("part_labels_path"),
        "id_mask_output_dir": cfg.get("id_mask_output_dir") or id_masks.get("output_dir") or "step3/data/id_masks",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="step3/configs/clothedreamer_stage1.yaml")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--smplx_mesh")
    parser.add_argument("--part_labels")
    parser.add_argument("--out", default="step3/outputs/stage1_gaussians")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_gpt_parser", action="store_true")
    parser.add_argument("--gpt_model", default="gpt-4.1-mini")
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths = _resolve_data_paths(cfg)
    if args.use_gpt_parser or str(cfg.get("prompt_parser", "rule")).lower() == "gpt":
        parse = parse_garment_prompt_gpt(args.prompt, model=args.gpt_model, use_gpt=True)
    else:
        parse = parse_garment_prompt(args.prompt)
    mesh_path = args.smplx_mesh or paths["mesh_path"]
    part_labels = args.part_labels or paths["part_labels_path"]
    body = load_smplx_body(mesh_path, part_labels)
    id_mask_paths = save_id_mask_artifacts(body, parse, paths["id_mask_output_dir"])
    model = initialize_dcgs(body, parse.selected_body_part_ids, cfg, args.device)
    renderer = build_gaussian_renderer(cfg)
    log = DCGSOptimizer(model, renderer, parse, cfg).train(args.out)
    with (Path(args.out) / "parse_result.json").open("w", encoding="utf-8") as handle:
        json.dump({**parse.__dict__, "id_mask_paths": id_mask_paths}, handle, indent=2)
    print(json.dumps({"out": args.out, "cloth_count": log["cloth_count"], "id_mask_paths": id_mask_paths}, indent=2))


if __name__ == "__main__":
    main()
