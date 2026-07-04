from __future__ import annotations

import argparse
import json

import torch

from ..config import load_config
from ..garment_parser import parse_garment_prompt
from ..pbr.pbr_texture_optimizer import PBRTextureOptimizer
from ..template.mesh_loader import load_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="step3/configs/pbr_refinement_stage2.yaml")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--stage1")
    parser.add_argument("--out", default="step3/outputs/stage2_textures")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not str(args.device).startswith("cuda"):
        raise SystemExit("PBR refinement requires CUDA+nvdiffrast. Use Stage 1 smoke tests on CPU, or run Stage 2 in the CasTex environment.")
    cfg = load_config(args.config)
    mesh = load_obj(args.mesh, require_uv=True)
    prompt = parse_garment_prompt(args.prompt).garment_prompt
    metrics = PBRTextureOptimizer(mesh, prompt, cfg, args.device).train(args.out)
    print(json.dumps({"out": args.out, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
