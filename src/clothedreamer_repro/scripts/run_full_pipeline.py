from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import torch

from ..pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="step3/configs/full_pipeline.yaml")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--template_mesh")
    parser.add_argument("--out", default="step3/outputs")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_gpt_parser", action="store_true")
    parser.add_argument("--gpt_model", default="gpt-4.1-mini")
    args = parser.parse_args()
    result = run_pipeline(
        config_path=args.config,
        prompt=args.prompt,
        out_dir=args.out,
        template_mesh=args.template_mesh,
        device=args.device,
        use_gpt_parser=args.use_gpt_parser,
        gpt_model=args.gpt_model,
    )
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
