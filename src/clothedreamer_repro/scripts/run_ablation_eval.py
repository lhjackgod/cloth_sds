from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..gaussian_model import GaussianModel
from ..pbr.saturation_regularizer import saturation_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_ply", required=True)
    parser.add_argument("--pbr_albedo", required=True)
    parser.add_argument("--out", default="step3/outputs/eval/metrics.json")
    args = parser.parse_args()
    baseline = GaussianModel.load_ply(args.baseline_ply)
    baseline_metrics = saturation_metrics(torch.sigmoid(baseline.color[baseline.is_cloth]))
    from PIL import Image
    import numpy as np

    albedo = torch.as_tensor(np.asarray(Image.open(args.pbr_albedo).convert("RGB")), dtype=torch.float32) / 255.0
    ours_metrics = saturation_metrics(albedo)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump({"baseline_direct_rgb": baseline_metrics, "ours_pbr_refinement": ours_metrics}, handle, indent=2)
    print(out)


if __name__ == "__main__":
    main()
