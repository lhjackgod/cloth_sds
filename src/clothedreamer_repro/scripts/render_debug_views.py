from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from ..gaussian_model import GaussianModel
from ..gaussian_renderer import GaussianRenderer, fixed_camera


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ply", required=True)
    parser.add_argument("--out", default="step3/outputs/debug_renders")
    parser.add_argument("--resolution", type=int, default=128)
    args = parser.parse_args()
    model = GaussianModel.load_ply(args.ply)
    renderer = GaussianRenderer(args.resolution)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("front", "back", "left", "right"):
        render = renderer.render_all(model, fixed_camera(name, args.resolution))
        arr = (render["rgb"][0].permute(1, 2, 0).detach().numpy().clip(0, 1) * 255).astype("uint8")
        Image.fromarray(arr).save(out / f"{name}.png")


if __name__ == "__main__":
    main()
