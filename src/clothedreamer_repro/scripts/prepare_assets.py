"""Validate and prepare SMPL-X/UV/part-label assets for step3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import load_config
from ..parte_segmentation import write_part_labels_from_parte
from ..template.mesh_loader import load_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="step3/configs/data_paths.yaml")
    parser.add_argument("--parte_segmentation", default="PARTE_RELEASE/data/body_data/smplx_vert_segmentation.json")
    parser.add_argument("--write_missing_part_labels", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    smplx = cfg.get("smplx", {})
    mesh_path = Path(smplx.get("mesh_path", "step3/data/smplx/generated/smplx_template.obj"))
    labels_path = Path(smplx.get("part_labels_path", "step3/data/smplx/generated/part_labels.json"))
    uv_npz_path = Path(smplx.get("uv_npz_path", "step3/data/smplx/generated/uv_data.npz"))

    report: dict[str, object] = {
        "mesh_path": str(mesh_path),
        "part_labels_path": str(labels_path),
        "uv_npz_path": str(uv_npz_path),
        "mesh_exists": mesh_path.exists(),
        "part_labels_exists": labels_path.exists(),
        "uv_npz_exists": uv_npz_path.exists(),
    }
    if not mesh_path.exists():
        raise SystemExit(f"Missing SMPL-X generated mesh: {mesh_path}")

    mesh = load_obj(mesh_path, require_uv=False)
    report["num_vertices"] = int(len(mesh.vertices))
    report["num_faces"] = int(len(mesh.faces))

    if labels_path.exists():
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        report["num_part_labels"] = len(labels)
        report["part_label_match"] = len(labels) == len(mesh.vertices)
        report["unique_part_labels"] = sorted(set(labels))
    elif args.write_missing_part_labels:
        labels = write_part_labels_from_parte(args.parte_segmentation, len(mesh.vertices), labels_path)
        report["num_part_labels"] = len(labels)
        report["part_label_match"] = True
        report["unique_part_labels"] = sorted(set(labels))
        report["part_labels_written"] = str(labels_path)
    else:
        report["part_label_match"] = False
        report["hint"] = "Run with --write_missing_part_labels to convert PARTE_RELEASE segmentation."

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
