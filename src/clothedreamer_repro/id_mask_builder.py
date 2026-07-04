"""Build and save ClotheDreamer-style body/cloth ID masks.

The paper figure labels this as an ID mask: prompt parsing selects body-part IDs,
and those IDs become a surface mask on SMPL-X vertices. It is not a UV mask.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .garment_parser import GarmentParseResult
from .smplx_body import BodyMesh
from .smplx_segmentation import build_id_masks


def build_vertex_id_masks(body: BodyMesh, parse: GarmentParseResult) -> dict[str, np.ndarray]:
    return build_id_masks(body.part_labels, parse.selected_body_part_ids)


def save_id_mask_artifacts(body: BodyMesh, parse: GarmentParseResult, out_dir: str | Path, stem: str = "id_mask") -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    masks = build_vertex_id_masks(body, parse)
    npz_path = out / f"{stem}.npz"
    json_path = out / f"{stem}.json"
    np.savez_compressed(
        npz_path,
        cloth=masks["cloth"].astype(np.uint8),
        body=masks["body"].astype(np.uint8),
        part_labels=np.asarray(body.part_labels),
        selected_body_part_ids=np.asarray(parse.selected_body_part_ids),
    )
    summary = {
        "parse": asdict(parse),
        "num_vertices": int(len(body.vertices)),
        "num_cloth_vertices": int(masks["cloth"].sum()),
        "num_body_vertices": int(masks["body"].sum()),
        "selected_body_part_ids": parse.selected_body_part_ids,
        "note": "This is a vertex/body-part ID mask for DCGS initialization, not a 2D UV mask.",
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return {"npz": str(npz_path), "json": str(json_path)}
