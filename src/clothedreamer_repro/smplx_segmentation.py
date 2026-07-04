"""SMPL-X segmentation and ID-mask helpers.

ClotheDreamer-style initialization uses an ID mask over the body surface: GPT
or rules choose garment/body part IDs, then only those body vertices are sampled
for clothing Gaussians. This is different from a UV mask, which lives in 2D UV
texture space and is optional for texture/template workflows.
"""

from __future__ import annotations

import numpy as np

COARSE_TO_FINE = {
    "left_arm": ["left_upper_arm", "left_forearm"],
    "right_arm": ["right_upper_arm", "right_forearm"],
    "left_leg": ["left_thigh", "left_calf"],
    "right_leg": ["right_thigh", "right_calf"],
}

FORCED_BODY_PARTS = {"head", "neck", "left_hand", "right_hand", "left_foot", "right_foot"}


def normalize_part_ids(part_ids: list[str]) -> list[str]:
    out: list[str] = []
    for part in part_ids:
        out.extend(COARSE_TO_FINE.get(part, [part]))
    return sorted(set(out))


def assign_height_based_parts(vertices: np.ndarray) -> list[str]:
    """Assign fine-enough fallback labels by position.

    Real reproduction should load official/generated SMPL-X part labels. This
    fallback keeps the code runnable and uses labels compatible with step2.
    """

    y = vertices[:, 1]
    x = vertices[:, 0]
    y_min, y_max = float(y.min()), float(y.max())
    h = max(y_max - y_min, 1e-6)
    yn = (y - y_min) / h
    labels: list[str] = []
    for xi, yi in zip(x, yn):
        abs_x = abs(float(xi))
        if yi > 0.84:
            labels.append("head")
        elif 0.76 < yi <= 0.84 and abs_x < 0.22:
            labels.append("neck")
        elif yi > 0.50:
            if xi > 0.34:
                labels.append("left_upper_arm" if yi > 0.66 else "left_forearm")
            elif xi < -0.34:
                labels.append("right_upper_arm" if yi > 0.66 else "right_forearm")
            else:
                labels.append("torso")
        elif yi > 0.42:
            labels.append("pelvis")
        elif yi > 0.20:
            labels.append("left_thigh" if xi >= 0.0 else "right_thigh")
        else:
            labels.append("left_calf" if xi >= 0.0 else "right_calf")
    return labels


def selected_vertex_mask(labels: list[str], selected_part_ids: list[str], force_body_parts: set[str] | None = None) -> np.ndarray:
    selected = set(normalize_part_ids(selected_part_ids))
    forced = force_body_parts or FORCED_BODY_PARTS
    return np.asarray([(label in selected) and (label not in forced) for label in labels], dtype=bool)


def build_id_masks(labels: list[str], selected_part_ids: list[str]) -> dict[str, np.ndarray]:
    cloth = selected_vertex_mask(labels, selected_part_ids)
    body = ~cloth
    return {"cloth": cloth, "body": body}
