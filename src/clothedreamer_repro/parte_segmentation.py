"""Adapters for PARTE_RELEASE body-part vertex segmentation files."""

from __future__ import annotations

import json
from pathlib import Path


PARTE_TO_STEP3 = {
    "head": "head",
    "leftEye": "head",
    "rightEye": "head",
    "neck": "neck",
    "spine": "torso",
    "spine1": "torso",
    "spine2": "torso",
    "leftShoulder": "left_upper_arm",
    "leftArm": "left_upper_arm",
    "leftForeArm": "left_forearm",
    "leftHand": "left_hand",
    "leftHandIndex1": "left_hand",
    "rightShoulder": "right_upper_arm",
    "rightArm": "right_upper_arm",
    "rightForeArm": "right_forearm",
    "rightHand": "right_hand",
    "rightHandIndex1": "right_hand",
    "hips": "pelvis",
    "pelvis": "pelvis",
    "leftUpLeg": "left_thigh",
    "leftLeg": "left_calf",
    "leftFoot": "left_foot",
    "leftToeBase": "left_foot",
    "rightUpLeg": "right_thigh",
    "rightLeg": "right_calf",
    "rightFoot": "right_foot",
    "rightToeBase": "right_foot",
}


def load_parte_segmentation(path: str | Path) -> dict[str, list[int]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("PARTE segmentation must be a JSON object of part name to vertex indices")
    return {str(key): [int(v) for v in values] for key, values in data.items()}


def parte_to_vertex_labels(segmentation: dict[str, list[int]], num_vertices: int, default_label: str = "torso") -> list[str]:
    labels = [default_label for _ in range(num_vertices)]
    for parte_name, indices in segmentation.items():
        label = PARTE_TO_STEP3.get(parte_name, default_label)
        for index in indices:
            if 0 <= index < num_vertices:
                labels[index] = label
    return labels


def write_part_labels_from_parte(segmentation_path: str | Path, num_vertices: int, out_path: str | Path) -> list[str]:
    labels = parte_to_vertex_labels(load_parte_segmentation(segmentation_path), num_vertices)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(labels, handle, indent=2)
    return labels
