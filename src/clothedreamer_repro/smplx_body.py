"""SMPL-X body loading and dummy body fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .smplx_segmentation import assign_height_based_parts
from .template.mesh_loader import load_obj


@dataclass
class BodyMesh:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    joints: np.ndarray
    part_labels: list[str]


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(vertices, dtype=np.float32)
    tri = vertices[faces.astype(np.int64)]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True).clip(1e-8)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-8)
    return normals.astype(np.float32)


def _ellipsoid(center: tuple[float, float, float], radius: tuple[float, float, float], rings: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    for i in range(rings + 1):
        theta = np.pi * i / rings
        for j in range(cols):
            phi = 2.0 * np.pi * j / cols
            verts.append([
                center[0] + radius[0] * np.sin(theta) * np.cos(phi),
                center[1] + radius[1] * np.cos(theta),
                center[2] + radius[2] * np.sin(theta) * np.sin(phi),
            ])
    faces = []
    for i in range(rings):
        for j in range(cols):
            a = i * cols + j
            b = i * cols + (j + 1) % cols
            c = (i + 1) * cols + j
            d = (i + 1) * cols + (j + 1) % cols
            faces.append([a, c, b])
            faces.append([b, c, d])
    return np.asarray(verts, np.float32), np.asarray(faces, np.int32)


def create_dummy_body() -> BodyMesh:
    parts = [
        _ellipsoid((0.0, 0.65, 0.0), (0.34, 0.55, 0.18), 14, 24),
        _ellipsoid((0.0, 1.32, 0.0), (0.17, 0.20, 0.16), 10, 18),
        _ellipsoid((-0.18, -0.10, 0.0), (0.13, 0.58, 0.12), 12, 16),
        _ellipsoid((0.18, -0.10, 0.0), (0.13, 0.58, 0.12), 12, 16),
        _ellipsoid((-0.48, 0.62, 0.0), (0.10, 0.45, 0.09), 10, 14),
        _ellipsoid((0.48, 0.62, 0.0), (0.10, 0.45, 0.09), 10, 14),
    ]
    vertices, faces, offset = [], [], 0
    for v, f in parts:
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    verts = np.concatenate(vertices, axis=0)
    fs = np.concatenate(faces, axis=0)
    joints = np.asarray([[0.0, 0.9, 0.0], [0.0, 0.35, 0.0], [-0.18, -0.25, 0.0], [0.18, -0.25, 0.0]], np.float32)
    return BodyMesh(verts, fs, compute_vertex_normals(verts, fs), joints, assign_height_based_parts(verts))


def load_smplx_body(mesh_path: str | Path | None = None, part_labels_path: str | Path | None = None) -> BodyMesh:
    if mesh_path is None or not Path(mesh_path).exists():
        return create_dummy_body()
    mesh = load_obj(mesh_path, require_uv=False)
    labels = assign_height_based_parts(mesh.vertices)
    if part_labels_path is not None and Path(part_labels_path).exists():
        import json

        with Path(part_labels_path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        labels = data.get("vertex_labels", data) if isinstance(data, dict) else data
    return BodyMesh(mesh.vertices, mesh.faces, compute_vertex_normals(mesh.vertices, mesh.faces), np.zeros((0, 3), np.float32), labels)
