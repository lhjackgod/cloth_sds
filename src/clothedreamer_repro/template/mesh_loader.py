"""Small OBJ loader shared by Stage 1 body loading and Stage 2 UV textures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class MeshData:
    vertices: np.ndarray
    faces: np.ndarray
    uv_coords: np.ndarray
    face_uv_indices: np.ndarray


def _idx(raw: str, size: int) -> int:
    value = int(raw)
    return value - 1 if value > 0 else size + value


def load_obj(path: str | Path, require_uv: bool = True) -> MeshData:
    vertices: list[list[float]] = []
    uvs: list[list[float]] = []
    faces: list[list[int]] = []
    face_uvs: list[list[int]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[0] == "v":
                vertices.append([float(v) for v in fields[1:4]])
            elif fields[0] == "vt":
                uvs.append([float(v) for v in fields[1:3]])
            elif fields[0] == "f":
                corners = []
                for field in fields[1:]:
                    bits = field.split("/")
                    corners.append((_idx(bits[0], len(vertices)), _idx(bits[1], len(uvs)) if len(bits) > 1 and bits[1] else -1))
                for i in range(1, len(corners) - 1):
                    tri = [corners[0], corners[i], corners[i + 1]]
                    faces.append([v for v, _ in tri])
                    face_uvs.append([t for _, t in tri])
    mesh = MeshData(
        np.asarray(vertices, np.float32),
        np.asarray(faces, np.int32),
        np.asarray(uvs, np.float32),
        np.asarray(face_uvs, np.int32),
    )
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"OBJ has no triangular geometry: {path}")
    if require_uv and (len(mesh.uv_coords) == 0 or np.any(mesh.face_uv_indices < 0)):
        raise ValueError("PBR refinement requires a garment template mesh with UV.")
    return mesh


def save_textured_obj(mesh: MeshData, out_dir: str | Path) -> None:
    out = Path(out_dir)
    with (out / "mesh.obj").open("w", encoding="utf-8") as handle:
        handle.write("mtllib mesh.mtl\nusemtl pbr_texture\n")
        for vertex in mesh.vertices:
            handle.write(f"v {vertex[0]:.8f} {vertex[1]:.8f} {vertex[2]:.8f}\n")
        for uv in mesh.uv_coords:
            handle.write(f"vt {uv[0]:.8f} {1.0 - uv[1]:.8f}\n")
        for face, face_uv in zip(mesh.faces, mesh.face_uv_indices):
            handle.write("f " + " ".join(f"{int(v)+1}/{int(t)+1}" for v, t in zip(face, face_uv)) + "\n")
    with (out / "mesh.mtl").open("w", encoding="utf-8") as handle:
        handle.write("newmtl pbr_texture\nmap_Kd albedo.png\nmap_Pr roughness.png\nmap_Pm metallic.png\n")
