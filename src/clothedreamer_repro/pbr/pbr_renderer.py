from __future__ import annotations

import torch
import torch.nn.functional as F

from ..gaussian_renderer import OrbitCamera


class PBRRenderer:
    """Simplified differentiable PBR renderer.

    Uses nvdiffrast when available. The BRDF is intentionally minimal:
    Lambert diffuse plus roughness/metallic-controlled Blinn-Phong specular.
    """

    def __init__(self, mesh, resolution: int = 256, device: str = "cuda:0") -> None:
        if not str(device).startswith("cuda"):
            raise ValueError("PBRRenderer requires CUDA/nvdiffrast for the current implementation.")
        try:
            import nvdiffrast.torch as dr
        except Exception as exc:
            raise RuntimeError("nvdiffrast is required for Stage 2 PBR rendering.") from exc
        self.dr = dr
        self.glctx = dr.RasterizeCudaContext(device=device)
        self.faces = torch.as_tensor(mesh.faces, dtype=torch.int32, device=device)
        self.uv_coords = torch.as_tensor(mesh.uv_coords, dtype=torch.float32, device=device)
        self.face_uv_indices = torch.as_tensor(mesh.face_uv_indices, dtype=torch.int32, device=device)
        self.resolution = resolution
        self.device = device

    def _rotate(self, points: torch.Tensor, camera: OrbitCamera) -> torch.Tensor:
        ca, sa = torch.cos(camera.azimuth), torch.sin(camera.azimuth)
        ce, se = torch.cos(camera.elevation), torch.sin(camera.elevation)
        row0 = torch.stack([ca, torch.zeros_like(ca), sa], dim=-1)
        row1 = torch.stack([sa * se, ce, -ca * se], dim=-1)
        row2 = torch.stack([-sa * ce, se, ca * ce], dim=-1)
        return torch.einsum("bij,nj->bni", torch.stack([row0, row1, row2], dim=-2), points)

    def _clip(self, vertices: torch.Tensor, camera: OrbitCamera) -> tuple[torch.Tensor, torch.Tensor]:
        center = (vertices.max(dim=0).values + vertices.min(dim=0).values) * 0.5
        centered = vertices - center
        extent = centered.abs().amax().clamp_min(1e-6)
        view = self._rotate(centered / (extent * 1.25), camera)
        z = view[..., 2:3]
        zn = (z - z.amin(dim=1, keepdim=True)) / (z.amax(dim=1, keepdim=True) - z.amin(dim=1, keepdim=True)).clamp_min(1e-6)
        ones = torch.ones((*view.shape[:2], 1), device=self.device, dtype=view.dtype)
        return torch.cat([view[..., :2], zn * 2 - 1, ones], dim=-1).contiguous(), zn

    def render(self, vertices: torch.Tensor, pbr_maps, camera: OrbitCamera, light_dir: tuple[float, float, float] = (0.25, 0.35, 1.0)) -> dict[str, torch.Tensor]:
        vertices = vertices.to(self.device)
        clip, view_depth = self._clip(vertices, camera)
        rast, rast_db = self.dr.rasterize(self.glctx, clip, self.faces, (camera.resolution, camera.resolution))
        mask = torch.clamp(rast[..., 3:4], 0.0, 1.0)
        texc, texd = self.dr.interpolate(self.uv_coords, rast, self.face_uv_indices, rast_db=rast_db, diff_attrs="all")
        albedo = self.dr.texture(pbr_maps.albedo_map[None].contiguous(), texc, texd, filter_mode="linear")
        rough = self.dr.texture(pbr_maps.roughness_map[None].contiguous(), texc, texd, filter_mode="linear")
        metal = self.dr.texture(pbr_maps.metallic_map[None].contiguous(), texc, texd, filter_mode="linear")
        tri = vertices[self.faces.long()]
        face_n = F.normalize(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1)
        vn = torch.zeros_like(vertices)
        for c in range(3):
            vn.index_add_(0, self.faces[:, c].long(), face_n)
        vn = F.normalize(vn, dim=-1)
        n_view = self._rotate(vn, camera)
        normal, _ = self.dr.interpolate(n_view.contiguous(), rast, self.faces)
        normal = F.normalize(normal, dim=-1)
        light = F.normalize(torch.tensor(light_dir, device=self.device, dtype=torch.float32), dim=0)
        ndotl = (normal * light.view(1, 1, 1, 3)).sum(dim=-1, keepdim=True).clamp(0, 1)
        diffuse = albedo * ndotl * (1.0 - metal)
        view = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        halfv = F.normalize(light + view, dim=0)
        spec_power = (1.0 / rough.clamp_min(0.05)).clamp(1, 64)
        spec = ((normal * halfv.view(1, 1, 1, 3)).sum(dim=-1, keepdim=True).clamp(0, 1) ** spec_power) * (0.04 + 0.7 * metal)
        rgb = (0.18 * albedo + 0.82 * diffuse + spec).clamp(0, 1)
        bg = torch.ones_like(rgb) * 0.92
        rgb = torch.where(mask > 0, rgb, bg)
        depth, _ = self.dr.interpolate(view_depth.contiguous(), rast, self.faces)
        return {
            "rgb": rgb.permute(0, 3, 1, 2).contiguous(),
            "normal": (normal * 0.5 + 0.5).permute(0, 3, 1, 2).contiguous(),
            "mask": mask.permute(0, 3, 1, 2).contiguous(),
            "depth": depth.permute(0, 3, 1, 2).contiguous(),
            "albedo_render": albedo.permute(0, 3, 1, 2).contiguous(),
            "roughness_render": rough.permute(0, 3, 1, 2).contiguous(),
            "metallic_render": metal.permute(0, 3, 1, 2).contiguous(),
        }
