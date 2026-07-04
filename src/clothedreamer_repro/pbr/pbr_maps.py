from __future__ import annotations

import torch
from torch import nn


class PBRMaps(nn.Module):
    def __init__(self, resolution: int = 512, init_albedo: float = 0.5, device: str = "cpu") -> None:
        super().__init__()
        albedo = torch.full((resolution, resolution, 3), init_albedo, dtype=torch.float32, device=device).clamp(1e-4, 1 - 1e-4)
        rough = torch.full((resolution, resolution, 1), 0.6, dtype=torch.float32, device=device)
        metal = torch.full((resolution, resolution, 1), 0.02, dtype=torch.float32, device=device)
        self.albedo_logits = nn.Parameter(torch.logit(albedo))
        self.roughness_logits = nn.Parameter(torch.logit(((rough - 0.05) / 0.95).clamp(1e-4, 1 - 1e-4)))
        self.metallic_logits = nn.Parameter(torch.logit(metal.clamp(1e-4, 1 - 1e-4)))

    @property
    def albedo_map(self) -> torch.Tensor:
        return torch.sigmoid(self.albedo_logits)

    @property
    def roughness_map(self) -> torch.Tensor:
        return 0.05 + 0.95 * torch.sigmoid(self.roughness_logits)

    @property
    def metallic_map(self) -> torch.Tensor:
        return torch.sigmoid(self.metallic_logits)

    def clamp_(self) -> None:
        with torch.no_grad():
            for p in self.parameters():
                p.clamp_(-8.0, 8.0)
