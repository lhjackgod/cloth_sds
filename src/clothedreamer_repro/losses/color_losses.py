from __future__ import annotations

import torch


def color_smoothness(color: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(color).var(dim=0).mean()
