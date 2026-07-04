from __future__ import annotations

import torch


def scale_prior(scale: torch.Tensor, target: float = 0.018) -> torch.Tensor:
    return (torch.nn.functional.softplus(scale) - target).abs().mean()
