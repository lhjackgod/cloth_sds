from __future__ import annotations

import torch


def total_variation(x: torch.Tensor) -> torch.Tensor:
    return (x[..., 1:, :, :] - x[..., :-1, :, :]).abs().mean() if x.ndim == 4 else (x[1:] - x[:-1]).abs().mean() + (x[:, 1:] - x[:, :-1]).abs().mean()
