"""Stable Diffusion SDS facade with deterministic fallback loss."""

from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as F


def prompt_color(prompt: str, device: str | torch.device) -> torch.Tensor:
    table = {
        "black": (0.03, 0.03, 0.03),
        "white": (0.86, 0.86, 0.82),
        "silver": (0.70, 0.72, 0.74),
        "red": (0.75, 0.10, 0.08),
        "blue": (0.05, 0.14, 0.45),
        "green": (0.10, 0.45, 0.18),
        "gold": (0.90, 0.68, 0.16),
        "pink": (0.90, 0.34, 0.58),
    }
    text = prompt.lower()
    for name, rgb in table.items():
        if name in text:
            return torch.tensor(rgb, dtype=torch.float32, device=device)
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    vals = torch.tensor([digest[0], digest[7], digest[13]], dtype=torch.float32, device=device) / 255.0
    return vals * 0.5 + 0.25


class StableDiffusionSDS:
    """Callable SDS guidance.

    `mode="dummy"` is intentionally simple: it creates a prompt-colored image
    objective plus alpha coverage pressure. Real SD/IF guidance can be plugged
    in behind the same call signature later.
    """

    def __init__(self, mode: str = "dummy") -> None:
        self.mode = mode

    def __call__(self, rgb: torch.Tensor, prompt: str, pose_condition: torch.Tensor | None = None) -> torch.Tensor:
        target = prompt_color(prompt, rgb.device).view(1, 3, 1, 1)
        return F.mse_loss(rgb, target.expand_as(rgb))
