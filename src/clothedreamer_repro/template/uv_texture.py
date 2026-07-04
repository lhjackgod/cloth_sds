from __future__ import annotations

import numpy as np


def gray_texture(resolution: int = 512, value: float = 0.5) -> np.ndarray:
    return np.full((resolution, resolution, 3), value, dtype=np.float32)
