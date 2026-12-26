"""Input preprocessing for MiDaS depth estimation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def preprocess_depth_image(
    image: np.ndarray,
    transform: Any,
) -> torch.Tensor:
    """Apply the MiDaS preprocessing transform to an RGB image."""
    return transform(image)
