"""Postprocessing utilities for MiDaS depth predictions."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def postprocess_depth(
    prediction: torch.Tensor,
    original_image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate, normalize, and colorize a depth prediction map.

    Args:
        prediction: Raw inverse-depth tensor predicted by MiDaS.
        original_image: Original RGB image with shape (H, W, 3).

    Returns:
        Tuple of:
            - depth_normalized: Float32 depth map in [0, 1] where 0=near and 1=far.
            - depth_colormap: RGB uint8 colormap visualization.
    """
    height, width = original_image.shape[:2]

    depth = F.interpolate(
        input=prediction.unsqueeze(dim=1),
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    )

    depth_np = depth.squeeze().cpu().numpy()

    depth_min = depth_np.min()
    depth_max = depth_np.max()
    depth_normalized = (depth_np - depth_min) / (depth_max - depth_min + 1e-8)
    # Invert MiDaS relative inverse depth so 0 corresponds to near and 1 to far
    depth_normalized = (1.0 - depth_normalized).astype(np.float32)

    depth_uint8 = (depth_normalized * 255).astype(np.uint8)
    depth_colormap = cv2.applyColorMap(
        src=depth_uint8,
        colormap=cv2.COLORMAP_INFERNO,
    )
    depth_colormap = cv2.cvtColor(depth_colormap, cv2.COLOR_BGR2RGB)

    return depth_normalized, depth_colormap
