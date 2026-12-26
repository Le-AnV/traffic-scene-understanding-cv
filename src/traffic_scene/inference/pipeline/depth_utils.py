"""Depth alignment, normalization, and heatmap visualization utilities."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def align_depth_to_image(
    prediction: torch.Tensor,
    original_image: np.ndarray,
) -> np.ndarray:
    """Resize a depth prediction tensor to match the original image dimensions."""
    height, width = original_image.shape[:2]
    aligned_depth = F.interpolate(
        prediction.unsqueeze(1),
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    ).squeeze()
    return aligned_depth.detach().cpu().numpy()


def normalize_depth(raw_depth: np.ndarray) -> np.ndarray:
    """Normalize inverse-depth values into [0, 1] where 0 is near and 1 is far."""
    depth_min = raw_depth.min()
    depth_max = raw_depth.max()
    depth_normalized = (raw_depth - depth_min) / (depth_max - depth_min + 1e-8)
    return (1.0 - depth_normalized).astype(np.float32)


def build_depth_heatmap(depth_normalized: np.ndarray) -> np.ndarray:
    """Build an RGB INFERNO heatmap from a normalized depth map."""
    depth_uint8 = (depth_normalized * 255).astype(np.uint8)
    depth_colormap = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(depth_colormap, cv2.COLOR_BGR2RGB)
