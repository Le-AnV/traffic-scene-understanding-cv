"""Metric depth alignment, normalization, and heatmap visualization utilities."""

from __future__ import annotations

import numpy as np
import torch

from traffic_scene.inference.depth.config import DEPTH_MAX_METERS
from traffic_scene.inference.depth.postprocess import (
    align_metric_depth,
    build_depth_colormap,
    normalize_depth_for_visualization,
)


def align_depth_to_image(
    prediction: torch.Tensor | np.ndarray,
    original_image: np.ndarray,
    max_depth_meters: float | None = DEPTH_MAX_METERS,
) -> np.ndarray:
    """Resize a raw metric depth prediction to match the original image dimensions in meters."""
    return align_metric_depth(
        prediction=prediction,
        original_image=original_image,
        max_depth_meters=max_depth_meters,
    )


def build_depth_heatmap(
    depth_meters: np.ndarray,
    max_depth_meters: float | None = DEPTH_MAX_METERS,
) -> np.ndarray:
    """Build an RGB INFERNO heatmap from metric depth in meters (near=bright, far=dark)."""
    return build_depth_colormap(
        depth_meters=depth_meters,
        max_depth_meters=max_depth_meters,
    )


__all__ = [
    "align_depth_to_image",
    "build_depth_heatmap",
    "normalize_depth_for_visualization",
]
