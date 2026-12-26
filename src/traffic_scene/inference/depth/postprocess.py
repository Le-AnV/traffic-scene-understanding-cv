"""Postprocessing and visualization utilities for metric depth maps in meters."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from traffic_scene.inference.depth.config import DEPTH_MAX_METERS


def align_metric_depth(
    prediction: torch.Tensor | np.ndarray,
    original_image: np.ndarray,
    max_depth_meters: float | None = DEPTH_MAX_METERS,
) -> np.ndarray:
    """Interpolate a raw metric depth prediction to match the original image dimensions.

    Depth Anything V2 Metric Outdoor predicts direct physical distance in meters
    (smaller values are closer; larger values are farther).

    Args:
        prediction: Predicted metric depth tensor or array with shape ``(1, H_m, W_m)``
            or ``(H_m, W_m)``.
        original_image: Original RGB image with shape ``(H, W, 3)``.
        max_depth_meters: Optional upper bound for clamping bicubic overshoot.

    Returns:
        Aligned float32 depth map in meters with shape ``(H, W)``, clamped to ``>= 0``.
    """
    height, width = original_image.shape[:2]

    if isinstance(prediction, torch.Tensor):
        tensor = prediction.detach().float()
    else:
        tensor = torch.from_numpy(np.asarray(prediction, dtype=np.float32))

    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.ndim == 3:
        tensor = tensor.unsqueeze(1)

    aligned = F.interpolate(
        input=tensor,
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    )
    depth_meters = aligned.squeeze().cpu().numpy().astype(np.float32)

    if max_depth_meters is not None:
        return np.clip(depth_meters, 0.0, float(max_depth_meters)).astype(np.float32)
    return np.maximum(depth_meters, 0.0).astype(np.float32)


def normalize_depth_for_visualization(
    depth_meters: np.ndarray,
    max_depth_meters: float | None = DEPTH_MAX_METERS,
) -> np.ndarray:
    """Normalize a metric depth map (meters) into ``[0, 1]`` where closer is brighter.

    Uses robust 2nd-98th percentile range scaling (falling back to ``[0, max_depth_meters]``
    for uniform scenes) and inverts the range so smaller distances in meters map closer
    to ``1.0`` (bright yellow/orange under INFERNO) and farther distances map closer
    to ``0.0`` (dark purple/black).

    Args:
        depth_meters: Metric depth array in meters with shape ``(H, W)``.
        max_depth_meters: Fallback maximum distance in meters for flat scenes.

    Returns:
        Float32 array in ``[0, 1]`` where ``1.0`` represents closest and ``0.0`` farthest.
    """
    depth = np.asarray(depth_meters, dtype=np.float32)
    if depth.size == 0:
        return np.zeros_like(depth, dtype=np.float32)

    low = float(np.percentile(depth, 2))
    high = float(np.percentile(depth, 98))

    if high - low < 1e-6:
        low = float(depth.min())
        high = float(depth.max())

    if high - low < 1e-6:
        scale_max = float(max_depth_meters or DEPTH_MAX_METERS)
        norm = np.clip(depth / max(scale_max, 1e-6), 0.0, 1.0)
    else:
        norm = np.clip((depth - low) / (high - low), 0.0, 1.0)

    return (1.0 - norm).astype(np.float32)


def build_depth_colormap(
    depth_meters: np.ndarray,
    max_depth_meters: float | None = DEPTH_MAX_METERS,
) -> np.ndarray:
    """Build an RGB INFERNO colormap from a metric depth map (near=bright, far=dark)."""
    near_bright = normalize_depth_for_visualization(
        depth_meters=depth_meters,
        max_depth_meters=max_depth_meters,
    )
    depth_uint8 = np.clip(np.round(near_bright * 255.0), 0, 255).astype(np.uint8)
    depth_bgr = cv2.applyColorMap(src=depth_uint8, colormap=cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)


def postprocess_depth(
    prediction: torch.Tensor | np.ndarray,
    original_image: np.ndarray,
    max_depth_meters: float = DEPTH_MAX_METERS,
) -> tuple[np.ndarray, np.ndarray]:
    """Align a metric depth prediction to the original image and build its colormap.

    Args:
        prediction: Raw metric depth output from Depth Anything V2.
        original_image: Original RGB image with shape ``(H, W, 3)``.
        max_depth_meters: Upper bound in meters for clamping.

    Returns:
        Tuple of:
            - ``depth_meters``: Float32 metric depth map in meters ``(H, W)``.
            - ``depth_colormap``: RGB uint8 INFERNO colormap ``(H, W, 3)``.
    """
    depth_meters = align_metric_depth(
        prediction=prediction,
        original_image=original_image,
        max_depth_meters=max_depth_meters,
    )
    depth_colormap = build_depth_colormap(
        depth_meters=depth_meters,
        max_depth_meters=max_depth_meters,
    )
    return depth_meters, depth_colormap
