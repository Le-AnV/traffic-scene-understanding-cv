"""Postprocessing utilities for semantic segmentation outputs."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from traffic_scene.inference.segmentation.config import CITYSCAPES_COLORS


@dataclass(slots=True)
class SegmentationResult:
    """Container for postprocessed segmentation outputs."""

    mask: np.ndarray
    color_mask: np.ndarray
    overlay: np.ndarray


def postprocess_segmentation(
    mask: np.ndarray,
    original_image: np.ndarray,
    color_palette: np.ndarray = CITYSCAPES_COLORS,
) -> SegmentationResult:
    """Resize the predicted class mask to original resolution and build visualizations.

    Args:
        mask: Predicted class map with shape (H_model, W_model).
        original_image: Original RGB image with shape (H, W, 3).
        color_palette: RGB color palette indexed by class ID.

    Returns:
        SegmentationResult containing resized class mask, RGB color mask, and overlay.
    """
    height, width = original_image.shape[:2]

    resized_mask = cv2.resize(
        src=mask.astype(np.uint8),
        dsize=(width, height),
        interpolation=cv2.INTER_NEAREST,
    )

    color_mask = color_palette[resized_mask]

    overlay = cv2.addWeighted(
        src1=original_image,
        alpha=0.6,
        src2=color_mask,
        beta=0.4,
        gamma=0.0,
    )

    return SegmentationResult(
        mask=resized_mask,
        color_mask=color_mask,
        overlay=overlay,
    )
