"""Visualization utilities for rendering fused segmentation and depth overlays."""

from __future__ import annotations

import cv2
import numpy as np

from traffic_scene.inference.pipeline.schemas import SceneObjectDistance


def build_fusion_overlay(
    original_image: np.ndarray,
    segmentation_mask: np.ndarray,
    object_distances: list[SceneObjectDistance],
    alpha: float = 0.5,
) -> np.ndarray:
    """Create a fused visualization with segmentation overlay and object distance tags.

    Args:
        original_image: Original RGB image.
        segmentation_mask: Color segmentation mask or blended overlay image.
        object_distances: List of objects with centroid coordinates and labels.
        alpha: Blend weight for the segmentation image in [0, 1].

    Returns:
        Annotated RGB image.
    """
    overlay = cv2.addWeighted(
        src1=original_image,
        alpha=1.0 - alpha,
        src2=segmentation_mask,
        beta=alpha,
        gamma=0.0,
    )

    annotated = overlay.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    padding = 4

    img_h, img_w = annotated.shape[:2]
    for item in object_distances:
        text = item.display_label
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )

        cx = int(round(item.centroid_x))
        cy = int(round(item.centroid_y))

        if not (0 <= cx < img_w and 0 <= cy < img_h):
            continue

        text_x = max(0, min(cx - text_width // 2, img_w - text_width))
        text_y = max(text_height, min(cy + text_height // 2, img_h - baseline - padding - 5))

        cv2.rectangle(
            annotated,
            (text_x - padding, text_y - text_height - padding),
            (text_x + text_width + padding, text_y + baseline + padding),
            (0, 0, 0),
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            text,
            (text_x, text_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return annotated
