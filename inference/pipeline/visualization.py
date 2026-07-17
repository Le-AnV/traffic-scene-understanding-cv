"""Visualization utilities for the pipeline results."""

import cv2
import numpy as np

from .data_structures import SceneObjectDistance


def build_fusion_overlay(
    original_image: np.ndarray,
    segmentation_mask: np.ndarray,
    object_distances: list[SceneObjectDistance],
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Create overlay from original image and segmentation mask with object labels.

    Args:
        original_image: Original image (BGR)
        segmentation_mask: Segmentation mask (can be color or binary)
        object_distances: List of objects with position and label information
        alpha: Mask transparency (0-1)

    Returns:
        Image overlayed with mask and labels
    """
    # Overlay mask on original image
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

    for item in object_distances:
        text = item.display_label
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )

        cx, cy = int(round(item.centroid_x)), int(round(item.centroid_y))
        img_h, img_w = annotated.shape[:2]

        # Check if centroid is within image bounds
        if not (0 <= cx < img_w and 0 <= cy < img_h):
            continue

        # Calculate text position
        text_x = cx - text_width // 2
        text_y = cy + text_height // 2

        # Keep text within image bounds
        text_x = max(0, min(text_x, img_w - text_width))
        text_y = max(text_height, min(text_y, img_h - baseline - padding - 5))

        # Draw background for text
        cv2.rectangle(
            annotated,
            (text_x - padding, text_y - text_height - padding),
            (text_x + text_width + padding, text_y + baseline + padding),
            (0, 0, 0),
            cv2.FILLED,
        )

        # Draw text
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