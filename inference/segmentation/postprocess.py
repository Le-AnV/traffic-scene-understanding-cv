from dataclasses import dataclass

import cv2
import numpy as np

from inference.segmentation.config import CITYSCAPES_COLORS


@dataclass(slots=True)
class SegmentationResult:
    """Segmentation visualization results."""

    mask: np.ndarray
    color_mask: np.ndarray
    overlay: np.ndarray


def postprocess_segmentation(
    mask: np.ndarray,
    original_image: np.ndarray,
    color_palette: np.ndarray = CITYSCAPES_COLORS,
) -> SegmentationResult:
    """
    Restore the predicted segmentation mask to the original image size and
    generate visualization outputs.

    Args:
        mask: Predicted class map with shape (H_model, W_model).
        original_image: Original RGB image.
        color_palette: Color palette indexed by class ID.

    Returns:
        SegmentationResult containing:
            - mask: Resized segmentation mask.
            - color_mask: Colored segmentation mask.
            - overlay: Blended image of the original image and color mask.
    """
    height, width = original_image.shape[:2]

    resized_mask = cv2.resize(
        src=mask.astype(np.uint8),
        dsize=(width, height),
        interpolation=cv2.INTER_NEAREST,
    )

    color_mask = color_palette[resized_mask]  # type: ignore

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
