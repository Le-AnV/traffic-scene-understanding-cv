"""Input preprocessing for semantic segmentation inference."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from traffic_scene.inference.segmentation.config import (
    IMAGE_SIZE_SEGMENTATION,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def preprocess_segmentation_numpy(
    image: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE_SEGMENTATION,
) -> np.ndarray:
    """Resize and ImageNet-normalize an RGB uint8 image into an NCHW float32 array.

    Args:
        image: RGB image array with shape (H, W, 3).
        image_size: Target model input resolution as ``(height, width)``.

    Returns:
        Contiguous float32 array with shape ``(1, 3, height, width)``.
    """
    resized_image = cv2.resize(
        image,
        (image_size[1], image_size[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    normalized_image = resized_image.astype(np.float32) / 255.0
    normalized_image = (normalized_image - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized_image, (2, 0, 1))
    return np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)


def preprocess_segmentation_image(
    image: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE_SEGMENTATION,
) -> torch.Tensor:
    """Resize and ImageNet-normalize an RGB image into a CHW float32 PyTorch tensor."""
    nchw = preprocess_segmentation_numpy(image, image_size=image_size)
    return torch.from_numpy(nchw[0]).contiguous()
