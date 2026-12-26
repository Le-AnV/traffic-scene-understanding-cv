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


def preprocess_segmentation_image(
    image: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE_SEGMENTATION,
) -> torch.Tensor:
    """Resize and ImageNet-normalize an RGB image for segmentation inference."""
    resized_image = cv2.resize(
        image,
        (image_size[1], image_size[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    normalized_image = resized_image.astype(np.float32) / 255.0
    normalized_image = (normalized_image - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(normalized_image).permute(2, 0, 1).contiguous()
