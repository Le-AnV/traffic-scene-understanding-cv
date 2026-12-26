"""Image and mask preprocessing functions for segmentation model training."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from traffic_scene.models.segmentation.config import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def preprocess_image(
    image: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> torch.Tensor:
    """Resize and ImageNet-normalize an RGB image into a CHW float32 tensor."""
    resized_image = cv2.resize(
        image,
        (image_size[1], image_size[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    normalized_image = resized_image.astype(np.float32) / 255.0
    normalized_image = (normalized_image - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(normalized_image).permute(2, 0, 1).contiguous()


def preprocess_mask(
    mask: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> torch.Tensor:
    """Resize a segmentation train-ID mask with nearest-neighbor interpolation."""
    resized_mask = cv2.resize(
        mask,
        (image_size[1], image_size[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    return torch.from_numpy(resized_mask.astype(np.int64))
