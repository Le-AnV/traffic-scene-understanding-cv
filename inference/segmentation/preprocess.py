import numpy as np
import cv2

import torch

from inference.segmentation.config import IMAGE_SIZE_SEGMENTATION as IMAGE_SIZE
from inference.segmentation.config import IMAGENET_MEAN, IMAGENET_STD


def preprocess_segmentation_image(
    image: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> torch.Tensor:
    resized_image = cv2.resize(
        image,
        (image_size[1], image_size[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    normalized_image = resized_image.astype(np.float32) / 255.0
    normalized_image = (normalized_image - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(normalized_image).permute(2, 0, 1).contiguous()
