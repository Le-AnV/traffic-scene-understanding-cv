import numpy as np
import torch
import cv2

from modeling.segmentation.config import IMAGE_SIZE


def preprocess_mask(
    mask: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> torch.Tensor:
    resized_mask = cv2.resize(
        mask,
        (image_size[1], image_size[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    return torch.from_numpy(resized_mask.astype(np.int64))
