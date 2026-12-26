"""Constants for Cityscapes segmentation dataset preprocessing."""

import numpy as np

IMAGE_SIZE: tuple[int, int] = (512, 1024)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
