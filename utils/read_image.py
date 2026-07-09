import cv2
import numpy as np


def load_rgb_image(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
