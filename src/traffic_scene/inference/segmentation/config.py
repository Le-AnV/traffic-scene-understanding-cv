"""Configuration constants for Cityscapes semantic segmentation inference."""

import numpy as np

from traffic_scene.core.config import settings

# Default model paths (configurable via environment / traffic_scene.core.config.Settings)
DEFAULT_MODEL_PATH: str = settings.seg_model_path
DEFAULT_ONNX_PATH: str = settings.seg_onnx_path

# Default preprocessing image size (height, width) for segmentation
IMAGE_SIZE_SEGMENTATION: tuple[int, int] = settings.seg_input_size

NUM_CITYSCAPES_CLASSES = 19

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CITYSCAPES_COLORS = np.array(
    [
        [128, 64, 128],  # 0: road
        [244, 35, 232],  # 1: sidewalk
        [70, 70, 70],  # 2: building
        [102, 102, 156],  # 3: wall
        [190, 153, 153],  # 4: fence
        [153, 153, 153],  # 5: pole
        [250, 170, 30],  # 6: traffic light
        [220, 220, 0],  # 7: traffic sign
        [107, 142, 35],  # 8: vegetation
        [152, 251, 152],  # 9: terrain
        [70, 130, 180],  # 10: sky
        [220, 20, 60],  # 11: person
        [255, 0, 0],  # 12: rider
        [0, 0, 142],  # 13: car
        [0, 0, 70],  # 14: truck
        [0, 60, 100],  # 15: bus
        [0, 80, 100],  # 16: train
        [0, 0, 230],  # 17: motorcycle
        [119, 11, 32],  # 18: bicycle
    ],
    dtype=np.uint8,
)

CITYSCAPES_CLASS_NAMES: list[str] = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
]

# Backward-compatible alias
CITY_SCAPES_CLASS_NAMES = CITYSCAPES_CLASS_NAMES
