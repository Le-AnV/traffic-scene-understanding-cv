"""Semantic segmentation inference package."""

from traffic_scene.inference.segmentation.config import (
    CITY_SCAPES_CLASS_NAMES,
    CITYSCAPES_CLASS_NAMES,
    CITYSCAPES_COLORS,
    DEFAULT_MODEL_PATH,
    IMAGE_SIZE_SEGMENTATION,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from traffic_scene.inference.segmentation.loader import load_segmentation_model
from traffic_scene.inference.segmentation.postprocess import (
    SegmentationResult,
    postprocess_segmentation,
)
from traffic_scene.inference.segmentation.predictor import segmentation_inference
from traffic_scene.inference.segmentation.preprocess import (
    preprocess_segmentation_image,
)

__all__ = [
    "CITYSCAPES_CLASS_NAMES",
    "CITYSCAPES_COLORS",
    "CITY_SCAPES_CLASS_NAMES",
    "DEFAULT_MODEL_PATH",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "IMAGE_SIZE_SEGMENTATION",
    "SegmentationResult",
    "load_segmentation_model",
    "postprocess_segmentation",
    "preprocess_segmentation_image",
    "segmentation_inference",
]
