"""Semantic segmentation inference package."""

from traffic_scene.inference.segmentation.config import (
    CITY_SCAPES_CLASS_NAMES,
    CITYSCAPES_CLASS_NAMES,
    CITYSCAPES_COLORS,
    DEFAULT_MODEL_PATH,
    DEFAULT_ONNX_PATH,
    IMAGE_SIZE_SEGMENTATION,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CITYSCAPES_CLASSES,
)
from traffic_scene.inference.segmentation.loader import (
    SegmentationModelConfig,
    build_segmentation_model,
    extract_state_dict,
    infer_model_config,
    load_segmentation_model,
    strip_state_dict_prefixes,
)
from traffic_scene.inference.segmentation.postprocess import (
    SegmentationResult,
    postprocess_segmentation,
)
from traffic_scene.inference.segmentation.predictor import (
    SegmentationPredictor,
    resolve_segmentation_backend,
    segmentation_inference,
)
from traffic_scene.inference.segmentation.preprocess import (
    preprocess_segmentation_image,
    preprocess_segmentation_numpy,
)

__all__ = [
    "CITYSCAPES_CLASS_NAMES",
    "CITYSCAPES_COLORS",
    "CITY_SCAPES_CLASS_NAMES",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_ONNX_PATH",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "IMAGE_SIZE_SEGMENTATION",
    "NUM_CITYSCAPES_CLASSES",
    "SegmentationModelConfig",
    "SegmentationPredictor",
    "SegmentationResult",
    "build_segmentation_model",
    "extract_state_dict",
    "infer_model_config",
    "load_segmentation_model",
    "postprocess_segmentation",
    "preprocess_segmentation_image",
    "preprocess_segmentation_numpy",
    "resolve_segmentation_backend",
    "segmentation_inference",
    "strip_state_dict_prefixes",
]
