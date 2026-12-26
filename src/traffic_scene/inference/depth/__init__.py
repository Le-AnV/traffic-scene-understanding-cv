"""Monocular metric depth estimation package (Depth Anything V2 Metric Outdoor Small)."""

from traffic_scene.inference.depth.config import (
    DEFAULT_DEPTH_INPUT_SIZE,
    DEFAULT_DEPTH_MODEL_ID,
    DEFAULT_DEPTH_ONNX_PATH,
    DEPTH_MAX_METERS,
    DEPTH_MEDIUM_MAX_METERS,
    DEPTH_NEAR_MAX_METERS,
    DEPTH_PATCH_MULTIPLE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from traffic_scene.inference.depth.loader import load_depth_model
from traffic_scene.inference.depth.postprocess import (
    align_metric_depth,
    build_depth_colormap,
    normalize_depth_for_visualization,
    postprocess_depth,
)
from traffic_scene.inference.depth.predictor import (
    DepthPredictor,
    depth_inference,
    resolve_depth_backend,
)
from traffic_scene.inference.depth.preprocess import (
    compute_depth_resize_hw,
    preprocess_depth_image,
    preprocess_depth_numpy,
)

__all__ = [
    "DEFAULT_DEPTH_INPUT_SIZE",
    "DEFAULT_DEPTH_MODEL_ID",
    "DEFAULT_DEPTH_ONNX_PATH",
    "DEPTH_MAX_METERS",
    "DEPTH_MEDIUM_MAX_METERS",
    "DEPTH_NEAR_MAX_METERS",
    "DEPTH_PATCH_MULTIPLE",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "DepthPredictor",
    "align_metric_depth",
    "build_depth_colormap",
    "compute_depth_resize_hw",
    "depth_inference",
    "load_depth_model",
    "normalize_depth_for_visualization",
    "postprocess_depth",
    "preprocess_depth_image",
    "preprocess_depth_numpy",
    "resolve_depth_backend",
]
