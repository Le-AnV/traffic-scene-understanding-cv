"""Configuration constants for Depth Anything V2 Metric Outdoor Small inference."""

import numpy as np

from traffic_scene.core.config import settings

DEFAULT_DEPTH_MODEL_ID: str = settings.depth_model_id
DEFAULT_DEPTH_ONNX_PATH: str = settings.depth_onnx_path
DEFAULT_DEPTH_INPUT_SIZE: int = settings.depth_input_size

# DINOv2 ViT-S/14 patch size requires input dimensions divisible by 14
DEPTH_PATCH_MULTIPLE = 14

# Physical distance thresholds in meters for outdoor traffic scenes
DEPTH_NEAR_MAX_METERS: float = settings.depth_near_max_meters
DEPTH_MEDIUM_MAX_METERS: float = settings.depth_medium_max_meters
DEPTH_MAX_METERS: float = settings.depth_max_meters

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
