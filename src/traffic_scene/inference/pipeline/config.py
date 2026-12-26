"""Default model configuration for the scene understanding pipeline."""

from traffic_scene.core.config import settings

SEGMENTATION_MODEL_PATH: str = str(settings.resolved_seg_model_path)
SEGMENTATION_ONNX_PATH: str = str(settings.resolved_seg_onnx_path)
DEPTH_MODEL_ID: str = settings.depth_model_id
DEPTH_ONNX_PATH: str = str(settings.resolved_depth_onnx_path)
