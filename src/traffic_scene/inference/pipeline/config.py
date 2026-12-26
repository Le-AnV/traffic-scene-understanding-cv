"""Default model path configuration for the scene understanding pipeline."""

from traffic_scene.core.config import settings

DEPTH_MODEL_PATH = str(settings.resolved_depth_model_path)
SEGMENTATION_MODEL_PATH = str(settings.resolved_seg_model_path)
