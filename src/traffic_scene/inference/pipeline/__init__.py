"""Traffic scene understanding end-to-end inference pipeline."""

from traffic_scene.inference.pipeline.frame_processor import (
    clean_segmentation_mask,
    process_single_frame,
)
from traffic_scene.inference.pipeline.media_processor import MediaProcessor, get_file_type
from traffic_scene.inference.pipeline.object_analysis import (
    analyze_class_depth_statistics,
    classify_metric_distance,
)
from traffic_scene.inference.pipeline.runner import (
    clear_processor_cache,
    get_cached_media_processor,
    run_scene_understanding_pipeline,
)
from traffic_scene.inference.pipeline.schemas import (
    IMPORTANT_CLASSES,
    MIN_COMPONENT_AREA,
    FramePipelineResult,
    MediaPipelineResult,
    SceneObjectDistance,
)

__all__ = [
    "IMPORTANT_CLASSES",
    "MIN_COMPONENT_AREA",
    "FramePipelineResult",
    "MediaPipelineResult",
    "MediaProcessor",
    "SceneObjectDistance",
    "analyze_class_depth_statistics",
    "classify_metric_distance",
    "clean_segmentation_mask",
    "clear_processor_cache",
    "get_cached_media_processor",
    "get_file_type",
    "process_single_frame",
    "run_scene_understanding_pipeline",
]
