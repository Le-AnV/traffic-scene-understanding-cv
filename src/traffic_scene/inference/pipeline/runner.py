"""High-level entry point for running the scene understanding pipeline."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import torch

from traffic_scene.core.runtime import resolve_device
from traffic_scene.inference.pipeline.config import (
    DEPTH_MODEL_ID,
    SEGMENTATION_MODEL_PATH,
)
from traffic_scene.inference.pipeline.media_processor import (
    MediaProcessor,
    get_file_type,
)
from traffic_scene.inference.pipeline.schemas import MediaPipelineResult

logger = logging.getLogger(__name__)

_PROCESSOR_CACHE: dict[tuple[str, str, str], MediaProcessor] = {}
_CACHE_LOCK = threading.Lock()


def get_cached_media_processor(
    segmentation_model_path: str = SEGMENTATION_MODEL_PATH,
    depth_model_id: str = DEPTH_MODEL_ID,
    device: torch.device | None = None,
) -> MediaProcessor:
    """Return a cached ``MediaProcessor`` keyed by model identifiers and compute device."""
    resolved_device = resolve_device(device)
    cache_key = (segmentation_model_path, depth_model_id, str(resolved_device))
    with _CACHE_LOCK:
        processor = _PROCESSOR_CACHE.get(cache_key)
        if processor is None:
            processor = MediaProcessor(
                segmentation_model_path=segmentation_model_path,
                depth_model_id=depth_model_id,
                device=resolved_device,
            )
            _PROCESSOR_CACHE[cache_key] = processor
        return processor


def clear_processor_cache() -> None:
    """Clear the cached ``MediaProcessor`` instances (primarily for testing)."""
    with _CACHE_LOCK:
        _PROCESSOR_CACHE.clear()


def run_scene_understanding_pipeline(
    input_path: str,
    output_dir: str = "outputs",
    device: torch.device | None = None,
    segmentation_model_path: str = SEGMENTATION_MODEL_PATH,
    depth_model_id: str = DEPTH_MODEL_ID,
    processor: MediaProcessor | None = None,
) -> MediaPipelineResult:
    """Detect input media type (image or video) and run the full pipeline.

    Reuses a cached ``MediaProcessor`` across repeated invocations unless an
    explicit ``processor`` instance is injected.

    Args:
        input_path: Path to an input image or video file.
        output_dir: Directory where output artifacts will be written.
        device: Optional PyTorch device override.
        segmentation_model_path: Path to the segmentation model checkpoint.
        depth_model_id: Hugging Face model ID for Depth Anything V2 Metric Outdoor Small.
        processor: Optional pre-configured ``MediaProcessor`` to reuse.

    Returns:
        Structured ``MediaPipelineResult`` containing output paths, detected object
        distances in meters, and inference latency.
    """
    file_type = get_file_type(input_path)
    if file_type == "unsupported":
        raise ValueError(f"Unsupported input file format: {Path(input_path).suffix}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    active_processor = processor or get_cached_media_processor(
        segmentation_model_path=segmentation_model_path,
        depth_model_id=depth_model_id,
        device=device,
    )

    if file_type == "video":
        return active_processor.process_video(input_path, output_dir)
    return active_processor.process_image(input_path, output_dir)


__all__ = [
    "clear_processor_cache",
    "get_cached_media_processor",
    "run_scene_understanding_pipeline",
]
