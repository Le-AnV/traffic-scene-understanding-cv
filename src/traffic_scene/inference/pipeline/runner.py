"""High-level entry point for running the scene understanding pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from traffic_scene.core.runtime import resolve_device
from traffic_scene.inference.pipeline.config import (
    DEPTH_MODEL_PATH,
    SEGMENTATION_MODEL_PATH,
)
from traffic_scene.inference.pipeline.media_processor import (
    MediaProcessor,
    get_file_type,
)

logger = logging.getLogger(__name__)


def run_scene_understanding_pipeline(
    input_path: str,
    output_dir: str = "outputs",
    device: torch.device | None = None,
    segmentation_model_path: str = SEGMENTATION_MODEL_PATH,
    depth_model_path: str = DEPTH_MODEL_PATH,
) -> None:
    """Detect input media type (image or video) and run the full pipeline.

    Args:
        input_path: Path to an input image or video file.
        output_dir: Directory where output artifacts will be written.
        device: Optional PyTorch device override.
        segmentation_model_path: Path to the segmentation model checkpoint.
        depth_model_path: Path to the depth estimation model checkpoint.
    """
    resolved_device = resolve_device(device)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    processor = MediaProcessor(
        segmentation_model_path=segmentation_model_path,
        depth_model_path=depth_model_path,
        device=resolved_device,
    )

    file_type = get_file_type(input_path)
    if file_type == "video":
        processor.process_video(input_path, output_dir)
    elif file_type == "image":
        processor.process_image(input_path, output_dir)
    else:
        logger.error("Unsupported input file format: %s", Path(input_path).suffix)


__all__ = ["run_scene_understanding_pipeline"]
