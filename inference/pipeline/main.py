"""Main pipeline interface for traffic scene understanding."""

from pathlib import Path
from typing import Optional

import torch

from .media_processor import MediaProcessor, get_file_type

from inference.pipeline.config import DEPTH_MODEL_PATH, SEGMENTATION_MODEL_PATH


def run_scene_understanding_pipeline(
    input_path: str,
    output_dir: str = "outputs",
    device: Optional[torch.device] = None,
    segmentation_model_path: str = SEGMENTATION_MODEL_PATH,
    depth_model_path: str = DEPTH_MODEL_PATH,
) -> None:
    """
    Main wrapper function that automatically detects input file type (Image or Video)
    and dispatches to appropriate processing pipeline.

    Args:
        input_path: Path to input file (.png, .jpg for images; .mp4, .avi for videos)
        output_dir: Directory to save results
        device: PyTorch device for inference
        segmentation_model_path: Path to segmentation model
        depth_model_path: Path to depth estimation model
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create output directory if it doesn't exist
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # Initialize media processor
    processor = MediaProcessor(
        segmentation_model_path=segmentation_model_path,
        depth_model_path=depth_model_path,
        device=device,
    )

    # Determine file type and process accordingly
    file_type = get_file_type(input_path)

    if file_type == "video":
        processor.process_video(input_path, output_dir)
    elif file_type == "image":
        processor.process_image(input_path, output_dir)
    else:
        input_path_obj = Path(input_path)
        print(f"❌ Định dạng file không được hỗ trợ: {input_path_obj.suffix}")


# For backward compatibility - export the original function name
__all__ = ["run_scene_understanding_pipeline"]
