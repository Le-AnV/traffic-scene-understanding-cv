"""CLI script to run the traffic scene understanding pipeline on an image or video."""

from __future__ import annotations

import argparse

from traffic_scene.core.config import settings
from traffic_scene.inference.pipeline import run_scene_understanding_pipeline


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for inference execution."""
    parser = argparse.ArgumentParser(
        description=(
            "Run SegFormer-B2 semantic segmentation and Depth Anything V2 "
            "metric depth estimation on an image or video."
        ),
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default=(
            "datasets/cityscapes/leftImg8bit/test/bielefeld/"
            "bielefeld_000000_011367_leftImg8bit.png"
        ),
        help="Path to input image or video file.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(settings.resolved_output_dir),
        help="Directory where inference outputs will be written.",
    )
    parser.add_argument(
        "--seg-model",
        default=str(settings.resolved_seg_model_path),
        help="Path to the semantic segmentation model checkpoint.",
    )
    parser.add_argument(
        "--depth-model-id",
        default=settings.depth_model_id,
        help="Hugging Face model identifier for Depth Anything V2 metric depth.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the scene understanding CLI."""
    args = parse_args()
    run_scene_understanding_pipeline(
        input_path=args.input_path,
        output_dir=args.output_dir,
        segmentation_model_path=args.seg_model,
        depth_model_id=args.depth_model_id,
    )


if __name__ == "__main__":
    main()
