"""Media processing utilities for running the pipeline on images and videos."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import cv2
import torch

from traffic_scene.core.config import settings
from traffic_scene.core.runtime import resolve_device
from traffic_scene.inference.depth.loader import load_depth_model
from traffic_scene.inference.pipeline.config import (
    DEPTH_MODEL_PATH,
    SEGMENTATION_MODEL_PATH,
)
from traffic_scene.inference.pipeline.frame_processor import process_single_frame
from traffic_scene.inference.segmentation.predictor import (
    BackendName,
    SegmentationPredictor,
)
from traffic_scene.utils.image_io import load_rgb_image

logger = logging.getLogger(__name__)


class MediaProcessor:
    """Processes image and video files through the scene understanding pipeline."""

    def __init__(
        self,
        segmentation_model_path: str = SEGMENTATION_MODEL_PATH,
        depth_model_path: str = DEPTH_MODEL_PATH,
        device: torch.device | None = None,
        segmentation_onnx_path: str | None = None,
        segmentation_backend: BackendName | None = None,
        num_threads: int | None = None,
    ) -> None:
        """Initialize the processor with model paths and target compute device."""
        self.device = resolve_device(device)
        self.segmentation_model_path = segmentation_model_path
        self.segmentation_onnx_path = segmentation_onnx_path or str(
            settings.resolved_seg_onnx_path
        )
        self.segmentation_backend = segmentation_backend or settings.seg_backend
        self.num_threads = num_threads
        self.depth_model_path = depth_model_path

        self.seg_model: SegmentationPredictor | None = None
        self.depth_model = None
        self.depth_transform = None

    def _load_models(self) -> None:
        """Lazily load segmentation and depth models into memory."""
        if self.seg_model is None or self.depth_model is None:
            logger.info("Loading segmentation and depth models into memory...")
            self.seg_model = SegmentationPredictor(
                model_path=self.segmentation_model_path,
                onnx_path=self.segmentation_onnx_path,
                backend=self.segmentation_backend,
                device=self.device,
                num_threads=self.num_threads,
            )
            self.depth_model, self.depth_transform = load_depth_model(
                device=self.device,
                model_path=self.depth_model_path,
            )
            logger.info("Models loaded successfully.")

    def process_image(self, input_path: str, output_dir: str = "outputs") -> None:
        """Process a single image and save segmentation, depth, and fusion PNGs."""
        self._load_models()

        logger.info("Processing image: %s", input_path)
        image = load_rgb_image(input_path)

        color_mask, depth_heatmap, fusion_overlay, _ = process_single_frame(
            image=image,
            seg_model=self.seg_model,
            depth_model=self.depth_model,
            depth_transform=self.depth_transform,
            device=self.device,
        )

        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
        image_stem = Path(input_path).stem

        cv2.imwrite(
            str(output_dir_path / f"{image_stem}_segmentation.png"),
            cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(output_dir_path / f"{image_stem}_depth.png"),
            cv2.cvtColor(depth_heatmap, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(output_dir_path / f"{image_stem}_fusion.png"),
            cv2.cvtColor(fusion_overlay, cv2.COLOR_RGB2BGR),
        )
        logger.info("Saved image inference outputs to %s", output_dir_path)

    def process_video(self, input_path: str, output_dir: str = "outputs") -> None:
        """Process a video frame-by-frame and write a fused MP4 video."""
        self._load_models()

        logger.info("Processing video: %s", input_path)
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            logger.error("Unable to open video file: %s", input_path)
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
        output_video_path = output_dir_path / f"{Path(input_path).stem}_fusion_output.mp4"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            _, _, fusion_overlay, _ = process_single_frame(
                image=frame_rgb,
                seg_model=self.seg_model,
                depth_model=self.depth_model,
                depth_transform=self.depth_transform,
                device=self.device,
            )

            video_writer.write(cv2.cvtColor(fusion_overlay, cv2.COLOR_RGB2BGR))
            frame_count += 1
            if frame_count % 10 == 0 or frame_count == total_frames:
                logger.info("Processed %d/%d frames", frame_count, total_frames)

        cap.release()
        video_writer.release()

        try:
            self._faststart_mp4(output_video_path)
        except Exception:
            logger.debug("Skipping ffmpeg faststart remux for %s", output_video_path)

        logger.info("Saved video inference output to %s", output_video_path)

    def _faststart_mp4(self, path: Path) -> None:
        """Remux an MP4 file to relocate the moov atom to the front for web streaming."""
        src = Path(path)
        if not src.exists():
            return

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            return

        tmp_path = src.with_suffix(".tmp.mp4")
        try:
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(src),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(tmp_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            tmp_path.replace(src)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


def get_file_type(file_path: str) -> str:
    """Return ``'image'``, ``'video'``, or ``'unsupported'`` for a media file path."""
    extension = Path(file_path).suffix.lower()
    video_extensions = {".mp4", ".avi", ".mov", ".mkv"}
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    if extension in video_extensions:
        return "video"
    if extension in image_extensions:
        return "image"
    return "unsupported"
