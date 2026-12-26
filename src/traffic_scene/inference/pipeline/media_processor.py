"""Media processing utilities for running the pipeline on images and videos."""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import torch

from traffic_scene.core.config import settings
from traffic_scene.core.runtime import resolve_device
from traffic_scene.inference.depth.predictor import DepthBackendName, DepthPredictor
from traffic_scene.inference.pipeline.config import (
    DEPTH_MODEL_ID,
    SEGMENTATION_MODEL_PATH,
)
from traffic_scene.inference.pipeline.frame_processor import process_single_frame
from traffic_scene.inference.pipeline.schemas import (
    MediaPipelineResult,
    SceneObjectDistance,
)
from traffic_scene.inference.segmentation.predictor import (
    BackendName,
    SegmentationPredictor,
)
from traffic_scene.utils.image_io import load_rgb_image

logger = logging.getLogger(__name__)


class MediaProcessor:
    """Thread-safe processor that loads models once and runs image/video inference."""

    def __init__(
        self,
        segmentation_model_path: str = SEGMENTATION_MODEL_PATH,
        depth_model_id: str = DEPTH_MODEL_ID,
        device: torch.device | None = None,
        segmentation_onnx_path: str | None = None,
        segmentation_backend: BackendName | None = None,
        segmentation_input_size: tuple[int, int] | None = None,
        depth_onnx_path: str | None = None,
        depth_backend: DepthBackendName | None = None,
        depth_input_size: int | None = None,
        num_threads: int | None = None,
    ) -> None:
        """Initialize the processor with segmentation/depth model settings and device."""
        self.device = resolve_device(device)
        self.segmentation_model_path = segmentation_model_path
        self.segmentation_onnx_path = segmentation_onnx_path or str(
            settings.resolved_seg_onnx_path
        )
        self.segmentation_backend = segmentation_backend or settings.seg_backend
        self.segmentation_input_size = segmentation_input_size or settings.seg_input_size

        self.depth_model_id = depth_model_id
        self.depth_onnx_path = depth_onnx_path or str(settings.resolved_depth_onnx_path)
        self.depth_backend = depth_backend or settings.depth_backend
        self.depth_input_size = depth_input_size or settings.depth_input_size
        self.num_threads = num_threads

        self.seg_model: Any = None
        self.depth_model: Any = None
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Return True once both segmentation and depth models have been loaded."""
        return self.seg_model is not None and self.depth_model is not None

    def load_models(self) -> None:
        """Thread-safely load segmentation and metric depth predictors once into memory."""
        if self.is_loaded:
            return
        with self._load_lock:
            if self.is_loaded:
                return
            logger.info("Loading segmentation and metric depth predictors into memory...")
            self.seg_model = SegmentationPredictor(
                model_path=self.segmentation_model_path,
                onnx_path=self.segmentation_onnx_path,
                backend=self.segmentation_backend,
                device=self.device,
                input_size=self.segmentation_input_size,
                num_threads=self.num_threads,
            )
            self.depth_model = DepthPredictor(
                model_id=self.depth_model_id,
                onnx_path=self.depth_onnx_path,
                backend=self.depth_backend,
                device=self.device,
                input_size=self.depth_input_size,
                num_threads=self.num_threads,
            )
            logger.info(
                "Predictors loaded successfully (seg=%s, depth=%s).",
                getattr(self.seg_model, "backend", "custom"),
                getattr(self.depth_model, "backend", "custom"),
            )

    def _load_models(self) -> None:
        """Backward-compatible alias for ``load_models``."""
        self.load_models()

    def process_image(
        self,
        input_path: str,
        output_dir: str = "outputs",
    ) -> MediaPipelineResult:
        """Process a single image, write output PNGs, and return structured results."""
        image = load_rgb_image(input_path)
        self.load_models()

        logger.info("Processing image: %s", input_path)
        start_time = time.perf_counter()

        color_mask, depth_heatmap, fusion_overlay, object_distances = (
            process_single_frame(
                image=image,
                seg_model=self.seg_model,
                depth_model=self.depth_model,
                device=self.device,
            )
        )

        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
        image_stem = Path(input_path).stem

        segmentation_path = output_dir_path / f"{image_stem}_segmentation.png"
        depth_path = output_dir_path / f"{image_stem}_depth.png"
        fusion_path = output_dir_path / f"{image_stem}_fusion.png"

        cv2.imwrite(str(segmentation_path), cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(depth_path), cv2.cvtColor(depth_heatmap, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(fusion_path), cv2.cvtColor(fusion_overlay, cv2.COLOR_RGB2BGR))

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info(
            "Saved image inference outputs to %s (%.1f ms, %d objects)",
            output_dir_path,
            latency_ms,
            len(object_distances),
        )

        return MediaPipelineResult(
            media_type="image",
            output_paths={
                "segmentation": str(segmentation_path),
                "depth": str(depth_path),
                "fusion": str(fusion_path),
            },
            object_distances=object_distances,
            latency_ms=latency_ms,
        )

    def process_video(
        self,
        input_path: str,
        output_dir: str = "outputs",
    ) -> MediaPipelineResult:
        """Process a video frame-by-frame, write a fused MP4, and return results."""
        self.load_models()

        logger.info("Processing video: %s", input_path)
        start_time = time.perf_counter()
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video file: {input_path}")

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
        last_object_distances: list[SceneObjectDistance] = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            _, _, fusion_overlay, last_object_distances = process_single_frame(
                image=frame_rgb,
                seg_model=self.seg_model,
                depth_model=self.depth_model,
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

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info("Saved video inference output to %s (%.1f ms)", output_video_path, latency_ms)

        return MediaPipelineResult(
            media_type="video",
            output_paths={"fusion": str(output_video_path)},
            object_distances=last_object_distances,
            latency_ms=latency_ms,
        )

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
