"""Media processing utilities for handling images and videos."""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional

import torch

from inference.depth.model_loader import load_depth_model
from inference.segmentation.model_loader import load_segmentation_model
from utils.read_image import load_rgb_image

from .frame_processor import process_single_frame

from inference.pipeline.config import DEPTH_MODEL_PATH, SEGMENTATION_MODEL_PATH


class MediaProcessor:
    """Handles processing of both images and videos through the pipeline."""

    def __init__(
        self,
        segmentation_model_path: str = SEGMENTATION_MODEL_PATH,
        depth_model_path: str = DEPTH_MODEL_PATH,
        device: Optional[torch.device] = None,
    ):
        """Initialize the media processor with model paths and device."""
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.segmentation_model_path = segmentation_model_path
        self.depth_model_path = depth_model_path

        # Models will be loaded lazily
        self.seg_model = None
        self.depth_model = None
        self.depth_transform = None

    def _load_models(self):
        """Load models if not already loaded."""
        if self.seg_model is None or self.depth_model is None:
            print("⏳ Đang tải các mô hình AI lên bộ nhớ...")
            self.seg_model = load_segmentation_model(
                model_path=self.segmentation_model_path, device=self.device
            )
            self.depth_model, self.depth_transform = load_depth_model(
                device=self.device, model_path=self.depth_model_path
            )
            print("✅ Tải mô hình thành công.")

    def process_image(self, input_path: str, output_dir: str = "outputs") -> None:
        """Process a single image through the pipeline."""
        self._load_models()

        print(f"🖼️ Phát hiện đầu vào là Ảnh: {input_path}")
        image = load_rgb_image(input_path)

        color_mask, depth_heatmap, fusion_overlay, object_distances = (
            process_single_frame(
                image=image,
                seg_model=self.seg_model,
                depth_model=self.depth_model,
                depth_transform=self.depth_transform,
                device=self.device,
            )
        )

        # Save result images
        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)

        input_path_obj = Path(input_path)
        image_stem = input_path_obj.stem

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

        print(
            f"🎉 Đã xử lý xong ảnh! Các file đầu ra nằm trong thư mục: '{output_dir}'"
        )

    def process_video(self, input_path: str, output_dir: str = "outputs") -> None:
        """Process a video through the pipeline."""
        self._load_models()

        print(f"🎬 Phát hiện đầu vào là Video: {input_path}")
        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            print(f"❌ Không thể mở file video: {input_path}")
            return

        # Read video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Setup output video
        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)

        input_path_obj = Path(input_path)
        output_video_path = output_dir_path / f"{input_path_obj.stem}_fusion_output.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            str(output_video_path), fourcc, fps, (width, height)
        )

        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB for AI models
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process frame through pipeline
            _, _, fusion_overlay, _ = process_single_frame(
                image=frame_rgb,
                seg_model=self.seg_model,
                depth_model=self.depth_model,
                depth_transform=self.depth_transform,
                device=self.device,
            )

            # Convert fusion result back to BGR for video writer
            fusion_bgr = cv2.cvtColor(fusion_overlay, cv2.COLOR_RGB2BGR)
            video_writer.write(fusion_bgr)

            frame_count += 1
            if frame_count % 10 == 0 or frame_count == total_frames:
                print(f"🎥 Đang xử lý: {frame_count}/{total_frames} frames...")

        cap.release()
        video_writer.release()
        # Ensure the MP4 has the `moov` atom at the start for web playback
        try:
            self._faststart_mp4(output_video_path)
        except Exception:
            # If ffmpeg is not available or remux fails, keep the original file
            pass

        print(f"🎉 Đã xử lý xong video! Kết quả lưu tại: {output_video_path}")

    def _faststart_mp4(self, path: Path) -> None:
        """Remux MP4 to put the `moov` atom at the beginning using ffmpeg.

        This helps browsers start playback immediately without needing to
        download the whole file when the metadata (`moov`) is at the end.
        If ffmpeg is not installed or remux fails, this is a best-effort
        operation and will not raise to avoid breaking the pipeline.
        """
        import shutil
        import subprocess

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
                try:
                    tmp_path.unlink()
                except Exception:
                    pass


def get_file_type(file_path: str) -> str:
    """Determine if file is image, video, or unsupported."""
    path_obj = Path(file_path)
    extension = path_obj.suffix.lower()

    video_extensions = {".mp4", ".avi", ".mov", ".mkv"}
    image_extensions = {".png", ".jpg", ".jpeg"}

    if extension in video_extensions:
        return "video"
    elif extension in image_extensions:
        return "image"
    else:
        return "unsupported"
