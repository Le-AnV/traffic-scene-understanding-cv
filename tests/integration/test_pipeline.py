"""Real end-to-end integration tests for image and video processing via MediaProcessor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from traffic_scene.inference.depth.config import DEFAULT_DEPTH_MODEL_ID
from traffic_scene.inference.pipeline import media_processor as media_processor_module
from traffic_scene.inference.pipeline.media_processor import MediaProcessor


def _write_test_rgb_image(path: Path, image: np.ndarray) -> None:
    """Persist an RGB uint8 image to disk as PNG."""
    ok = cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert ok, f"Failed to write test image to {path}"


def test_real_media_processor_image_end_to_end_and_single_load(
    seg_checkpoint_path: Path,
    seg_onnx_path: Path,
    depth_onnx_path: Path,
    synthetic_traffic_image: np.ndarray,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real SegFormer-B2 ONNX + Depth V2 PyTorch process_image writes PNGs and loads models once."""
    load_counts = {"seg": 0, "depth": 0}
    real_seg_cls = media_processor_module.SegmentationPredictor
    real_depth_cls = media_processor_module.DepthPredictor

    def counting_seg_factory(*args: Any, **kwargs: Any) -> Any:
        load_counts["seg"] += 1
        return real_seg_cls(*args, **kwargs)

    def counting_depth_factory(*args: Any, **kwargs: Any) -> Any:
        load_counts["depth"] += 1
        return real_depth_cls(*args, **kwargs)

    monkeypatch.setattr(media_processor_module, "SegmentationPredictor", counting_seg_factory)
    monkeypatch.setattr(media_processor_module, "DepthPredictor", counting_depth_factory)

    input_img = tmp_path / "street_frame.png"
    _write_test_rgb_image(input_img, synthetic_traffic_image)
    out_dir_1 = tmp_path / "out_1"
    out_dir_2 = tmp_path / "out_2"

    processor = MediaProcessor(
        segmentation_model_path=str(seg_checkpoint_path),
        segmentation_onnx_path=str(seg_onnx_path),
        segmentation_backend="auto",
        depth_model_id=DEFAULT_DEPTH_MODEL_ID,
        depth_onnx_path=str(depth_onnx_path),
        depth_backend="auto",
        depth_input_size=392,
        device=torch.device("cpu"),
    )

    result_1 = processor.process_image(str(input_img), str(out_dir_1))
    result_2 = processor.process_image(str(input_img), str(out_dir_2))

    # Evidence-based auto defaults: SegFormer -> ONNX, Depth V2 -> PyTorch
    assert processor.seg_model.backend == "onnx"
    assert processor.depth_model.backend == "pytorch"
    assert load_counts["seg"] == 1
    assert load_counts["depth"] == 1

    orig_h, orig_w = synthetic_traffic_image.shape[:2]
    for res, out_dir in ((result_1, out_dir_1), (result_2, out_dir_2)):
        assert res.media_type == "image"
        assert res.latency_ms > 0.0
        assert set(res.output_paths.keys()) == {"segmentation", "depth", "fusion"}

        for suffix in ("segmentation", "depth", "fusion"):
            out_file = out_dir / f"street_frame_{suffix}.png"
            assert out_file.is_file()
            saved = cv2.imread(str(out_file), cv2.IMREAD_COLOR)
            assert saved is not None
            assert saved.shape[:2] == (orig_h, orig_w)

        serialized = res.to_dict()
        for item in serialized["object_distances"]:
            assert item["distance_unit"] == "meters"
            assert 0.0 <= item["median_depth"] <= 80.0
            assert item["distance_label"] in {"near", "medium", "far"}


def test_real_media_processor_video_offline_cli_pipeline(
    seg_checkpoint_path: Path,
    seg_onnx_path: Path,
    depth_onnx_path: Path,
    synthetic_traffic_image: np.ndarray,
    tmp_path: Path,
) -> None:
    """Offline video CLI pipeline reads a 3-frame MP4 and writes a valid 3-frame fusion MP4."""
    frame_w, frame_h = 320, 192
    video_in = tmp_path / "mini_drive.mp4"
    out_dir = tmp_path / "video_out"

    small_bgr = cv2.resize(
        cv2.cvtColor(synthetic_traffic_image, cv2.COLOR_RGB2BGR),
        (frame_w, frame_h),
        interpolation=cv2.INTER_AREA,
    )
    writer = cv2.VideoWriter(
        str(video_in),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (frame_w, frame_h),
    )
    assert writer.isOpened(), "Failed to initialize synthetic MP4 writer"
    for frame_idx in range(3):
        shifted = np.roll(small_bgr, shift=frame_idx * 4, axis=1)
        writer.write(shifted)
    writer.release()

    processor = MediaProcessor(
        segmentation_model_path=str(seg_checkpoint_path),
        segmentation_onnx_path=str(seg_onnx_path),
        segmentation_backend="auto",
        depth_model_id=DEFAULT_DEPTH_MODEL_ID,
        depth_onnx_path=str(depth_onnx_path),
        depth_backend="auto",
        depth_input_size=392,
        device=torch.device("cpu"),
    )

    result = processor.process_video(str(video_in), str(out_dir))
    assert result.media_type == "video"
    assert result.latency_ms > 0.0

    output_video = out_dir / "mini_drive_fusion_output.mp4"
    assert output_video.is_file()
    assert result.output_paths["fusion"] == str(output_video)

    cap = cv2.VideoCapture(str(output_video))
    assert cap.isOpened(), "Failed to open generated fusion MP4"
    frames_read = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        assert frame.shape == (frame_h, frame_w, 3)
        frames_read += 1
    cap.release()

    assert frames_read == 3
