"""Unit, parity, and end-to-end ONNX tests for Depth Anything V2 Metric Outdoor Small."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from transformers import AutoImageProcessor

from traffic_scene.inference.depth.config import DEFAULT_DEPTH_MODEL_ID
from traffic_scene.inference.depth.loader import load_depth_model
from traffic_scene.inference.depth.postprocess import (
    build_depth_colormap,
    normalize_depth_for_visualization,
)
from traffic_scene.inference.depth.predictor import (
    DepthPredictor,
    resolve_depth_backend,
)
from traffic_scene.inference.depth.preprocess import (
    compute_depth_resize_hw,
    preprocess_depth_numpy,
)
from traffic_scene.inference.pipeline.frame_processor import process_single_frame
from traffic_scene.inference.pipeline.object_analysis import classify_metric_distance
from traffic_scene.inference.segmentation.predictor import SegmentationPredictor


def test_compute_depth_resize_hw_multiples_of_14() -> None:
    """Computed DINOv2 input dimensions are always positive multiples of 14."""
    for orig_h, orig_w in ((720, 1280), (1024, 2048), (480, 640), (518, 518)):
        h, w = compute_depth_resize_hw(orig_h, orig_w, input_size=518, keep_aspect_ratio=True)
        assert h % 14 == 0 and w % 14 == 0
        assert h > 0 and w > 0

    assert compute_depth_resize_hw(720, 1280, input_size=392, keep_aspect_ratio=False) == (
        392,
        392,
    )

    with pytest.raises(ValueError, match="divisible by 14"):
        compute_depth_resize_hw(720, 1280, input_size=500)


def test_preprocess_depth_matches_hf_image_processor(
    synthetic_traffic_image: np.ndarray,
) -> None:
    """Our standalone depth preprocessing matches Hugging Face AutoImageProcessor."""
    hf_processor = AutoImageProcessor.from_pretrained(DEFAULT_DEPTH_MODEL_ID)
    hf_pixels = hf_processor(images=synthetic_traffic_image, return_tensors="np")["pixel_values"]
    our_pixels = preprocess_depth_numpy(
        synthetic_traffic_image,
        input_size=518,
        keep_aspect_ratio=True,
    )

    assert our_pixels.shape == hf_pixels.shape
    assert our_pixels.dtype == np.float32
    assert float(np.abs(our_pixels - hf_pixels).max()) < 1e-4


def test_metric_distance_thresholds() -> None:
    """Metric proximity classification uses <10m near, 10-25m medium, >=25m far."""
    assert classify_metric_distance(3.5) == "near"
    assert classify_metric_distance(9.99) == "near"
    assert classify_metric_distance(10.0) == "medium"
    assert classify_metric_distance(18.4) == "medium"
    assert classify_metric_distance(24.99) == "medium"
    assert classify_metric_distance(25.0) == "far"
    assert classify_metric_distance(65.0) == "far"


def test_heatmap_orientation_closer_is_brighter() -> None:
    """Closer metric distances (smaller meters) render brighter than farther distances."""
    height, width = 100, 200
    depth_meters = np.tile(np.linspace(3.0, 50.0, width, dtype=np.float32), (height, 1))

    near_bright = normalize_depth_for_visualization(depth_meters)
    assert float(near_bright[:, :20].mean()) > float(near_bright[:, -20:].mean())

    heatmap = build_depth_colormap(depth_meters)
    assert heatmap.shape == (height, width, 3)
    assert heatmap.dtype == np.uint8

    # Compute perceptual luminance Y = 0.299 R + 0.587 G + 0.114 B
    luminance = (
        0.299 * heatmap[..., 0].astype(np.float32)
        + 0.587 * heatmap[..., 1].astype(np.float32)
        + 0.114 * heatmap[..., 2].astype(np.float32)
    )
    near_luminance = float(luminance[:, :20].mean())
    far_luminance = float(luminance[:, -20:].mean())
    assert near_luminance > far_luminance + 50.0


def test_resolve_depth_backend(tmp_path: Path) -> None:
    """Auto depth backend prefers PyTorch CPU (fused SDPA) while explicit ONNX stays supported."""
    existing = tmp_path / "depth.onnx"
    existing.write_bytes(b"stub")
    missing = tmp_path / "missing.onnx"
    cpu = torch.device("cpu")

    assert resolve_depth_backend("auto", existing, cpu) == "pytorch"
    assert resolve_depth_backend("auto", missing, cpu) == "pytorch"
    assert resolve_depth_backend("pytorch", existing, cpu) == "pytorch"
    assert resolve_depth_backend("onnx", existing, cpu) == "onnx"

    with pytest.raises(FileNotFoundError, match="ONNX depth backend requested"):
        resolve_depth_backend("onnx", missing, cpu)


def test_load_depth_anything_v2_metric_outdoor_small() -> None:
    """Depth-Anything-V2-Metric-Outdoor-Small-hf loads with metric config (max_depth=80m)."""
    model = load_depth_model(model_id=DEFAULT_DEPTH_MODEL_ID, device=torch.device("cpu"))
    assert not model.training
    assert getattr(model.config, "depth_estimation_type", None) == "metric"
    assert float(getattr(model.config, "max_depth", 0.0)) == 80.0


def test_depth_onnx_model_graph_is_valid(depth_onnx_path: Path) -> None:
    """Exported Depth Anything V2 Metric Outdoor Small ONNX graph passes onnx.checker."""
    onnx_model = onnx.load(str(depth_onnx_path))
    onnx.checker.check_model(onnx_model)


def test_depth_pytorch_vs_onnx_live_parity(
    depth_onnx_path: Path,
    synthetic_traffic_image: np.ndarray,
) -> None:
    """PyTorch CPU (auto default) and explicit ONNX Runtime CPU predictions match closely."""
    pt_predictor = DepthPredictor(
        model_id=DEFAULT_DEPTH_MODEL_ID,
        onnx_path=depth_onnx_path,
        backend="auto",
        device="cpu",
        input_size=392,
        keep_aspect_ratio=False,
    )
    ort_predictor = DepthPredictor(
        model_id=DEFAULT_DEPTH_MODEL_ID,
        onnx_path=depth_onnx_path,
        backend="onnx",
        device="cpu",
        input_size=392,
        keep_aspect_ratio=False,
    )
    assert pt_predictor.backend == "pytorch"
    assert ort_predictor.backend == "onnx"

    pt_meters = pt_predictor.predict_meters(synthetic_traffic_image)
    ort_meters, ort_heatmap = ort_predictor.predict(synthetic_traffic_image)

    orig_h, orig_w = synthetic_traffic_image.shape[:2]
    assert pt_meters.shape == (orig_h, orig_w)
    assert ort_meters.shape == (orig_h, orig_w)
    assert ort_heatmap.shape == (orig_h, orig_w, 3)
    assert np.isfinite(pt_meters).all()
    assert np.isfinite(ort_meters).all()
    assert float(pt_meters.min()) >= 0.0
    assert float(ort_meters.min()) >= 0.0
    assert float(ort_meters.max()) <= 80.0

    abs_err = np.abs(pt_meters - ort_meters)
    pearson_r = float(np.corrcoef(pt_meters.ravel(), ort_meters.ravel())[0, 1])
    assert float(abs_err.mean()) < 0.01
    assert float(abs_err.max()) < 0.05
    assert pearson_r > 0.999


def test_end_to_end_real_onnx_segformer_and_depth_single_frame(
    seg_checkpoint_path: Path,
    seg_onnx_path: Path,
    depth_onnx_path: Path,
    synthetic_traffic_image: np.ndarray,
) -> None:
    """Full end-to-end single-frame smoke test using real SegFormer-B2 ONNX + Depth V2 ONNX."""
    seg_predictor = SegmentationPredictor(
        model_path=seg_checkpoint_path,
        onnx_path=seg_onnx_path,
        backend="auto",
        device="cpu",
        input_size=(384, 768),
    )
    depth_predictor = DepthPredictor(
        model_id=DEFAULT_DEPTH_MODEL_ID,
        onnx_path=depth_onnx_path,
        backend="onnx",
        device="cpu",
        input_size=392,
        keep_aspect_ratio=False,
    )
    assert seg_predictor.backend == "onnx"
    assert depth_predictor.backend == "onnx"

    color_mask, depth_heatmap, fusion_overlay, object_distances = process_single_frame(
        image=synthetic_traffic_image,
        seg_model=seg_predictor,
        depth_model=depth_predictor,
        device=torch.device("cpu"),
    )

    orig_h, orig_w = synthetic_traffic_image.shape[:2]
    assert color_mask.shape == (orig_h, orig_w, 3)
    assert depth_heatmap.shape == (orig_h, orig_w, 3)
    assert fusion_overlay.shape == (orig_h, orig_w, 3)
    assert color_mask.dtype == np.uint8
    assert depth_heatmap.dtype == np.uint8
    assert fusion_overlay.dtype == np.uint8

    for item in object_distances:
        assert item.distance_unit == "meters"
        assert 0.0 <= item.median_depth <= 80.0
        assert item.distance_label in {"near", "medium", "far"}
        assert "m)" in item.display_label
