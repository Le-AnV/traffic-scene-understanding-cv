"""CPU latency and RSS memory stability tests for repeated inference runs."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import pytest
import torch

from traffic_scene.inference.depth.config import DEFAULT_DEPTH_MODEL_ID
from traffic_scene.inference.depth.predictor import DepthPredictor
from traffic_scene.inference.pipeline.frame_processor import process_single_frame
from traffic_scene.inference.pipeline.media_processor import MediaProcessor
from traffic_scene.inference.segmentation.predictor import SegmentationPredictor


@pytest.mark.performance
def test_warm_inference_is_faster_than_cold_load_plus_first_frame(
    seg_checkpoint_path: Path,
    seg_onnx_path: Path,
    depth_onnx_path: Path,
    synthetic_traffic_image: np.ndarray,
    tmp_path: Path,
) -> None:
    """Reusing loaded models in MediaProcessor makes warm requests faster than cold startup."""
    input_path = tmp_path / "perf_frame.png"
    cv2.imwrite(str(input_path), cv2.cvtColor(synthetic_traffic_image, cv2.COLOR_RGB2BGR))

    processor = MediaProcessor(
        segmentation_model_path=str(seg_checkpoint_path),
        segmentation_onnx_path=str(seg_onnx_path),
        segmentation_backend="auto",
        segmentation_input_size=(384, 768),
        depth_model_id=DEFAULT_DEPTH_MODEL_ID,
        depth_onnx_path=str(depth_onnx_path),
        depth_backend="auto",
        depth_input_size=392,
        device=torch.device("cpu"),
    )

    assert not processor.is_loaded
    t0 = time.perf_counter()
    cold_result = processor.process_image(str(input_path), str(tmp_path / "cold"))
    cold_total_ms = (time.perf_counter() - t0) * 1000.0
    assert processor.is_loaded
    assert cold_result.latency_ms > 0.0
    cold_load_overhead_ms = cold_total_ms - cold_result.latency_ms
    assert cold_load_overhead_ms > 50.0

    # Calling load_models() again must be a near-zero-cost no-op
    t_reload = time.perf_counter()
    processor.load_models()
    warm_reload_ms = (time.perf_counter() - t_reload) * 1000.0
    assert warm_reload_ms < 5.0

    warm_times_ms: list[float] = []
    for idx in range(3):
        t_start = time.perf_counter()
        warm_result = processor.process_image(str(input_path), str(tmp_path / f"warm_{idx}"))
        warm_times_ms.append((time.perf_counter() - t_start) * 1000.0)
        assert warm_result.latency_ms > 0.0
        assert processor.is_loaded

    warm_best_ms = min(warm_times_ms)
    assert warm_best_ms < cold_total_ms, (
        f"Expected best warm latency ({warm_best_ms:.1f}ms) < cold+first "
        f"({cold_total_ms:.1f}ms); warm runs={warm_times_ms}"
    )


@pytest.mark.performance
def test_repeated_inference_has_no_unbounded_memory_leak(
    seg_checkpoint_path: Path,
    seg_onnx_path: Path,
    depth_onnx_path: Path,
    synthetic_traffic_image: np.ndarray,
) -> None:
    """Repeated warm single-frame inference keeps process RSS bounded without leaks."""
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
        backend="auto",
        device="cpu",
        input_size=392,
        keep_aspect_ratio=False,
    )

    # Warm up caches/allocators before establishing baseline RSS
    process_single_frame(
        image=synthetic_traffic_image,
        seg_model=seg_predictor,
        depth_model=depth_predictor,
        device=torch.device("cpu"),
    )
    gc.collect()

    process = psutil.Process()
    baseline_rss_mb = process.memory_info().rss / (1024 * 1024)

    for _ in range(4):
        color_mask, depth_heatmap, fusion_overlay, _ = process_single_frame(
            image=synthetic_traffic_image,
            seg_model=seg_predictor,
            depth_model=depth_predictor,
            device=torch.device("cpu"),
        )
        assert color_mask.shape == synthetic_traffic_image.shape
        assert depth_heatmap.shape == synthetic_traffic_image.shape
        assert fusion_overlay.shape == synthetic_traffic_image.shape

    gc.collect()
    final_rss_mb = process.memory_info().rss / (1024 * 1024)
    rss_growth_mb = final_rss_mb - baseline_rss_mb

    assert rss_growth_mb < 150.0, (
        f"Unexpected RSS growth across 4 warm frames: +{rss_growth_mb:.2f} MB "
        f"(baseline={baseline_rss_mb:.2f} MB, final={final_rss_mb:.2f} MB)"
    )
