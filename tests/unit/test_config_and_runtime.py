"""Unit tests for centralized settings, CPU runtime tuning, and API validation."""

from __future__ import annotations

from pathlib import Path

import cv2
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from traffic_scene.api.main import app
from traffic_scene.core.config import BASE_DIR, Settings, resolve_project_path
from traffic_scene.core.runtime import (
    build_ort_session_options,
    configure_cpu_runtime,
    resolve_cpu_threads,
    resolve_device,
)


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default Settings should point to SegFormer-B2, Depth Anything V2 Metric, and CPU mode."""
    for env_key in (
        "SEG_MODEL_PATH",
        "SEGMENTATION_MODEL_PATH",
        "SEG_ONNX_PATH",
        "SEG_BACKEND",
        "SEG_INPUT_HEIGHT",
        "SEG_INPUT_WIDTH",
        "DEPTH_MODEL_ID",
        "DEPTH_ONNX_PATH",
        "DEPTH_BACKEND",
        "DEPTH_INPUT_SIZE",
        "DEPTH_NEAR_MAX_METERS",
        "DEPTH_MEDIUM_MAX_METERS",
        "DEPTH_MAX_METERS",
        "INFERENCE_DEVICE",
        "CPU_NUM_THREADS",
    ):
        monkeypatch.delenv(env_key, raising=False)

    cfg = Settings(_env_file=None)
    assert cfg.seg_model_path == "checkpoints/best_segformer_b2_model.pth"
    assert cfg.seg_onnx_path == "checkpoints/segformer_b2.onnx"
    assert cfg.seg_backend == "auto"
    assert cfg.seg_input_size == (512, 1024)
    assert cfg.depth_model_id == "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
    assert cfg.depth_onnx_path == "checkpoints/depth_anything_v2_metric_outdoor_small.onnx"
    assert cfg.depth_backend == "auto"
    assert cfg.depth_input_size == 518
    assert cfg.depth_near_max_meters == 10.0
    assert cfg.depth_medium_max_meters == 25.0
    assert cfg.depth_max_meters == 80.0
    assert cfg.inference_device == "cpu"
    assert cfg.cpu_num_threads == 4
    assert cfg.resolved_seg_model_path == BASE_DIR / "checkpoints/best_segformer_b2_model.pth"
    assert cfg.resolved_seg_onnx_path == BASE_DIR / "checkpoints/segformer_b2.onnx"
    assert (
        cfg.resolved_depth_onnx_path
        == BASE_DIR / "checkpoints/depth_anything_v2_metric_outdoor_small.onnx"
    )


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables should override default model paths and dimensions."""
    monkeypatch.setenv("SEG_MODEL_PATH", "custom/model.pth")
    monkeypatch.setenv("SEG_ONNX_PATH", "custom/model.onnx")
    monkeypatch.setenv("SEG_BACKEND", "onnx")
    monkeypatch.setenv("SEG_INPUT_HEIGHT", "384")
    monkeypatch.setenv("SEG_INPUT_WIDTH", "768")
    monkeypatch.setenv("DEPTH_BACKEND", "pytorch")
    monkeypatch.setenv("DEPTH_INPUT_SIZE", "392")
    monkeypatch.setenv("DEPTH_NEAR_MAX_METERS", "8.0")
    monkeypatch.setenv("CPU_NUM_THREADS", "4")

    cfg = Settings(_env_file=None)
    assert cfg.seg_model_path == "custom/model.pth"
    assert cfg.seg_onnx_path == "custom/model.onnx"
    assert cfg.seg_backend == "onnx"
    assert cfg.seg_input_size == (384, 768)
    assert cfg.depth_backend == "pytorch"
    assert cfg.depth_input_size == 392
    assert cfg.depth_near_max_meters == 8.0
    assert cfg.cpu_num_threads == 4


def test_settings_depth_input_size_must_be_multiple_of_14(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DEPTH_INPUT_SIZE not divisible by 14 should raise a ValidationError."""
    monkeypatch.setenv("DEPTH_INPUT_SIZE", "500")
    with pytest.raises(ValidationError, match="divisible by 14"):
        Settings(_env_file=None)


def test_settings_legacy_segmentation_env_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    """Legacy SEGMENTATION_MODEL_PATH env var should remain supported."""
    monkeypatch.delenv("SEG_MODEL_PATH", raising=False)
    monkeypatch.setenv("SEGMENTATION_MODEL_PATH", "legacy/unet.pth")

    cfg = Settings(_env_file=None)
    assert cfg.seg_model_path == "legacy/unet.pth"


def test_resolve_project_path(tmp_path: Path) -> None:
    """Relative paths resolve against base_dir while absolute paths stay unchanged."""
    assert resolve_project_path("checkpoints/a.pth", base_dir=tmp_path) == (
        tmp_path / "checkpoints/a.pth"
    )
    abs_path = tmp_path / "abs.pth"
    assert resolve_project_path(abs_path, base_dir=BASE_DIR) == abs_path


def test_resolve_device() -> None:
    """Device resolution handles cpu, auto, torch.device, and invalid specs."""
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert auto_dev.type in {"cpu", "cuda"}

    with pytest.raises(ValueError, match="Unsupported inference device"):
        resolve_device("tpu")


def test_configure_cpu_runtime_and_ort_options() -> None:
    """CPU runtime tuning configures PyTorch, OpenCV, and ONNX Runtime SessionOptions."""
    original_torch_threads = torch.get_num_threads()
    original_cv2_threads = cv2.getNumThreads()
    try:
        configured = configure_cpu_runtime(4)
        assert configured == 4
        assert torch.get_num_threads() == 4
        assert cv2.getNumThreads() == 1

        session_options = build_ort_session_options(4)
        assert session_options.graph_optimization_level == (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        assert session_options.intra_op_num_threads == 4
        assert session_options.inter_op_num_threads == 1
        assert session_options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
        assert session_options.get_session_config_entry("session.intra_op.allow_spinning") == "0"
        assert session_options.get_session_config_entry("session.inter_op.allow_spinning") == "0"

        assert resolve_cpu_threads(6) == 6
        assert resolve_cpu_threads(None) >= 1
    finally:
        torch.set_num_threads(original_torch_threads)
        cv2.setNumThreads(original_cv2_threads)


def test_api_health_and_invalid_upload_rejection() -> None:
    """FastAPI health endpoint succeeds and /api/predict rejects invalid extensions."""
    client = TestClient(app)
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    bad_resp = client.post(
        "/api/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad_resp.status_code == 400
    assert "Unsupported image format" in bad_resp.json()["detail"]
