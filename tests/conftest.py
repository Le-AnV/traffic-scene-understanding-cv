"""Shared pytest fixtures for unit and parity tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from traffic_scene.core.config import BASE_DIR, settings


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the repository root path."""
    return BASE_DIR


@pytest.fixture(scope="session")
def seg_checkpoint_path() -> Path:
    """Return the local SegFormer-B2 PyTorch checkpoint path if present."""
    path = settings.resolved_seg_model_path
    if not path.is_file():
        pytest.skip(f"SegFormer-B2 checkpoint not found locally: {path}")
    return path


@pytest.fixture(scope="session")
def seg_onnx_path() -> Path:
    """Return the local SegFormer-B2 ONNX model path if present."""
    path = settings.resolved_seg_onnx_path
    if not path.is_file():
        pytest.skip(f"SegFormer-B2 ONNX model not found locally: {path}")
    return path


@pytest.fixture(scope="session")
def depth_onnx_path() -> Path:
    """Return the local Depth Anything V2 Metric Outdoor Small ONNX model path if present."""
    path = settings.resolved_depth_onnx_path
    if not path.is_file():
        pytest.skip(f"Depth Anything V2 ONNX model not found locally: {path}")
    return path


@pytest.fixture(scope="session")
def synthetic_traffic_image() -> np.ndarray:
    """Generate a deterministic structured RGB uint8 scene image (720x1280x3)."""
    height, width = 720, 1280
    rng = np.random.default_rng(12345)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    # Sky top band
    image[: height // 2, :, :] = np.array([135, 180, 225], dtype=np.uint8)
    # Road bottom band
    image[height // 2 :, :, :] = np.array([90, 90, 95], dtype=np.uint8)
    # Synthetic vehicle block
    image[380:540, 480:760, :] = np.array([30, 50, 140], dtype=np.uint8)
    # Add mild texture noise
    noise = rng.integers(-15, 16, size=image.shape, dtype=np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
