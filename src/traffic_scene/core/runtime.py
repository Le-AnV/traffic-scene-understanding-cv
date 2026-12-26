"""CPU and device runtime configuration helpers for PyTorch, OpenCV, and ONNX Runtime."""

from __future__ import annotations

import os

import cv2
import onnxruntime as ort
import psutil
import torch

from traffic_scene.core.config import settings


def resolve_device(device_spec: str | torch.device | None = None) -> torch.device:
    """Resolve the target PyTorch device from an explicit spec or settings."""
    if isinstance(device_spec, torch.device):
        return device_spec

    spec = (device_spec or settings.inference_device).lower()
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raise ValueError(f"Unsupported inference device specification: {spec!r}")


def resolve_cpu_threads(num_threads: int | None = None) -> int:
    """Determine the optimal CPU intra-op thread count for inference."""
    if num_threads is not None and num_threads > 0:
        return num_threads

    if settings.cpu_num_threads > 0:
        return settings.cpu_num_threads

    physical_cores = psutil.cpu_count(logical=False)
    if physical_cores and physical_cores > 0:
        return int(physical_cores)

    return max(1, os.cpu_count() or 4)


def configure_cpu_runtime(num_threads: int | None = None) -> int:
    """Configure PyTorch and OpenCV thread pools for optimal CPU inference.

    Sets PyTorch intra-op threads to the configured CPU core count while clamping
    OpenCV to a single thread to avoid thread oversubscription during preprocessing.

    Args:
        num_threads: Optional explicit CPU thread count. When omitted or zero,
            falls back to settings or physical core count.

    Returns:
        The configured number of CPU intra-op threads.
    """
    threads = resolve_cpu_threads(num_threads)
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    return threads


def build_ort_session_options(num_threads: int | None = None) -> ort.SessionOptions:
    """Create optimized ONNX Runtime SessionOptions for CPU execution.

    Disables thread-pool spin-waiting so ORT worker threads yield immediately after
    ``session.run()`` instead of contending with PyTorch OpenMP threads during hybrid
    ONNX + PyTorch pipelines.

    Args:
        num_threads: Optional explicit intra-op thread count.

    Returns:
        Configured ``onnxruntime.SessionOptions`` with full graph optimization enabled.
    """
    threads = resolve_cpu_threads(num_threads)
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.intra_op_num_threads = threads
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session_options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return session_options
