"""Unified metric depth predictor supporting PyTorch and ONNX Runtime CPU."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
import torch

from traffic_scene.core.config import resolve_project_path, settings
from traffic_scene.core.runtime import (
    build_ort_session_options,
    configure_cpu_runtime,
    resolve_cpu_threads,
    resolve_device,
)
from traffic_scene.inference.depth.loader import load_depth_model
from traffic_scene.inference.depth.postprocess import (
    align_metric_depth,
    build_depth_colormap,
)
from traffic_scene.inference.depth.preprocess import preprocess_depth_numpy

logger = logging.getLogger(__name__)

DepthBackendName = Literal["auto", "onnx", "pytorch"]
ResolvedDepthBackend = Literal["onnx", "pytorch"]


def resolve_depth_backend(
    backend: DepthBackendName,
    onnx_path: Path,
    device: torch.device,
) -> ResolvedDepthBackend:
    """Select the concrete depth inference backend from policy and file availability.

    When ``backend="auto"``, prefers PyTorch (``torch.inference_mode()``) on both CPU
    and CUDA because PyTorch's fused SDPA/oneDNN kernels outperform unfused ONNX Runtime
    for DINOv2 ViT-S/14 on x86_64 AVX2 CPUs. Explicit ``backend="onnx"`` remains
    available for ONNX-only deployments.
    """
    del device
    normalized = backend.lower()
    if normalized == "onnx":
        if not onnx_path.is_file():
            raise FileNotFoundError(
                f"ONNX depth backend requested, but model file does not exist: {onnx_path}"
            )
        return "onnx"
    if normalized in {"pytorch", "auto"}:
        return "pytorch"
    raise ValueError(f"Unsupported depth backend: {backend!r}")


class DepthPredictor:
    """High-level metric depth predictor for Depth Anything V2 Metric Outdoor Small.

    Outputs direct physical distance maps in **meters** (``~0m..80m``, where smaller
    values are closer). When ``backend="auto"``, selects PyTorch CPU/CUDA
    (``torch.inference_mode()``) based on local CPU benchmarks where fused SDPA
    outperforms ONNX Runtime for DINOv2 ViT-S/14. Explicit ``backend="onnx"`` runs
    ONNX Runtime with ``CPUExecutionProvider`` and ``ORT_ENABLE_ALL``.
    """

    def __init__(
        self,
        model_id: str | None = None,
        onnx_path: str | Path | None = None,
        backend: DepthBackendName | None = None,
        device: str | torch.device | None = None,
        input_size: int | None = None,
        keep_aspect_ratio: bool = True,
        max_depth_meters: float | None = None,
        num_threads: int | None = None,
        use_amp: bool = True,
    ) -> None:
        self.device = resolve_device(device)
        self.model_id = model_id or settings.depth_model_id
        self.input_size = input_size or settings.depth_input_size
        self.keep_aspect_ratio = keep_aspect_ratio
        self.max_depth_meters = (
            float(max_depth_meters)
            if max_depth_meters is not None
            else settings.depth_max_meters
        )
        self.num_threads = resolve_cpu_threads(num_threads)
        self.use_amp = use_amp and self.device.type == "cuda"

        self.onnx_path = (
            resolve_project_path(onnx_path)
            if onnx_path is not None
            else settings.resolved_depth_onnx_path
        )

        requested_backend: DepthBackendName = backend or settings.depth_backend
        self.backend: ResolvedDepthBackend = resolve_depth_backend(
            backend=requested_backend,
            onnx_path=self.onnx_path,
            device=self.device,
        )

        if self.device.type == "cpu":
            configure_cpu_runtime(self.num_threads)

        self._model: torch.nn.Module | None = None
        self._session: ort.InferenceSession | None = None
        self._ort_input_name: str | None = None
        self._ort_output_name: str | None = None

        if self.backend == "onnx":
            session_options = build_ort_session_options(self.num_threads)
            self._session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
            self._ort_input_name = self._session.get_inputs()[0].name
            self._ort_output_name = self._session.get_outputs()[0].name
            logger.info(
                "Initialized ONNX Runtime depth session from %s (threads=%d)",
                self.onnx_path,
                self.num_threads,
            )
        else:
            self._model = load_depth_model(
                model_id=self.model_id,
                device=self.device,
            )

    def predict_raw(
        self,
        image: np.ndarray,
        input_size: int | None = None,
        keep_aspect_ratio: bool | None = None,
    ) -> np.ndarray:
        """Run forward inference and return raw predicted depth in meters ``(H_m, W_m)``."""
        target_size = input_size or self.input_size
        preserve_ratio = (
            self.keep_aspect_ratio if keep_aspect_ratio is None else keep_aspect_ratio
        )
        nchw = preprocess_depth_numpy(
            image,
            input_size=target_size,
            keep_aspect_ratio=preserve_ratio,
        )

        if self.backend == "onnx":
            assert self._session is not None
            assert self._ort_input_name is not None
            assert self._ort_output_name is not None
            outputs = self._session.run(
                [self._ort_output_name],
                {self._ort_input_name: nchw},
            )
            raw = np.asarray(outputs[0], dtype=np.float32)
            return np.squeeze(raw, axis=0) if raw.ndim == 3 else raw

        assert self._model is not None
        input_tensor = torch.from_numpy(nchw).to(self.device)
        with torch.inference_mode():
            if self.use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    output = self._model(pixel_values=input_tensor)
            else:
                output = self._model(pixel_values=input_tensor)
            predicted = (
                output.predicted_depth if hasattr(output, "predicted_depth") else output
            )
            return predicted.float().squeeze(0).cpu().numpy()

    def predict_meters(
        self,
        image: np.ndarray,
        input_size: int | None = None,
        keep_aspect_ratio: bool | None = None,
    ) -> np.ndarray:
        """Predict an aligned metric depth map in meters matching ``image.shape[:2]``."""
        raw_depth = self.predict_raw(
            image,
            input_size=input_size,
            keep_aspect_ratio=keep_aspect_ratio,
        )
        return align_metric_depth(
            prediction=raw_depth,
            original_image=image,
            max_depth_meters=self.max_depth_meters,
        )

    def predict(
        self,
        image: np.ndarray,
        input_size: int | None = None,
        keep_aspect_ratio: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run full metric depth inference and return ``(depth_meters, depth_colormap)``."""
        depth_meters = self.predict_meters(
            image,
            input_size=input_size,
            keep_aspect_ratio=keep_aspect_ratio,
        )
        depth_colormap = build_depth_colormap(
            depth_meters=depth_meters,
            max_depth_meters=self.max_depth_meters,
        )
        return depth_meters, depth_colormap

    def __call__(
        self,
        image: np.ndarray,
        input_size: int | None = None,
        keep_aspect_ratio: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run full metric depth inference on an RGB image."""
        return self.predict(
            image,
            input_size=input_size,
            keep_aspect_ratio=keep_aspect_ratio,
        )


def depth_inference(
    input_tensor: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Run PyTorch depth estimation inference on a preprocessed NCHW tensor."""
    batch = input_tensor.to(device) if device is not None else input_tensor
    with torch.inference_mode():
        try:
            output = model(pixel_values=batch)
        except TypeError:
            output = model(batch)
        return output.predicted_depth if hasattr(output, "predicted_depth") else output
