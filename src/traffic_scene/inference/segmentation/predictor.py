"""Unified semantic segmentation predictor supporting PyTorch and ONNX Runtime CPU."""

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
from traffic_scene.inference.segmentation.loader import load_segmentation_model
from traffic_scene.inference.segmentation.postprocess import (
    SegmentationResult,
    postprocess_segmentation,
)
from traffic_scene.inference.segmentation.preprocess import (
    preprocess_segmentation_numpy,
)

logger = logging.getLogger(__name__)

BackendName = Literal["auto", "onnx", "pytorch"]
ResolvedBackend = Literal["onnx", "pytorch"]


def resolve_segmentation_backend(
    backend: BackendName,
    onnx_path: Path,
    device: torch.device,
) -> ResolvedBackend:
    """Select the concrete segmentation backend from policy, device, and file availability."""
    normalized = backend.lower()
    if normalized == "onnx":
        if not onnx_path.is_file():
            raise FileNotFoundError(
                f"ONNX backend requested, but model file does not exist: {onnx_path}"
            )
        return "onnx"
    if normalized == "pytorch":
        return "pytorch"
    if normalized == "auto":
        if device.type == "cpu" and onnx_path.is_file():
            return "onnx"
        return "pytorch"
    raise ValueError(f"Unsupported segmentation backend: {backend!r}")


class SegmentationPredictor:
    """High-level semantic segmentation predictor with PyTorch and ONNX Runtime backends.

    When ``backend="auto"`` on CPU, prefers the exported ONNX graph via ONNX Runtime
    with ``CPUExecutionProvider`` and full graph optimizations (``ORT_ENABLE_ALL``)
    when present, and transparently falls back to PyTorch otherwise.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        onnx_path: str | Path | None = None,
        backend: BackendName | None = None,
        device: str | torch.device | None = None,
        input_size: tuple[int, int] | None = None,
        num_threads: int | None = None,
        use_amp: bool = True,
    ) -> None:
        self.device = resolve_device(device)
        self.input_size = input_size or settings.seg_input_size
        self.num_threads = resolve_cpu_threads(num_threads)
        self.use_amp = use_amp and self.device.type == "cuda"

        self.model_path = (
            resolve_project_path(model_path)
            if model_path is not None
            else settings.resolved_seg_model_path
        )
        self.onnx_path = (
            resolve_project_path(onnx_path)
            if onnx_path is not None
            else settings.resolved_seg_onnx_path
        )

        requested_backend: BackendName = backend or settings.seg_backend
        self.backend: ResolvedBackend = resolve_segmentation_backend(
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
                "Initialized ONNX Runtime segmentation session from %s (threads=%d)",
                self.onnx_path,
                self.num_threads,
            )
        else:
            self._model = load_segmentation_model(
                model_path=self.model_path,
                device=self.device,
            )

    def predict_logits(
        self,
        image: np.ndarray,
        input_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Run forward inference and return raw class logits with shape (1, C, H_m, W_m)."""
        target_size = input_size or self.input_size
        nchw = preprocess_segmentation_numpy(image, image_size=target_size)

        if self.backend == "onnx":
            assert self._session is not None
            assert self._ort_input_name is not None
            assert self._ort_output_name is not None
            outputs = self._session.run(
                [self._ort_output_name],
                {self._ort_input_name: nchw},
            )
            return np.asarray(outputs[0], dtype=np.float32)

        assert self._model is not None
        input_tensor = torch.from_numpy(nchw).to(self.device)
        with torch.inference_mode():
            if self.use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    logits = self._model(input_tensor)
            else:
                logits = self._model(input_tensor)
            return logits.float().cpu().numpy()

    def predict_mask(
        self,
        image: np.ndarray,
        input_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Predict a 2D class-ID segmentation mask at model resolution (H_m, W_m)."""
        logits = self.predict_logits(image, input_size=input_size)
        return np.argmax(logits, axis=1)[0].astype(np.uint8)

    def predict(
        self,
        image: np.ndarray,
        input_size: tuple[int, int] | None = None,
    ) -> SegmentationResult:
        """Run full segmentation inference and return resized mask, color mask, and overlay."""
        mask = self.predict_mask(image, input_size=input_size)
        return postprocess_segmentation(mask=mask, original_image=image)

    def __call__(
        self,
        image: np.ndarray,
        input_size: tuple[int, int] | None = None,
    ) -> SegmentationResult:
        """Run full segmentation inference on an RGB image."""
        return self.predict(image, input_size=input_size)


def segmentation_inference(
    input_tensor: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device | None = None,
    use_amp: bool = False,
) -> np.ndarray:
    """Run PyTorch semantic segmentation inference on a preprocessed CHW tensor.

    Args:
        input_tensor: Preprocessed CHW float32 input tensor.
        model: Loaded PyTorch segmentation model.
        device: Optional target inference device.
        use_amp: Enable CUDA FP16 autocast when running on a CUDA device.

    Returns:
        Predicted segmentation mask with shape (H_model, W_model).
    """
    batch = input_tensor.unsqueeze(0)
    if device is not None:
        batch = batch.to(device)

    with torch.inference_mode():
        if use_amp and batch.device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                prediction = model(batch)
        else:
            prediction = model(batch)
        mask = prediction.argmax(dim=1).squeeze(0).cpu().numpy()

    return mask
