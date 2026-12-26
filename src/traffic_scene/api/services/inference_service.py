"""Service orchestration layer bridging FastAPI routes and the singleton MediaProcessor."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any

from traffic_scene.api.schemas import ObjectDistanceResponse, PredictResponse
from traffic_scene.core.config import settings
from traffic_scene.inference.pipeline.media_processor import MediaProcessor


class InferenceService:
    """Manages singleton model inference execution and result lookup for the web API."""

    def __init__(self, processor: MediaProcessor | None = None) -> None:
        self._results: dict[str, dict[str, Any]] = {}
        self._results_lock = threading.Lock()
        self._resolve_models()
        self._processor: MediaProcessor = processor or self._build_default_processor()

    @property
    def processor(self) -> MediaProcessor:
        """Return the active singleton ``MediaProcessor`` instance."""
        return self._processor

    def set_processor(self, processor: MediaProcessor) -> None:
        """Replace the active processor instance (useful for dependency injection in tests)."""
        self._processor = processor

    def warmup(self) -> None:
        """Pre-load segmentation and metric depth models into memory."""
        self._processor.load_models()

    def process_media(self, media_path: str, media_type: str) -> dict[str, Any]:
        """Run scene understanding via the singleton processor and return serialized output."""
        path_obj = Path(media_path)
        if not path_obj.is_file():
            raise FileNotFoundError(f"Media file not found: {media_path}")

        media_id = self._create_media_id(media_path)
        output_dir = settings.resolved_output_dir / media_id
        output_dir.mkdir(parents=True, exist_ok=True)

        pipeline_result = self._processor.process_image(
            input_path=media_path,
            output_dir=str(output_dir),
        )

        outputs_payload = {
            name: self._to_public_url(output_path)
            for name, output_path in pipeline_result.output_paths.items()
        }
        if not outputs_payload:
            outputs_payload = self._collect_outputs(output_dir, media_type)

        object_distances = [
            ObjectDistanceResponse(**item.to_dict())
            for item in pipeline_result.object_distances
        ]

        response = PredictResponse(
            media_id=media_id,
            media_type=media_type,
            input_url=self._to_public_url(media_path),
            outputs=outputs_payload,
            object_distances=object_distances,
            latency_ms=round(pipeline_result.latency_ms, 2),
        )
        payload = response.model_dump()

        with self._results_lock:
            self._results[media_id] = payload
        return payload

    def get_result(self, media_id: str) -> dict[str, Any] | None:
        """Return cached inference payload for a media ID if present."""
        with self._results_lock:
            return self._results.get(media_id)

    def clear_results(self) -> None:
        """Clear in-memory cached API results."""
        with self._results_lock:
            self._results.clear()

    def _resolve_models(self) -> None:
        self.segmentation_model_path = str(settings.resolved_seg_model_path)
        self.segmentation_onnx_path = str(settings.resolved_seg_onnx_path)
        self.depth_model_id = settings.depth_model_id
        self.depth_onnx_path = str(settings.resolved_depth_onnx_path)

    def _build_default_processor(self) -> MediaProcessor:
        return MediaProcessor(
            segmentation_model_path=self.segmentation_model_path,
            depth_model_id=self.depth_model_id,
            segmentation_onnx_path=self.segmentation_onnx_path,
            segmentation_backend=settings.seg_backend,
            depth_onnx_path=self.depth_onnx_path,
            depth_backend=settings.depth_backend,
            depth_input_size=settings.depth_input_size,
        )

    def _create_media_id(self, media_path: str) -> str:
        return hashlib.md5(Path(media_path).read_bytes()).hexdigest()[:12]

    def _collect_outputs(self, output_dir: Path, media_type: str) -> dict[str, str]:
        del media_type
        outputs: dict[str, str] = {}
        for name in ("segmentation", "depth", "fusion"):
            matches = sorted(output_dir.glob(f"*_{name}.png"))
            if matches:
                outputs[name] = self._to_public_url(str(matches[0]))
        return outputs

    def _to_public_url(self, path: str) -> str:
        path_obj = Path(path)
        if not path_obj.is_absolute():
            return path

        input_dir = settings.resolved_input_dir
        if path_obj.is_relative_to(input_dir):
            return f"/uploads/{path_obj.relative_to(input_dir).as_posix()}"

        output_dir = settings.resolved_output_dir
        if path_obj.is_relative_to(output_dir):
            return f"/outputs/{path_obj.relative_to(output_dir).as_posix()}"

        return str(path_obj)


inference_service = InferenceService()
