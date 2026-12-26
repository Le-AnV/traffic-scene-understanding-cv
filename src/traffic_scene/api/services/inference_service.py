"""Service orchestration layer bridging FastAPI routes and the inference pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from traffic_scene.core.config import settings
from traffic_scene.inference.pipeline import run_scene_understanding_pipeline


class InferenceService:
    """Manages media inference execution and result lookup."""

    def __init__(self) -> None:
        self._results: dict[str, dict[str, Any]] = {}
        self._resolve_models()

    def process_media(self, media_path: str, media_type: str) -> dict[str, Any]:
        """Run scene understanding on an uploaded media file and return output URLs."""
        media_id = self._create_media_id(media_path)
        output_dir = settings.resolved_output_dir / media_id
        output_dir.mkdir(parents=True, exist_ok=True)

        run_scene_understanding_pipeline(
            input_path=media_path,
            output_dir=str(output_dir),
            segmentation_model_path=self.segmentation_model_path,
            depth_model_path=self.depth_model_path,
        )

        outputs_payload = self._collect_outputs(output_dir, media_type)
        payload: dict[str, Any] = {
            "media_id": media_id,
            "media_type": media_type,
            "input_url": self._to_public_url(media_path),
            "outputs": outputs_payload,
            "object_distances": [],
        }
        self._results[media_id] = payload
        return payload

    def get_result(self, media_id: str) -> dict[str, Any] | None:
        """Return cached inference payload for a media ID if present."""
        return self._results.get(media_id)

    def _resolve_models(self) -> None:
        self.segmentation_model_path = str(settings.resolved_seg_model_path)
        self.depth_model_path = str(settings.resolved_depth_model_path)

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
