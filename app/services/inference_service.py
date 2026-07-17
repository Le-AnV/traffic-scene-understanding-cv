from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from app.config import DEPTH_MODEL_PATH, INPUT_DIR, OUTPUT_DIR, SEGMENTATION_MODEL_PATH
from inference.pipeline import run_scene_understanding_pipeline


class InferenceService:
    def __init__(self) -> None:
        self._results: dict[str, dict[str, Any]] = {}
        self._resolve_models()

    def process_media(self, media_path: str, media_type: str) -> dict[str, Any]:
        media_id = self._create_media_id(media_path)
        output_dir = OUTPUT_DIR / media_id
        output_dir.mkdir(parents=True, exist_ok=True)

        run_scene_understanding_pipeline(
            input_path=media_path,
            output_dir=str(output_dir),
            segmentation_model_path=self.segmentation_model_path,
            depth_model_path=self.depth_model_path,
        )

        outputs_payload = self._collect_outputs(output_dir, media_type)
        payload = {
            "media_id": media_id,
            "media_type": media_type,
            "input_url": self._to_public_url(media_path),
            "outputs": outputs_payload,
            "object_distances": [],
        }
        self._results[media_id] = payload
        return payload

    def get_result(self, media_id: str) -> dict[str, Any] | None:
        return self._results.get(media_id)

    def _resolve_models(self) -> None:
        self.segmentation_model_path = SEGMENTATION_MODEL_PATH
        self.depth_model_path = DEPTH_MODEL_PATH

    def _create_media_id(self, media_path: str) -> str:
        file_hash = hashlib.md5(Path(media_path).read_bytes()).hexdigest()[:12]
        return file_hash

    def _collect_outputs(self, output_dir: Path, media_type: str) -> dict[str, str]:
        outputs: dict[str, str] = {}
        
        # Only handle image outputs
        for name in ("segmentation", "depth", "fusion"):
            matches = sorted(output_dir.glob(f"*_{name}.png"))
            if matches:
                outputs[name] = self._to_public_url(str(matches[0]))
        return outputs

    def _to_public_url(self, path: str) -> str:
        path_obj = Path(path)
        if not path_obj.is_absolute():
            return path

        if path_obj.is_relative_to(INPUT_DIR):
            relative_path = path_obj.relative_to(INPUT_DIR)
            return f"/uploads/{relative_path.as_posix()}"

        if path_obj.is_relative_to(OUTPUT_DIR):
            relative_path = path_obj.relative_to(OUTPUT_DIR)
            return f"/outputs/{relative_path.as_posix()}"

        return str(path_obj)


inference_service = InferenceService()
