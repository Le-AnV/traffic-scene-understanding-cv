from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from app.config import (
    DEPTH_MODEL_PATH,
    INPUT_DIR,
    OUTPUT_DIR,
    SEGMENTATION_MODEL_PATH,
    S3_MODEL_FILES,
)
from app.services.s3_service import s3_service
from inference.pipeline import run_scene_understanding_pipeline


class InferenceService:
    def __init__(self) -> None:
        self._results: dict[str, dict[str, Any]] = {}
        self._resolve_models()

    def process_image(self, image_path: str) -> dict[str, Any]:
        image_id = self._create_image_id(image_path)
        output_dir = OUTPUT_DIR / image_id
        output_dir.mkdir(parents=True, exist_ok=True)

        result = run_scene_understanding_pipeline(
            image_path=image_path,
            output_dir=str(output_dir),
            segmentation_model_path=self.segmentation_model_path,
            depth_model_path=self.depth_model_path,
        )

        image_url = self._to_public_url(image_path)
        input_s3_key = s3_service.resolve_input_key(
            f"{image_id}{Path(image_path).suffix.lower()}"
        )
        if s3_service.is_available():
            try:
                s3_service.upload_file(image_path, input_s3_key)
                image_url = s3_service.generate_presigned_url(input_s3_key)
            except Exception:
                image_url = self._to_public_url(image_path)

        outputs_payload = {}
        for name, path in result.outputs.items():
            if s3_service.is_available():
                try:
                    output_key = s3_service.resolve_output_key(
                        f"{image_id}/{Path(path).name}"
                    )
                    s3_service.upload_file(path, output_key)
                    outputs_payload[name] = s3_service.generate_presigned_url(
                        output_key
                    )
                except Exception:
                    outputs_payload[name] = self._to_public_url(path)
            else:
                outputs_payload[name] = self._to_public_url(path)

        payload = {
            "image_id": image_id,
            "image_url": image_url,
            "outputs": outputs_payload,
            "object_distances": [
                {
                    "class_name": item.class_name,
                    "display_label": item.display_label,
                    "distance_label": item.distance_label,
                    "median_depth": item.median_depth,
                    "mean_depth": item.mean_depth,
                    "pixel_count": item.pixel_count,
                    "centroid_x": item.centroid_x,
                    "centroid_y": item.centroid_y,
                }
                for item in result.object_distances
            ],
        }
        self._results[image_id] = payload
        return payload

    def get_result(self, image_id: str) -> dict[str, Any] | None:
        return self._results.get(image_id)

    def _resolve_models(self) -> None:
        self.segmentation_model_path = SEGMENTATION_MODEL_PATH
        self.depth_model_path = DEPTH_MODEL_PATH

        if s3_service.is_available():
            for model_name, filename in S3_MODEL_FILES.items():
                target_path = (
                    Path(self.segmentation_model_path)
                    if model_name == "segmentation"
                    else Path(self.depth_model_path)
                )
                if target_path.exists():
                    continue
                try:
                    downloaded_path = s3_service.download_file(
                        s3_service.resolve_model_key(filename),
                        str(Path(OUTPUT_DIR) / filename),
                    )
                    if model_name == "segmentation":
                        self.segmentation_model_path = downloaded_path
                    else:
                        self.depth_model_path = downloaded_path
                except Exception:
                    if model_name == "segmentation":
                        self.segmentation_model_path = SEGMENTATION_MODEL_PATH
                    else:
                        self.depth_model_path = DEPTH_MODEL_PATH

    def _create_image_id(self, image_path: str) -> str:
        file_hash = hashlib.md5(Path(image_path).read_bytes()).hexdigest()[:12]
        return file_hash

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
