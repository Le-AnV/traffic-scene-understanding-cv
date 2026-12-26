"""FastAPI integration tests verifying singleton model loading and API contracts."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from traffic_scene.api.main import app
from traffic_scene.api.schemas import PredictResponse
from traffic_scene.api.services.inference_service import inference_service
from traffic_scene.core.config import settings
from traffic_scene.inference.pipeline import media_processor as media_processor_module
from traffic_scene.inference.pipeline.media_processor import MediaProcessor
from traffic_scene.inference.pipeline.runner import (
    clear_processor_cache,
    run_scene_understanding_pipeline,
)
from traffic_scene.inference.segmentation.config import CITYSCAPES_CLASS_NAMES


class _StubSegmentationModel(torch.nn.Module):
    """Deterministic stub model outputting a near bicycle and far car."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        logits = torch.full((batch, 19, height, width), -10.0, dtype=torch.float32)
        # Default background to road (0)
        logits[:, 0, :, :] = 1.0

        bicycle_id = CITYSCAPES_CLASS_NAMES.index("bicycle")
        car_id = CITYSCAPES_CLASS_NAMES.index("car")
        sidewalk_id = CITYSCAPES_CLASS_NAMES.index("sidewalk")

        # Sidewalk region (preserved)
        logits[:, sidewalk_id, 10:40, 10:60] = 5.0
        # Near bicycle on left half
        logits[:, bicycle_id, height // 4 : height // 2, 10 : width // 4] = 10.0
        # Far car on right half
        logits[:, car_id, height // 4 : height // 2, (3 * width) // 4 : width - 10] = 10.0
        return logits


class _StubDepthModel(torch.nn.Module):
    """Deterministic stub depth model with high inverse depth on left (near) and low on right (far)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        # MiDaS outputs inverse depth (higher = nearer); normalize_depth inverts to 0=near, 1=far.
        horizontal = torch.linspace(1.0, 0.0, steps=width, dtype=torch.float32)
        return horizontal.view(1, 1, width).expand(batch, height, width).clone()


def _make_png_bytes(width: int = 240, height: int = 160, color: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    """Create an in-memory PNG byte payload."""
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def isolated_api_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Isolate upload/output dirs and inject a spy-backed singleton MediaProcessor."""
    upload_dir = tmp_path / "uploads"
    output_dir = tmp_path / "outputs"
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "input_dir", str(upload_dir))
    monkeypatch.setattr(settings, "output_dir", str(output_dir))

    load_counts = {"seg": 0, "depth": 0}

    def fake_seg_predictor(**_kwargs: Any) -> torch.nn.Module:
        load_counts["seg"] += 1
        return _StubSegmentationModel()

    def fake_depth_loader(**_kwargs: Any) -> tuple[torch.nn.Module, Any]:
        load_counts["depth"] += 1

        def transform(img: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()

        return _StubDepthModel(), transform

    monkeypatch.setattr(media_processor_module, "SegmentationPredictor", fake_seg_predictor)
    monkeypatch.setattr(media_processor_module, "load_depth_model", fake_depth_loader)

    original_processor = inference_service.processor
    test_processor = MediaProcessor(
        segmentation_model_path="stub_seg.pth",
        depth_model_path="stub_depth.pt",
        device=torch.device("cpu"),
    )
    inference_service.set_processor(test_processor)
    inference_service.clear_results()
    clear_processor_cache()

    try:
        yield {
            "load_counts": load_counts,
            "processor": test_processor,
            "upload_dir": upload_dir,
            "output_dir": output_dir,
        }
    finally:
        inference_service.set_processor(original_processor)
        inference_service.clear_results()
        clear_processor_cache()


def test_health_and_frontend_landing_page() -> None:
    """GET /api/health and GET / return HTTP 200 with expected content."""
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}

        home_resp = client.get("/")
        assert home_resp.status_code == 200
        assert "Traffic Scene Understanding" in home_resp.text
        assert "object-distances-table" in home_resp.text


def test_predict_loads_models_once_and_returns_real_object_distances(
    isolated_api_env: dict[str, Any],
) -> None:
    """Models load exactly once across multiple /api/predict requests and return real objects."""
    load_counts = isolated_api_env["load_counts"]
    output_dir: Path = isolated_api_env["output_dir"]

    with TestClient(app) as client:
        media_ids: list[str] = []
        for idx, color in enumerate(((40, 80, 120), (50, 90, 130), (60, 100, 140))):
            img_bytes = _make_png_bytes(color=color)
            response = client.post(
                "/api/predict",
                files={"file": (f"scene_{idx}.png", img_bytes, "image/png")},
            )
            assert response.status_code == 200, response.text

            parsed = PredictResponse.model_validate(response.json())
            assert parsed.media_type == "image"
            assert parsed.latency_ms >= 0.0
            assert set(parsed.outputs.keys()) == {"segmentation", "depth", "fusion"}

            # Verify real object distances are returned and sorted closest-first
            assert len(parsed.object_distances) == 2
            assert [obj.class_name for obj in parsed.object_distances] == ["bicycle", "car"]
            assert parsed.object_distances[0].distance_label == "near"
            assert parsed.object_distances[1].distance_label == "far"
            assert parsed.object_distances[0].median_depth < parsed.object_distances[1].median_depth

            # Verify output PNG files were written to the isolated output directory
            result_dir = output_dir / parsed.media_id
            assert len(list(result_dir.glob("*.png"))) == 3
            media_ids.append(parsed.media_id)

        # Models MUST have loaded exactly ONCE across all 3 requests
        assert load_counts["seg"] == 1
        assert load_counts["depth"] == 1
        assert isolated_api_env["processor"].is_loaded

        # Verify GET /api/result/{media_id} returns the exact serialized payload
        lookup_resp = client.get(f"/api/result/{media_ids[0]}")
        assert lookup_resp.status_code == 200
        lookup_parsed = PredictResponse.model_validate(lookup_resp.json())
        assert lookup_parsed.media_id == media_ids[0]
        assert len(lookup_parsed.object_distances) == 2
        assert lookup_parsed.object_distances[0].class_name == "bicycle"

        missing_resp = client.get("/api/result/does-not-exist")
        assert missing_resp.status_code == 404


def test_predict_rejects_video_invalid_empty_and_corrupted_uploads(
    isolated_api_env: dict[str, Any],
) -> None:
    """Web API enforces image-only validation and rejects invalid uploads with HTTP 400."""
    load_counts = isolated_api_env["load_counts"]

    with TestClient(app) as client:
        invalid_cases = [
            ("clip.mp4", b"fake-mp4-bytes", "video/mp4"),
            ("readme.txt", b"plain text", "text/plain"),
            ("empty.png", b"", "image/png"),
            ("broken.jpg", b"not-a-jpeg-image", "image/jpeg"),
        ]
        for filename, content, content_type in invalid_cases:
            resp = client.post(
                "/api/predict",
                files={"file": (filename, content, content_type)},
            )
            assert resp.status_code == 400, f"Expected 400 for {filename}, got {resp.status_code}"

    # Invalid requests should never trigger model loading
    assert load_counts["seg"] == 0
    assert load_counts["depth"] == 0


def test_runner_reuses_cached_processor_across_invocations(
    isolated_api_env: dict[str, Any],
    tmp_path: Path,
) -> None:
    """run_scene_understanding_pipeline reuses one cached MediaProcessor and returns results."""
    load_counts = isolated_api_env["load_counts"]
    sample_image = tmp_path / "sample.png"
    sample_image.write_bytes(_make_png_bytes())

    out_1 = tmp_path / "run_1"
    out_2 = tmp_path / "run_2"

    res_1 = run_scene_understanding_pipeline(
        input_path=str(sample_image),
        output_dir=str(out_1),
        device=torch.device("cpu"),
        segmentation_model_path="cached_seg.pth",
        depth_model_path="cached_depth.pt",
    )
    res_2 = run_scene_understanding_pipeline(
        input_path=str(sample_image),
        output_dir=str(out_2),
        device=torch.device("cpu"),
        segmentation_model_path="cached_seg.pth",
        depth_model_path="cached_depth.pt",
    )

    assert load_counts["seg"] == 1
    assert load_counts["depth"] == 1
    assert len(res_1.object_distances) == 2
    assert len(res_2.object_distances) == 2
    assert set(res_1.output_paths.keys()) == {"segmentation", "depth", "fusion"}
