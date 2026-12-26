"""Unit tests for mask cleaning, metric object distance analysis, and single-pass fusion."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from traffic_scene.inference.pipeline.frame_processor import (
    clean_segmentation_mask,
    process_single_frame,
)
from traffic_scene.inference.pipeline.object_analysis import (
    analyze_class_depth_statistics,
)
from traffic_scene.inference.pipeline.schemas import (
    IMPORTANT_CLASSES,
    MediaPipelineResult,
    SceneObjectDistance,
)
from traffic_scene.inference.pipeline.visualization import build_fusion_overlay
from traffic_scene.inference.segmentation.config import (
    CITYSCAPES_CLASS_NAMES,
    CITYSCAPES_COLORS,
)


class _DummySegModel(torch.nn.Module):
    """Minimal segmentation module returning constant logits for a target class ID."""

    def __init__(self, target_class_id: int) -> None:
        super().__init__()
        self.target_class_id = target_class_id

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        logits = torch.full((batch, 19, height, width), -10.0, dtype=torch.float32)
        logits[:, self.target_class_id, :, :] = 10.0
        return logits


class _DummyMetricDepthModel(torch.nn.Module):
    """Minimal metric depth module returning a linear vertical gradient in meters."""

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = pixel_values.shape
        gradient = torch.linspace(4.0, 40.0, steps=height, dtype=torch.float32)
        return gradient.view(1, height, 1).expand(batch, height, width).clone()


def test_clean_segmentation_mask_preserves_sidewalk_and_clears_ignore() -> None:
    """clean_segmentation_mask preserves class ID 1 (sidewalk) and remaps 255 to 0."""
    mask = np.array([[0, 1, 13, 255], [1, 17, 18, 255]], dtype=np.uint8)
    cleaned = clean_segmentation_mask(mask)

    assert int((cleaned == 1).sum()) == 2
    assert int((cleaned == 255).sum()) == 0
    assert cleaned[0, 1] == 1
    assert cleaned[1, 0] == 1
    assert cleaned[0, 3] == 0
    assert mask[0, 3] == 255


def test_process_single_frame_preserves_sidewalk_and_no_double_blend() -> None:
    """process_single_frame keeps sidewalk color intact and blends the fusion overlay once."""
    height, width = 64, 64
    black_image = np.zeros((height, width, 3), dtype=np.uint8)
    sidewalk_id = CITYSCAPES_CLASS_NAMES.index("sidewalk")
    assert sidewalk_id == 1

    seg_model = _DummySegModel(target_class_id=sidewalk_id)
    depth_model = _DummyMetricDepthModel()

    color_mask, depth_heatmap, fusion_overlay, object_distances = process_single_frame(
        image=black_image,
        seg_model=seg_model,
        depth_model=depth_model,
        device=torch.device("cpu"),
    )

    assert object_distances == []
    assert depth_heatmap.shape == (height, width, 3)

    sidewalk_rgb = CITYSCAPES_COLORS[sidewalk_id]
    assert np.all(color_mask == sidewalk_rgb)

    expected_single_pass = np.round(0.4 * sidewalk_rgb.astype(np.float32)).astype(np.uint8)
    assert np.allclose(fusion_overlay, expected_single_pass, atol=1)


def test_build_fusion_overlay_single_pass_blending() -> None:
    """build_fusion_overlay applies a single alpha blend with the exact requested opacity."""
    original = np.zeros((40, 40, 3), dtype=np.uint8)
    color_mask = np.full((40, 40, 3), [200, 100, 50], dtype=np.uint8)

    blended = build_fusion_overlay(
        original_image=original,
        segmentation_mask=color_mask,
        object_distances=[],
        alpha=0.4,
    )

    expected = np.array([80, 40, 20], dtype=np.uint8)
    assert np.allclose(blended, expected, atol=1)


def test_important_classes_include_motorcycle_and_bicycle() -> None:
    """IMPORTANT_CLASSES tracks two-wheelers alongside pedestrians and four-wheel vehicles."""
    expected = {"person", "rider", "car", "truck", "bus", "motorcycle", "bicycle"}
    assert expected == IMPORTANT_CLASSES


def test_object_analysis_detects_motorcycle_bicycle_metric_thresholds_and_ego_filter() -> None:
    """analyze_class_depth_statistics classifies objects in meters, filters ego area, and sorts."""
    height, width = 200, 300
    mask = np.zeros((height, width), dtype=np.uint8)

    # Metric depth map in meters: 5.0m (near), 16.5m (medium), 34.0m (far)
    depth_meters = np.full((height, width), 20.0, dtype=np.float32)

    car_id = CITYSCAPES_CLASS_NAMES.index("car")
    motorcycle_id = CITYSCAPES_CLASS_NAMES.index("motorcycle")
    bicycle_id = CITYSCAPES_CLASS_NAMES.index("bicycle")

    # Near motorcycle: 6.2m (< 10m), above ego cutoff (y <= 170)
    mask[40:70, 10:40] = motorcycle_id
    depth_meters[40:70, 10:40] = 6.2

    # Medium bicycle: 16.5m (10m..25m)
    mask[60:90, 135:165] = bicycle_id
    depth_meters[60:90, 135:165] = 16.5

    # Far car: 34.0m (>= 25m)
    mask[50:80, 250:280] = car_id
    depth_meters[50:80, 250:280] = 34.0

    # Ego-vehicle hood car in bottom 15% (centroid_y ~ 186 > 170) -> excluded
    mask[175:198, 120:180] = car_id
    depth_meters[175:198, 120:180] = 2.0

    # Tiny noise car below MIN_COMPONENT_AREA (25 px) -> excluded
    mask[10:15, 100:105] = car_id
    depth_meters[10:15, 100:105] = 4.0

    results = analyze_class_depth_statistics(
        segmentation_mask=mask,
        depth_meters=depth_meters,
        ego_vehicle_bottom_ratio=0.85,
    )

    assert len(results) == 3
    assert [item.class_name for item in results] == ["motorcycle", "bicycle", "car"]
    assert [item.distance_label for item in results] == ["near", "medium", "far"]
    assert all(item.distance_unit == "meters" for item in results)
    assert results[0].median_depth == pytest.approx(6.2, abs=1e-4)
    assert results[1].median_depth == pytest.approx(16.5, abs=1e-4)
    assert results[2].median_depth == pytest.approx(34.0, abs=1e-4)
    assert results[0].display_label == "Motorcycle #1 (Near, 6.2m)"
    assert results[1].display_label == "Bicycle #1 (Medium, 16.5m)"
    assert results[2].display_label == "Car #1 (Far, 34.0m)"
    assert all(item.pixel_count == 900 for item in results)
    assert all(item.centroid_y <= height * 0.85 for item in results)


def test_schema_serialization_to_dict() -> None:
    """SceneObjectDistance and MediaPipelineResult serialize cleanly with meter units."""
    obj = SceneObjectDistance(
        class_name="bicycle",
        object_index=1,
        pixel_count=850,
        median_depth=7.2,
        mean_depth=7.5,
        distance_label="near",
        distance_unit="meters",
        centroid_x=120.5,
        centroid_y=95.0,
        display_label="Bicycle #1 (Near, 7.2m)",
    )
    obj_dict = obj.to_dict()
    assert obj_dict == {
        "class_name": "bicycle",
        "object_index": 1,
        "pixel_count": 850,
        "median_depth": 7.2,
        "mean_depth": 7.5,
        "distance_label": "near",
        "distance_unit": "meters",
        "centroid_x": 120.5,
        "centroid_y": 95.0,
        "display_label": "Bicycle #1 (Near, 7.2m)",
    }

    media_result = MediaPipelineResult(
        media_type="image",
        output_paths={"fusion": "/tmp/a_fusion.png"},
        object_distances=[obj],
        latency_ms=42.5,
    )
    payload = media_result.to_dict()
    assert payload["media_type"] == "image"
    assert payload["latency_ms"] == 42.5
    assert payload["object_distances"] == [obj_dict]
