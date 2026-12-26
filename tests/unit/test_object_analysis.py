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
from traffic_scene.inference.pipeline.visualization import (
    build_fusion_overlay,
    compute_label_placements,
)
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


def _make_scene_object(
    class_name: str,
    object_index: int,
    median_depth: float,
    distance_label: str,
    centroid_x: float,
    centroid_y: float,
    pixel_count: int = 1200,
) -> SceneObjectDistance:
    """Create a deterministic SceneObjectDistance fixture for overlay layout tests."""
    return SceneObjectDistance(
        class_name=class_name,
        object_index=object_index,
        pixel_count=pixel_count,
        median_depth=median_depth,
        mean_depth=median_depth,
        distance_label=distance_label,
        distance_unit="meters",
        centroid_x=centroid_x,
        centroid_y=centroid_y,
        display_label=(
            f"{class_name.capitalize()} #{object_index} "
            f"({distance_label.capitalize()}, {median_depth:.1f}m)"
        ),
    )


def test_compute_label_placements_avoids_overlaps_for_crowded_centroids() -> None:
    """Crowded centroids resolve to pairwise non-overlapping boxes within frame bounds."""
    img_h, img_w = 1024, 2048
    objects = [
        _make_scene_object("car", 1, 22.3, "medium", 270.0, 470.0),
        _make_scene_object("rider", 1, 55.3, "far", 1100.0, 415.0),
        _make_scene_object("car", 2, 54.4, "far", 1140.0, 420.0),
        _make_scene_object("person", 1, 19.1, "medium", 1910.0, 445.0),
    ]

    placements = compute_label_placements(objects, img_w=img_w, img_h=img_h)
    assert len(placements) == 4

    for idx, p1 in enumerate(placements):
        assert 0 <= p1.box.x1 < p1.box.x2 <= img_w
        assert 0 <= p1.box.y1 < p1.box.y2 <= img_h
        for p2 in placements[idx + 1 :]:
            assert not p1.box.intersects(p2.box), (
                f"Label overlap between {p1.text!r} {p1.box} and {p2.text!r} {p2.box}"
            )


def test_compute_label_placements_clamps_edge_labels_with_margin() -> None:
    """Labels anchored near all four corners stay strictly inside the safe edge margin."""
    img_h, img_w = 1024, 2048
    objects = [
        _make_scene_object("car", 1, 8.0, "near", 5.0, 10.0),
        _make_scene_object("person", 1, 19.1, "medium", 2040.0, 440.0),
        _make_scene_object("bicycle", 1, 12.4, "medium", 10.0, 1018.0),
        _make_scene_object("truck", 1, 32.0, "far", 2042.0, 1015.0),
    ]

    placements = compute_label_placements(objects, img_w=img_w, img_h=img_h)
    assert len(placements) == 4

    for placed in placements:
        assert placed.box.x1 >= 6
        assert placed.box.x2 <= img_w - 6
        assert placed.box.y1 >= 6
        assert placed.box.y2 <= img_h - 6


def test_build_fusion_overlay_renders_colliding_objects_without_mutating_inputs() -> None:
    """Rendering colliding labels preserves input arrays and API display_label strings."""
    original = np.full((240, 480, 3), 60, dtype=np.uint8)
    color_mask = np.full((240, 480, 3), [30, 120, 200], dtype=np.uint8)
    original_snapshot = original.copy()
    mask_snapshot = color_mask.copy()

    objects = [
        _make_scene_object("car", 1, 9.2, "near", 240.0, 120.0),
        _make_scene_object("rider", 1, 18.4, "medium", 245.0, 122.0),
        _make_scene_object("person", 1, 29.7, "far", 250.0, 124.0),
    ]
    labels_before = [item.display_label for item in objects]

    annotated = build_fusion_overlay(
        original_image=original,
        segmentation_mask=color_mask,
        object_distances=objects,
        alpha=0.4,
    )
    unannotated = build_fusion_overlay(
        original_image=original,
        segmentation_mask=color_mask,
        object_distances=[],
        alpha=0.4,
    )

    assert annotated.shape == original.shape
    assert annotated.dtype == np.uint8
    assert np.array_equal(original, original_snapshot)
    assert np.array_equal(color_mask, mask_snapshot)
    assert [item.display_label for item in objects] == labels_before
    assert not np.array_equal(annotated, unannotated)
