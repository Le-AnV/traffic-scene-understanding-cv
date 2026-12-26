"""Unit tests for mask cleaning, object depth statistics, and single-pass fusion overlay."""

from __future__ import annotations

import numpy as np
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


class _DummyDepthModel(torch.nn.Module):
    """Minimal depth module returning a linear vertical inverse-depth gradient."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        gradient = torch.linspace(0.0, 1.0, steps=height, dtype=torch.float32)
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
    # Ensure input mask was not mutated in place
    assert mask[0, 3] == 255


def test_process_single_frame_preserves_sidewalk_and_no_double_blend() -> None:
    """process_single_frame keeps sidewalk color intact and blends the fusion overlay once."""
    height, width = 64, 64
    black_image = np.zeros((height, width, 3), dtype=np.uint8)
    sidewalk_id = CITYSCAPES_CLASS_NAMES.index("sidewalk")
    assert sidewalk_id == 1

    seg_model = _DummySegModel(target_class_id=sidewalk_id)
    depth_model = _DummyDepthModel()

    def identity_depth_transform(img: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()

    color_mask, depth_heatmap, fusion_overlay, object_distances = process_single_frame(
        image=black_image,
        seg_model=seg_model,
        depth_model=depth_model,
        depth_transform=identity_depth_transform,
        device=torch.device("cpu"),
    )

    assert object_distances == []
    assert depth_heatmap.shape == (height, width, 3)

    # Every pixel in color_mask must match the Cityscapes sidewalk RGB color
    sidewalk_rgb = CITYSCAPES_COLORS[sidewalk_id]
    assert np.all(color_mask == sidewalk_rgb)

    # Single-pass blend with default alpha=0.4 on a black image -> round(0.4 * sidewalk_rgb).
    # A double-blended overlay would drop brightness to ~0.2 * sidewalk_rgb.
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


def test_object_analysis_detects_motorcycle_bicycle_sorts_and_filters_ego() -> None:
    """analyze_class_depth_statistics detects motorcycles/bicycles, filters ego area, and sorts."""
    height, width = 200, 300
    mask = np.zeros((height, width), dtype=np.uint8)

    # Build a smooth normalized depth gradient across the image (0=near, 1=far)
    # so 25th percentile = 0.25 and 75th percentile = 0.75.
    depth = np.tile(np.linspace(0.0, 1.0, width, dtype=np.float32), (height, 1))

    car_id = CITYSCAPES_CLASS_NAMES.index("car")
    motorcycle_id = CITYSCAPES_CLASS_NAMES.index("motorcycle")
    bicycle_id = CITYSCAPES_CLASS_NAMES.index("bicycle")

    # Near motorcycle (x in 10..40 -> depth ~0.08, y in 40..70 -> above ego cutoff 170)
    mask[40:70, 10:40] = motorcycle_id  # area = 900
    # Medium bicycle (x in 135..165 -> depth ~0.50, y in 60..90)
    mask[60:90, 135:165] = bicycle_id  # area = 900
    # Far car (x in 250..280 -> depth ~0.88, y in 50..80)
    mask[50:80, 250:280] = car_id  # area = 900
    # Ego-vehicle hood car in bottom 15% (y in 175..198 -> centroid_y ~186 > 170) -> excluded
    mask[175:198, 120:180] = car_id  # area = 1380
    # Tiny noise car below MIN_COMPONENT_AREA (5x5 = 25 px) -> excluded
    mask[10:15, 100:105] = car_id

    results = analyze_class_depth_statistics(
        segmentation_mask=mask,
        depth_normalized=depth,
        ego_vehicle_bottom_ratio=0.85,
    )

    assert len(results) == 3
    assert [item.class_name for item in results] == ["motorcycle", "bicycle", "car"]
    assert [item.distance_label for item in results] == ["near", "medium", "far"]
    assert results[0].median_depth < results[1].median_depth < results[2].median_depth
    assert all(item.pixel_count == 900 for item in results)
    assert all(item.centroid_y <= height * 0.85 for item in results)


def test_schema_serialization_to_dict() -> None:
    """SceneObjectDistance and MediaPipelineResult serialize cleanly to JSON-ready dicts."""
    obj = SceneObjectDistance(
        class_name="bicycle",
        object_index=1,
        pixel_count=850,
        median_depth=0.22,
        mean_depth=0.24,
        distance_label="near",
        centroid_x=120.5,
        centroid_y=95.0,
        display_label="Bicycle #1 (Near)",
    )
    obj_dict = obj.to_dict()
    assert obj_dict == {
        "class_name": "bicycle",
        "object_index": 1,
        "pixel_count": 850,
        "median_depth": 0.22,
        "mean_depth": 0.24,
        "distance_label": "near",
        "centroid_x": 120.5,
        "centroid_y": 95.0,
        "display_label": "Bicycle #1 (Near)",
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
