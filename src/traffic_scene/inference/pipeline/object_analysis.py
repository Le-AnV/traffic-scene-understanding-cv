"""Object connected-component analysis and metric distance statistics in meters."""

from __future__ import annotations

import cv2
import numpy as np

from traffic_scene.core.config import settings
from traffic_scene.inference.pipeline.schemas import (
    IMPORTANT_CLASSES,
    MIN_COMPONENT_AREA,
    SceneObjectDistance,
)
from traffic_scene.inference.segmentation.config import CITYSCAPES_CLASS_NAMES


def classify_metric_distance(
    distance_meters: float,
    near_max_meters: float | None = None,
    medium_max_meters: float | None = None,
) -> str:
    """Classify a physical distance in meters into ``near``, ``medium``, or ``far``."""
    near_limit = (
        settings.depth_near_max_meters if near_max_meters is None else float(near_max_meters)
    )
    medium_limit = (
        settings.depth_medium_max_meters
        if medium_max_meters is None
        else float(medium_max_meters)
    )

    if distance_meters < near_limit:
        return "near"
    if distance_meters < medium_limit:
        return "medium"
    return "far"


def analyze_class_depth_statistics(
    segmentation_mask: np.ndarray,
    depth_meters: np.ndarray,
    ego_vehicle_bottom_ratio: float = 0.85,
    important_classes: set[str] | None = None,
    min_component_area: int = MIN_COMPONENT_AREA,
    near_max_meters: float | None = None,
    medium_max_meters: float | None = None,
) -> list[SceneObjectDistance]:
    """Compute metric distance statistics (in meters) for salient segmented traffic objects.

    Analyzes connected components for salient road-user classes (person, rider, car,
    truck, bus, motorcycle, bicycle), filters small noise components and lower-frame
    ego-vehicle hood artifacts, classifies proximity using physical meter thresholds
    (``< 10m`` near, ``10m..25m`` medium, ``>= 25m`` far), and sorts closest-first.

    Args:
        segmentation_mask: Class-ID mask matching the depth map resolution.
        depth_meters: Metric depth map in meters (smaller values are closer).
        ego_vehicle_bottom_ratio: Vertical ratio below which detections are excluded.
        important_classes: Optional override for the set of tracked class names.
        min_component_area: Minimum connected-component pixel count to retain.
        near_max_meters: Upper bound in meters for ``"near"`` classification.
        medium_max_meters: Upper bound in meters for ``"medium"`` classification.

    Returns:
        List of ``SceneObjectDistance`` entries in meters sorted from closest to farthest.
    """
    if segmentation_mask.size == 0 or depth_meters.size == 0:
        return []

    target_classes = IMPORTANT_CLASSES if important_classes is None else important_classes
    img_h, _ = segmentation_mask.shape[:2]
    ego_y_threshold = img_h * ego_vehicle_bottom_ratio

    results: list[SceneObjectDistance] = []
    class_object_counts: dict[str, int] = {}

    for class_id, class_name in enumerate(CITYSCAPES_CLASS_NAMES):
        if class_name not in target_classes or class_id == 255:
            continue

        class_mask = (segmentation_mask == class_id).astype(np.uint8)
        if int(class_mask.sum()) == 0:
            continue

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            class_mask,
            connectivity=8,
        )

        for component_id in range(1, num_labels):
            pixel_count = int(stats[component_id, cv2.CC_STAT_AREA])
            if pixel_count < min_component_area:
                continue

            centroid_x = float(centroids[component_id][0])
            centroid_y = float(centroids[component_id][1])

            if centroid_y > ego_y_threshold:
                continue

            component_mask = labels == component_id
            class_depth_values = depth_meters[component_mask]
            if class_depth_values.size == 0:
                continue

            median_depth = float(np.median(class_depth_values))
            mean_depth = float(np.mean(class_depth_values))
            distance_label = classify_metric_distance(
                distance_meters=median_depth,
                near_max_meters=near_max_meters,
                medium_max_meters=medium_max_meters,
            )

            class_object_counts[class_name] = class_object_counts.get(class_name, 0) + 1
            object_index = class_object_counts[class_name]
            display_label = (
                f"{class_name.capitalize()} #{object_index} "
                f"({distance_label.capitalize()}, {median_depth:.1f}m)"
            )

            results.append(
                SceneObjectDistance(
                    class_name=class_name,
                    object_index=object_index,
                    pixel_count=pixel_count,
                    median_depth=median_depth,
                    mean_depth=mean_depth,
                    distance_label=distance_label,
                    distance_unit="meters",
                    centroid_x=centroid_x,
                    centroid_y=centroid_y,
                    display_label=display_label,
                )
            )

    results.sort(key=lambda item: item.median_depth)
    return results
