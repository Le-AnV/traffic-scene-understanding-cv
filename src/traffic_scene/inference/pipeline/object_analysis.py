"""Object connected-component analysis and relative depth statistics."""

from __future__ import annotations

import cv2
import numpy as np

from traffic_scene.inference.pipeline.schemas import (
    IMPORTANT_CLASSES,
    MIN_COMPONENT_AREA,
    SceneObjectDistance,
)
from traffic_scene.inference.segmentation.config import CITYSCAPES_CLASS_NAMES


def analyze_class_depth_statistics(
    segmentation_mask: np.ndarray,
    depth_normalized: np.ndarray,
    ego_vehicle_bottom_ratio: float = 0.85,
    important_classes: set[str] | None = None,
    min_component_area: int = MIN_COMPONENT_AREA,
) -> list[SceneObjectDistance]:
    """Compute relative depth statistics for salient segmented traffic objects.

    Analyzes connected components for salient road-user classes (person, rider, car,
    truck, bus, motorcycle, bicycle), filters small noise components and lower-frame
    ego-vehicle hood artifacts, and sorts detections from closest to farthest.

    Args:
        segmentation_mask: Class-ID mask matching the depth map resolution.
        depth_normalized: Normalized depth map in [0, 1] (0=near, 1=far).
        ego_vehicle_bottom_ratio: Vertical ratio below which detections are excluded.
        important_classes: Optional override for the set of tracked class names.
        min_component_area: Minimum connected-component pixel count to retain.

    Returns:
        List of ``SceneObjectDistance`` entries sorted from closest to farthest.
    """
    if segmentation_mask.size == 0 or depth_normalized.size == 0:
        return []

    target_classes = IMPORTANT_CLASSES if important_classes is None else important_classes
    img_h, _ = segmentation_mask.shape[:2]
    ego_y_threshold = img_h * ego_vehicle_bottom_ratio
    near_threshold = float(np.percentile(depth_normalized, 25))
    far_threshold = float(np.percentile(depth_normalized, 75))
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
            class_depth_values = depth_normalized[component_mask]
            if class_depth_values.size == 0:
                continue

            median_depth = float(np.median(class_depth_values))
            mean_depth = float(np.mean(class_depth_values))

            if median_depth < near_threshold:
                distance_label = "near"
            elif median_depth < far_threshold:
                distance_label = "medium"
            else:
                distance_label = "far"

            class_object_counts[class_name] = class_object_counts.get(class_name, 0) + 1
            object_index = class_object_counts[class_name]
            display_label = (
                f"{class_name.capitalize()} #{object_index} ({distance_label.capitalize()})"
            )

            results.append(
                SceneObjectDistance(
                    class_name=class_name,
                    object_index=object_index,
                    pixel_count=pixel_count,
                    median_depth=median_depth,
                    mean_depth=mean_depth,
                    distance_label=distance_label,
                    centroid_x=centroid_x,
                    centroid_y=centroid_y,
                    display_label=display_label,
                )
            )

    results.sort(key=lambda item: item.median_depth)
    return results
