"""Object analysis and distance estimation utilities."""

import cv2
import numpy as np

from inference.segmentation.config import CITY_SCAPES_CLASS_NAMES
from .data_structures import IMPORTANT_CLASSES, MIN_COMPONENT_AREA, SceneObjectDistance


def analyze_class_depth_statistics(
    segmentation_mask: np.ndarray,
    depth_normalized: np.ndarray,
    ego_vehicle_bottom_ratio: float = 0.85,
) -> list[SceneObjectDistance]:
    """
    Analyze depth statistics for each detected object class.
    
    Args:
        segmentation_mask: Segmentation mask with class IDs
        depth_normalized: Normalized depth map
        ego_vehicle_bottom_ratio: Ratio to exclude ego vehicle area
        
    Returns:
        List of SceneObjectDistance objects with analysis results
    """
    img_h, img_w = segmentation_mask.shape[:2]
    ego_y_threshold = img_h * ego_vehicle_bottom_ratio
    near_threshold = float(np.percentile(depth_normalized, 25))
    far_threshold = float(np.percentile(depth_normalized, 75))
    results: list[SceneObjectDistance] = []
    class_object_counts: dict[str, int] = {}

    for class_id, class_name in enumerate(CITY_SCAPES_CLASS_NAMES):
        if class_name not in IMPORTANT_CLASSES or class_id == 255:
            continue
            
        class_mask = (segmentation_mask == class_id).astype(np.uint8)
        if int(class_mask.sum()) == 0:
            continue
            
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            class_mask, connectivity=8
        )
        
        for component_id in range(1, num_labels):
            pixel_count = int(stats[component_id, cv2.CC_STAT_AREA])
            if pixel_count < MIN_COMPONENT_AREA:
                continue
                
            centroid_x = float(centroids[component_id][0])
            centroid_y = float(centroids[component_id][1])
            
            # Skip objects in ego vehicle area
            if centroid_y > ego_y_threshold:
                continue
                
            component_mask = labels == component_id
            class_depth_values = depth_normalized[component_mask]
            
            if class_depth_values.size == 0:
                continue
                
            median_depth = float(np.median(class_depth_values))
            mean_depth = float(np.mean(class_depth_values))
            
            # Determine distance label
            if median_depth < near_threshold:
                distance_label = "near"
            elif median_depth < far_threshold:
                distance_label = "medium"
            else:
                distance_label = "far"
                
            # Create unique object index for each class
            class_object_counts[class_name] = class_object_counts.get(class_name, 0) + 1
            object_index = class_object_counts[class_name]
            
            display_label = f"{class_name.capitalize()} #{object_index} ({distance_label.capitalize()})"
            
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
    
    # Sort by depth (closest first)
    results.sort(key=lambda x: x.median_depth)
    return results