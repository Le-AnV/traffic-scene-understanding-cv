"""Data structures and constants for the traffic scene understanding pipeline."""

from __future__ import annotations

from dataclasses import dataclass

IMPORTANT_CLASSES: set[str] = {"person", "rider", "car", "truck", "bus"}
MIN_COMPONENT_AREA = 200


@dataclass(slots=True)
class SceneObjectDistance:
    """Data structure storing object-level depth statistics and overlay metadata."""

    class_name: str
    object_index: int
    pixel_count: int
    median_depth: float
    mean_depth: float
    distance_label: str
    centroid_x: float
    centroid_y: float
    display_label: str
