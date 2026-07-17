"""Data structures and constants for the traffic scene understanding pipeline."""

from __future__ import annotations

from dataclasses import dataclass

# Constants
IMPORTANT_CLASSES = {"person", "rider", "car", "truck", "bus"}
MIN_COMPONENT_AREA = 200


@dataclass(slots=True)
class SceneObjectDistance:
    """Data structure for storing object distance analysis results."""
    class_name: str
    object_index: int
    pixel_count: int
    median_depth: float
    mean_depth: float
    distance_label: str
    centroid_x: float
    centroid_y: float
    display_label: str