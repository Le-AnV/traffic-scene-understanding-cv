"""Data structures and constants for the traffic scene understanding pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

IMPORTANT_CLASSES: set[str] = {
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
}
MIN_COMPONENT_AREA = 200


@dataclass(slots=True)
class SceneObjectDistance:
    """Data structure storing metric object-level distance statistics and overlay metadata."""

    class_name: str
    object_index: int
    pixel_count: int
    median_depth: float
    mean_depth: float
    distance_label: str
    centroid_x: float
    centroid_y: float
    display_label: str
    distance_unit: str = "meters"

    def to_dict(self) -> dict[str, Any]:
        """Serialize object distance metadata to a JSON-compatible dictionary."""
        return {
            "class_name": self.class_name,
            "object_index": int(self.object_index),
            "pixel_count": int(self.pixel_count),
            "median_depth": float(self.median_depth),
            "mean_depth": float(self.mean_depth),
            "distance_label": self.distance_label,
            "distance_unit": self.distance_unit,
            "centroid_x": float(self.centroid_x),
            "centroid_y": float(self.centroid_y),
            "display_label": self.display_label,
        }


@dataclass(slots=True)
class FramePipelineResult:
    """Typed output bundle returned after running inference on a single frame."""

    segmentation_color_mask: np.ndarray
    depth_heatmap: np.ndarray
    fusion_overlay: np.ndarray
    object_distances: list[SceneObjectDistance] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass(slots=True)
class MediaPipelineResult:
    """Typed output bundle returned after processing an image or video file."""

    media_type: str
    output_paths: dict[str, str]
    object_distances: list[SceneObjectDistance] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize media pipeline results to a JSON-compatible dictionary."""
        return {
            "media_type": self.media_type,
            "output_paths": dict(self.output_paths),
            "object_distances": [item.to_dict() for item in self.object_distances],
            "latency_ms": float(self.latency_ms),
        }
