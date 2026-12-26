"""Pydantic response schemas for the Traffic Scene Understanding FastAPI service."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response schema for the ``/api/health`` endpoint."""

    status: str = Field(default="ok", description="Service liveness status.")


class ObjectDistanceResponse(BaseModel):
    """Serialized object-level metric distance statistics for a detected traffic object."""

    class_name: str
    object_index: int
    pixel_count: int
    median_depth: float
    mean_depth: float
    distance_label: str
    distance_unit: str = Field(default="meters")
    centroid_x: float
    centroid_y: float
    display_label: str


class PredictResponse(BaseModel):
    """Response schema for ``/api/predict`` and ``/api/result/{media_id}``."""

    media_id: str
    media_type: str
    input_url: str
    outputs: dict[str, str]
    object_distances: list[ObjectDistanceResponse] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
