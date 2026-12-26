"""Centralized application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: src/traffic_scene/core/config.py -> parents[3]
BASE_DIR = Path(__file__).resolve().parents[3]
PACKAGE_DIR = Path(__file__).resolve().parents[1]
WEB_DIR = PACKAGE_DIR / "web"

ALLOWED_MEDIA_EXTENSIONS: set[str] = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}
IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def resolve_project_path(value: str | Path, base_dir: Path = BASE_DIR) -> Path:
    """Resolve a path relative to the project root unless it is already absolute."""
    path = Path(value)
    if path.is_absolute():
        return path
    return base_dir / path


class Settings(BaseSettings):
    """Runtime settings for inference models, CPU tuning, and the web API."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Segmentation model settings
    seg_model_path: str = Field(
        default="checkpoints/best_segformer_b2_model.pth",
        validation_alias=AliasChoices("SEG_MODEL_PATH", "SEGMENTATION_MODEL_PATH"),
    )
    seg_onnx_path: str = Field(
        default="checkpoints/segformer_b2.onnx",
        validation_alias=AliasChoices("SEG_ONNX_PATH"),
    )
    seg_backend: Literal["auto", "onnx", "pytorch"] = Field(
        default="auto",
        validation_alias=AliasChoices("SEG_BACKEND"),
    )
    seg_input_height: int = Field(
        default=512,
        ge=32,
        validation_alias=AliasChoices("SEG_INPUT_HEIGHT"),
    )
    seg_input_width: int = Field(
        default=1024,
        ge=32,
        validation_alias=AliasChoices("SEG_INPUT_WIDTH"),
    )

    # Depth Anything V2 Metric Outdoor Small settings
    depth_model_id: str = Field(
        default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        validation_alias=AliasChoices("DEPTH_MODEL_ID"),
    )
    depth_onnx_path: str = Field(
        default="checkpoints/depth_anything_v2_metric_outdoor_small.onnx",
        validation_alias=AliasChoices("DEPTH_ONNX_PATH"),
    )
    depth_backend: Literal["auto", "onnx", "pytorch"] = Field(
        default="auto",
        validation_alias=AliasChoices("DEPTH_BACKEND"),
    )
    depth_input_size: int = Field(
        default=518,
        ge=140,
        validation_alias=AliasChoices("DEPTH_INPUT_SIZE"),
    )
    depth_near_max_meters: float = Field(
        default=10.0,
        gt=0.0,
        validation_alias=AliasChoices("DEPTH_NEAR_MAX_METERS"),
    )
    depth_medium_max_meters: float = Field(
        default=25.0,
        gt=0.0,
        validation_alias=AliasChoices("DEPTH_MEDIUM_MAX_METERS"),
    )
    depth_max_meters: float = Field(
        default=80.0,
        gt=0.0,
        validation_alias=AliasChoices("DEPTH_MAX_METERS"),
    )

    # Compute runtime settings
    inference_device: Literal["auto", "cpu", "cuda"] = Field(
        default="cpu",
        validation_alias=AliasChoices("INFERENCE_DEVICE"),
    )
    # 4 intra-op threads measured optimal on 8-core dual-CCX Ryzen 7 4700U (0 = auto-detect)
    cpu_num_threads: int = Field(
        default=4,
        ge=0,
        validation_alias=AliasChoices("CPU_NUM_THREADS"),
    )

    # Server settings
    host: str = Field(default="0.0.0.0", validation_alias=AliasChoices("HOST"))
    port: int = Field(default=8000, ge=1, le=65535, validation_alias=AliasChoices("PORT"))
    debug: bool = Field(default=False, validation_alias=AliasChoices("DEBUG"))
    local_only: bool = Field(default=True, validation_alias=AliasChoices("LOCAL_ONLY"))
    warmup_on_startup: bool = Field(
        default=False,
        validation_alias=AliasChoices("WARMUP_ON_STARTUP"),
    )

    # Storage paths
    upload_root: str = Field(default="storage", validation_alias=AliasChoices("UPLOAD_ROOT"))
    input_dir: str | None = Field(default=None, validation_alias=AliasChoices("INPUT_DIR"))
    output_dir: str = Field(default="outputs", validation_alias=AliasChoices("OUTPUT_DIR"))
    model_dir: str = Field(default="checkpoints", validation_alias=AliasChoices("MODEL_DIR"))

    @field_validator("depth_input_size")
    @classmethod
    def _validate_depth_input_size(cls, value: int) -> int:
        if value % 14 != 0:
            raise ValueError(
                f"DEPTH_INPUT_SIZE must be divisible by 14 for DINOv2 ViT-S/14, got {value}."
            )
        return value

    @property
    def seg_input_size(self) -> tuple[int, int]:
        """Return segmentation input resolution as (height, width)."""
        return (self.seg_input_height, self.seg_input_width)

    @property
    def resolved_upload_root(self) -> Path:
        """Return absolute path to the upload storage root."""
        return resolve_project_path(self.upload_root)

    @property
    def resolved_input_dir(self) -> Path:
        """Return absolute path to the uploaded input directory."""
        if self.input_dir:
            return resolve_project_path(self.input_dir)
        return self.resolved_upload_root / "input"

    @property
    def resolved_output_dir(self) -> Path:
        """Return absolute path to the inference output directory."""
        return resolve_project_path(self.output_dir)

    @property
    def resolved_model_dir(self) -> Path:
        """Return absolute path to the model checkpoints directory."""
        return resolve_project_path(self.model_dir)

    @property
    def resolved_seg_model_path(self) -> Path:
        """Return absolute path to the PyTorch segmentation checkpoint."""
        return resolve_project_path(self.seg_model_path)

    @property
    def resolved_seg_onnx_path(self) -> Path:
        """Return absolute path to the ONNX segmentation model."""
        return resolve_project_path(self.seg_onnx_path)

    @property
    def resolved_depth_onnx_path(self) -> Path:
        """Return absolute path to the ONNX depth estimation model."""
        return resolve_project_path(self.depth_onnx_path)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.resolved_input_dir,
            self.resolved_output_dir,
            self.resolved_model_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings instance."""
    return Settings()


settings = get_settings()


def ensure_directories() -> None:
    """Ensure required storage and checkpoint directories exist."""
    settings.ensure_directories()
