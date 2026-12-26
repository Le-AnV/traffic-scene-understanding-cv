"""Core configuration and runtime utilities for Traffic Scene Understanding."""

from traffic_scene.core.config import (
    ALLOWED_MEDIA_EXTENSIONS,
    BASE_DIR,
    IMAGE_EXTENSIONS,
    PACKAGE_DIR,
    WEB_DIR,
    Settings,
    ensure_directories,
    get_settings,
    settings,
)
from traffic_scene.core.runtime import (
    build_ort_session_options,
    configure_cpu_runtime,
    resolve_cpu_threads,
    resolve_device,
)

__all__ = [
    "ALLOWED_MEDIA_EXTENSIONS",
    "BASE_DIR",
    "IMAGE_EXTENSIONS",
    "PACKAGE_DIR",
    "WEB_DIR",
    "Settings",
    "build_ort_session_options",
    "configure_cpu_runtime",
    "ensure_directories",
    "get_settings",
    "resolve_cpu_threads",
    "resolve_device",
    "settings",
]
