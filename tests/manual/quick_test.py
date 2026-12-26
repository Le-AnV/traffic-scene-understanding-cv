#!/usr/bin/env python3
"""Quick sanity check script verifying core imports and process memory monitoring."""

from __future__ import annotations

import sys

import psutil

from traffic_scene.core.config import IMAGE_EXTENSIONS, settings


def check_basic_functionality() -> bool:
    """Verify core configuration imports and psutil memory reporting."""
    print("Testing basic functionality (no model loading)")
    print(f"  IMAGE_EXTENSIONS: {sorted(IMAGE_EXTENSIONS)}")
    print(f"  LOCAL_ONLY: {settings.local_only}")

    memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
    print(f"  Current process RSS: {memory_mb:.2f} MB")
    return True


def main() -> int:
    """CLI entry point for quick verification."""
    return 0 if check_basic_functionality() else 1


if __name__ == "__main__":
    sys.exit(main())
