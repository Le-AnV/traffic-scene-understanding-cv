"""Manual latency benchmark script for end-to-end scene understanding."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from traffic_scene.api.services.inference_service import inference_service


def measure_e2e_latency(test_image_path: str) -> float:
    """Measure total end-to-end inference latency in seconds."""
    start_time = time.perf_counter()
    result = inference_service.process_media(test_image_path, "image")
    latency = time.perf_counter() - start_time

    assert result is not None
    assert result["media_type"] == "image"
    assert len(result["outputs"]) == 3
    return latency


def measure_repeated_latency(test_image_path: str, runs: int = 3) -> dict[str, Any]:
    """Measure latency statistics across multiple consecutive runs."""
    latencies: list[float] = []
    for _ in range(runs):
        latencies.append(measure_e2e_latency(test_image_path))
        time.sleep(1)

    return {
        "average": sum(latencies) / len(latencies),
        "min": min(latencies),
        "max": max(latencies),
        "all_times": latencies,
    }


if __name__ == "__main__":
    demo_dir = Path("assets/demo")
    if demo_dir.exists():
        demo_images = list(demo_dir.glob("*.png")) + list(demo_dir.glob("*.jpg"))
        if demo_images:
            elapsed = measure_e2e_latency(str(demo_images[0]))
            print(f"End-to-end latency: {elapsed:.2f}s")
        else:
            print("No demo images found in assets/demo/.")
    else:
        print("Demo directory not found: assets/demo/.")
