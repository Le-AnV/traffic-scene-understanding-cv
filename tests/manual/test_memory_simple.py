"""Manual memory benchmark script for end-to-end scene understanding."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import psutil
import torch

from traffic_scene.api.services.inference_service import inference_service


class MemoryMonitor:
    """Track process RSS and optional CUDA memory usage."""

    def __init__(self) -> None:
        self.process = psutil.Process()
        self.initial_memory = 0.0
        self.peak_memory = 0.0

    def start_monitoring(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.initial_memory = self.get_current_usage()
        self.peak_memory = self.initial_memory

    def update_peak(self) -> None:
        current = self.get_current_usage()
        if current > self.peak_memory:
            self.peak_memory = current

    def get_current_usage(self) -> float:
        return self.process.memory_info().rss / 1024 / 1024

    def get_summary(self) -> dict[str, float]:
        final_memory = self.get_current_usage()
        return {
            "initial_mb": self.initial_memory,
            "final_mb": final_memory,
            "peak_mb": self.peak_memory,
            "increase_mb": final_memory - self.initial_memory,
            "peak_increase_mb": self.peak_memory - self.initial_memory,
        }


def measure_single_inference_memory(test_image_path: str) -> dict[str, float]:
    """Measure RSS before and after running one inference pass."""
    monitor = MemoryMonitor()
    monitor.start_monitoring()
    result = inference_service.process_media(test_image_path, "image")
    monitor.update_peak()
    assert result is not None
    return monitor.get_summary()


def measure_repeated_inference_memory(test_image_path: str, runs: int = 5) -> dict[str, Any]:
    """Measure RSS delta over repeated inference calls."""
    measurements: list[float] = []
    for _ in range(runs):
        monitor = MemoryMonitor()
        monitor.start_monitoring()
        result = inference_service.process_media(test_image_path, "image")
        assert result is not None
        measurements.append(monitor.get_summary()["increase_mb"])
        gc.collect()
        time.sleep(1)

    return {
        "measurements": measurements,
        "average": sum(measurements) / len(measurements),
        "trend": measurements[-1] - measurements[0],
    }


if __name__ == "__main__":
    demo_dir = Path("assets/demo")
    if demo_dir.exists():
        demo_images = list(demo_dir.glob("*.png")) + list(demo_dir.glob("*.jpg"))
        if demo_images:
            summary = measure_single_inference_memory(str(demo_images[0]))
            print(f"Memory summary: {summary}")
        else:
            print("No demo images found in assets/demo/.")
    else:
        print("Demo directory not found: assets/demo/.")
