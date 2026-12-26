"""CPU benchmark suite for SegFormer-B2, Depth Anything V2 Metric Outdoor Small, and full pipeline.

Measures real local CPU latency, throughput, thread scaling, PyTorch vs ONNX Runtime parity,
and end-to-end memory stability on a Cityscapes-aspect (1024x2048) RGB street scene.
Clearly separates locally measured results from published literature references.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import psutil
import segmentation_models_pytorch as smp
import torch
import transformers

from traffic_scene.core.config import resolve_project_path, settings
from traffic_scene.core.runtime import configure_cpu_runtime
from traffic_scene.inference.depth.predictor import DepthPredictor
from traffic_scene.inference.pipeline.frame_processor import process_single_frame
from traffic_scene.inference.segmentation.predictor import SegmentationPredictor
from traffic_scene.utils.image_io import load_rgb_image

logger = logging.getLogger(__name__)

# Published literature reference metrics (NOT locally measured on KITTI).
# Source: Depth Anything V2 (Yang et al., NeurIPS 2024, Table 3 — KITTI metric outdoor)
# and Ranftl et al. (ICCV 2021 — DPT-Hybrid relative depth).
PUBLISHED_KITTI_REFERENCE: dict[str, Any] = {
    "disclaimer": (
        "Published literature reference only; NOT locally evaluated on the KITTI dataset. "
        "All latency, memory, and PyTorch-vs-ONNX parity metrics in "
        "'measured_local_cpu_benchmarks' were measured directly on this machine."
    ),
    "models": [
        {
            "model": "Depth-Anything-V2-Metric-Outdoor-Small (ViT-S/14, 24.8M params)",
            "output_type": "metric_meters",
            "max_depth_m": 80.0,
            "kitti_abs_rel": 0.075,
            "kitti_rmse_m": 2.845,
            "kitti_delta1": 0.946,
            "source": "Yang et al., Depth Anything V2 (NeurIPS 2024, official repo benchmark)",
        },
        {
            "model": "MiDaS DPT-Hybrid (legacy baseline, ~123M params)",
            "output_type": "relative_inverse_depth_scale_shift_invariant",
            "max_depth_m": None,
            "kitti_abs_rel": None,
            "kitti_rmse_m": None,
            "kitti_delta1": 0.959,
            "notes": (
                "Requires per-image least-squares scale-and-shift alignment to ground truth "
                "to evaluate on KITTI; cannot directly output physical meters at inference."
            ),
            "source": "Ranftl et al., Vision Transformers for Dense Prediction (ICCV 2021)",
        },
    ],
}


def get_cpu_model_name() -> str:
    """Return the human-readable CPU model string on Linux or fallback platform processor."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                parts = line.split(":", 1)
                if len(parts) == 2 and parts[1].strip():
                    return parts[1].strip()
    return platform.processor() or platform.machine()


def collect_hardware_metadata() -> dict[str, Any]:
    """Collect local CPU, RAM, OS, and ML runtime package versions."""
    mem = psutil.virtual_memory()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": get_cpu_model_name(),
        "physical_cores": psutil.cpu_count(logical=False) or os.cpu_count() or 1,
        "logical_cores": psutil.cpu_count(logical=True) or os.cpu_count() or 1,
        "total_ram_gb": round(mem.total / (1024**3), 2),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "transformers_version": transformers.__version__,
        "smp_version": smp.__version__,
        "cuda_available": torch.cuda.is_available(),
    }


def build_synthetic_cityscapes_scene(height: int = 1024, width: int = 2048) -> np.ndarray:
    """Create a deterministic structured Cityscapes-aspect (1024x2048) RGB street scene."""
    rng = np.random.default_rng(2026)
    image = np.zeros((height, width, 3), dtype=np.uint8)

    # Sky gradient (top 45%)
    horizon_y = int(height * 0.45)
    for row in range(horizon_y):
        ratio = row / max(horizon_y, 1)
        image[row, :, 0] = int(95 + 75 * ratio)
        image[row, :, 1] = int(145 + 65 * ratio)
        image[row, :, 2] = int(215 + 30 * ratio)

    # Buildings along left and right edges
    image[160:horizon_y, 0:460] = np.array([85, 82, 78], dtype=np.uint8)
    image[140:horizon_y, 1580:width] = np.array([78, 84, 92], dtype=np.uint8)
    # Roadside trees / vegetation
    image[240:horizon_y, 460:720] = np.array([56, 98, 42], dtype=np.uint8)
    image[250:horizon_y, 1340:1580] = np.array([48, 92, 38], dtype=np.uint8)

    # Asphalt road surface and sidewalks
    image[horizon_y:, :] = np.array([86, 88, 92], dtype=np.uint8)
    cv2.fillPoly(
        image,
        [np.array([[0, horizon_y], [520, horizon_y], [260, height], [0, height]])],
        (148, 138, 136),
    )
    cv2.fillPoly(
        image,
        [np.array([[1520, horizon_y], [width, horizon_y], [width, height], [1780, height]])],
        (148, 138, 136),
    )

    # Road lane markings
    cv2.line(image, (1024, horizon_y + 20), (1024, height), (235, 235, 225), thickness=8)

    # Synthetic vehicles (near car, mid car, distant truck) and pedestrian
    cv2.rectangle(image, (540, 560), (910, 800), (28, 46, 135), thickness=-1)
    cv2.rectangle(image, (590, 585), (860, 650), (165, 195, 215), thickness=-1)
    cv2.rectangle(image, (1180, 500), (1410, 660), (165, 35, 35), thickness=-1)
    cv2.rectangle(image, (960, 460), (1090, 540), (210, 210, 215), thickness=-1)
    cv2.rectangle(image, (340, 520), (390, 720), (200, 60, 65), thickness=-1)

    # Mild sensor texture noise
    noise = rng.integers(-12, 13, size=image.shape, dtype=np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def get_process_rss_mb() -> float:
    """Return current resident set size (RSS) of this process in MiB."""
    return psutil.Process().memory_info().rss / (1024 * 1024)


def thermal_cooldown(seconds: float) -> None:
    """Pause briefly between heavy CPU sections to prevent laptop PROCHOT thermal throttling."""
    if seconds > 0:
        time.sleep(seconds)


def measure_timings(
    fn: Callable[[], Any],
    warmup_runs: int = 1,
    timed_runs: int = 3,
) -> dict[str, Any]:
    """Run warmup and timed invocations, returning latency statistics and peak RSS."""
    for _ in range(max(0, warmup_runs)):
        fn()

    times_ms: list[float] = []
    peak_rss = get_process_rss_mb()
    for _ in range(max(1, timed_runs)):
        t0 = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed_ms)
        peak_rss = max(peak_rss, get_process_rss_mb())

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "runs": len(times_ms),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
        "fps": round(1000.0 / mean_ms, 3) if mean_ms > 0 else 0.0,
        "peak_rss_mb": round(peak_rss, 2),
    }


def benchmark_segformer(
    image: np.ndarray,
    checkpoint_path: Path,
    onnx_path: Path,
    num_threads: int,
    warmup_runs: int,
    timed_runs: int,
    cooldown_seconds: float = 0.0,
) -> dict[str, Any]:
    """Benchmark SegFormer-B2 PyTorch CPU vs ONNX Runtime CPU with isolated RAM footprints."""
    configure_cpu_runtime(num_threads)
    resolutions = ((512, 1024), (384, 768))

    # Measure PyTorch first and cache logits for parity before freeing PyTorch weights
    pt_stats_map: dict[str, dict[str, Any]] = {}
    pt_logits_map: dict[str, np.ndarray] = {}
    pt_predictor = SegmentationPredictor(
        model_path=checkpoint_path,
        onnx_path=onnx_path,
        backend="pytorch",
        device="cpu",
        num_threads=num_threads,
    )
    for resolution in resolutions:
        key = f"{resolution[0]}x{resolution[1]}"
        logger.info("Benchmarking SegFormer-B2 PyTorch CPU at %s (%d threads)...", key, num_threads)
        pt_logits_map[key] = pt_predictor.predict_logits(image, input_size=resolution)
        pt_stats_map[key] = measure_timings(
            partial(pt_predictor.predict_mask, image, input_size=resolution),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
    del pt_predictor
    gc.collect()
    thermal_cooldown(cooldown_seconds)

    # Measure ONNX Runtime cleanly without holding PyTorch weights in RAM simultaneously
    results: dict[str, Any] = {}
    ort_predictor = SegmentationPredictor(
        model_path=checkpoint_path,
        onnx_path=onnx_path,
        backend="onnx",
        device="cpu",
        num_threads=num_threads,
    )
    for resolution in resolutions:
        key = f"{resolution[0]}x{resolution[1]}"
        logger.info("Benchmarking SegFormer-B2 ORT CPU at %s (%d threads)...", key, num_threads)
        ort_logits = ort_predictor.predict_logits(image, input_size=resolution)
        pt_logits = pt_logits_map.pop(key)
        max_abs_diff = float(np.abs(pt_logits - ort_logits).max())
        argmax_agreement = float(
            (np.argmax(pt_logits, axis=1) == np.argmax(ort_logits, axis=1)).mean()
        )
        del pt_logits, ort_logits

        ort_stats = measure_timings(
            partial(ort_predictor.predict_mask, image, input_size=resolution),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        pt_stats = pt_stats_map[key]
        speedup = (
            round(pt_stats["mean_ms"] / ort_stats["mean_ms"], 2)
            if ort_stats["mean_ms"] > 0
            else 0.0
        )
        results[key] = {
            "pytorch_cpu": pt_stats,
            "onnxruntime_cpu": ort_stats,
            "ort_speedup_vs_pytorch": speedup,
            "parity": {
                "max_abs_diff": round(max_abs_diff, 6),
                "argmax_agreement": round(argmax_agreement, 6),
            },
        }

    del ort_predictor
    gc.collect()
    return results


def benchmark_depth(
    image: np.ndarray,
    model_id: str,
    onnx_path: Path,
    num_threads: int,
    warmup_runs: int,
    timed_runs: int,
    cooldown_seconds: float = 0.0,
) -> dict[str, Any]:
    """Benchmark Depth Anything V2 Metric Outdoor Small (PyTorch vs ONNX) with isolated RAM."""
    configure_cpu_runtime(num_threads)
    sizes = (518, 392)

    pt_stats_map: dict[str, dict[str, Any]] = {}
    pt_meters_map: dict[str, np.ndarray] = {}
    pt_predictor = DepthPredictor(
        model_id=model_id,
        onnx_path=onnx_path,
        backend="pytorch",
        device="cpu",
        keep_aspect_ratio=False,
        num_threads=num_threads,
    )
    for input_size in sizes:
        key = f"{input_size}x{input_size}"
        logger.info("Benchmarking Depth V2 PyTorch CPU at %s (%d threads)...", key, num_threads)
        pt_meters_map[key] = pt_predictor.predict_meters(
            image, input_size=input_size, keep_aspect_ratio=False
        )
        pt_stats_map[key] = measure_timings(
            partial(
                pt_predictor.predict_meters,
                image,
                input_size=input_size,
                keep_aspect_ratio=False,
            ),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
    del pt_predictor
    gc.collect()
    thermal_cooldown(cooldown_seconds)

    results: dict[str, Any] = {}
    ort_predictor = DepthPredictor(
        model_id=model_id,
        onnx_path=onnx_path,
        backend="onnx",
        device="cpu",
        keep_aspect_ratio=False,
        num_threads=num_threads,
    )
    for input_size in sizes:
        key = f"{input_size}x{input_size}"
        logger.info("Benchmarking Depth V2 ORT CPU at %s (%d threads)...", key, num_threads)
        ort_meters = ort_predictor.predict_meters(
            image, input_size=input_size, keep_aspect_ratio=False
        )
        pt_meters = pt_meters_map.pop(key)

        abs_err = np.abs(pt_meters - ort_meters)
        mae_m = float(abs_err.mean())
        rmse_m = float(np.sqrt(np.mean((pt_meters - ort_meters) ** 2)))
        abs_rel = float(np.mean(abs_err / np.maximum(pt_meters, 1e-6)))
        max_abs_err_m = float(abs_err.max())
        pearson_r = float(np.corrcoef(pt_meters.ravel(), ort_meters.ravel())[0, 1])
        del pt_meters, ort_meters

        ort_stats = measure_timings(
            partial(
                ort_predictor.predict_meters,
                image,
                input_size=input_size,
                keep_aspect_ratio=False,
            ),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        pt_stats = pt_stats_map[key]
        pytorch_speedup = (
            round(ort_stats["mean_ms"] / pt_stats["mean_ms"], 2)
            if pt_stats["mean_ms"] > 0
            else 0.0
        )

        results[key] = {
            "pytorch_cpu": pt_stats,
            "onnxruntime_cpu": ort_stats,
            "pytorch_speedup_vs_ort": pytorch_speedup,
            "parity": {
                "mae_m": round(mae_m, 6),
                "rmse_m": round(rmse_m, 6),
                "abs_rel": round(abs_rel, 6),
                "max_abs_err_m": round(max_abs_err_m, 6),
                "pearson_r": round(pearson_r, 6),
            },
        }

    del ort_predictor
    gc.collect()
    return results


def benchmark_thread_scaling(
    image: np.ndarray,
    seg_checkpoint_path: Path,
    seg_onnx_path: Path,
    depth_model_id: str,
    depth_onnx_path: Path,
    thread_counts: tuple[int, ...] = (4, 8),
    warmup_runs: int = 1,
    timed_runs: int = 3,
) -> dict[str, Any]:
    """Compare CPU inference latency across thread counts (e.g., 4 vs 8 on Ryzen 7 4700U)."""
    per_thread: dict[str, Any] = {}

    for threads in thread_counts:
        logger.info("Benchmarking thread scaling with %d CPU threads...", threads)
        configure_cpu_runtime(threads)

        seg_ort = SegmentationPredictor(
            model_path=seg_checkpoint_path,
            onnx_path=seg_onnx_path,
            backend="onnx",
            device="cpu",
            input_size=(512, 1024),
            num_threads=threads,
        )
        depth_pt = DepthPredictor(
            model_id=depth_model_id,
            onnx_path=depth_onnx_path,
            backend="pytorch",
            device="cpu",
            input_size=518,
            keep_aspect_ratio=False,
            num_threads=threads,
        )

        seg_stats = measure_timings(
            partial(seg_ort.predict_mask, image),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        depth_stats = measure_timings(
            partial(depth_pt.predict_meters, image),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        combined_ms = round(seg_stats["mean_ms"] + depth_stats["mean_ms"], 2)
        per_thread[f"{threads}_threads"] = {
            "num_threads": threads,
            "segformer_512x1024_onnx_mean_ms": seg_stats["mean_ms"],
            "depth_518x518_pytorch_mean_ms": depth_stats["mean_ms"],
            "combined_mean_ms": combined_ms,
            "combined_fps": round(1000.0 / combined_ms, 3) if combined_ms > 0 else 0.0,
        }

        del seg_ort, depth_pt
        gc.collect()

    best_entry = min(per_thread.values(), key=lambda entry: entry["combined_mean_ms"])
    return {
        "results": per_thread,
        "recommended_cpu_num_threads": best_entry["num_threads"],
    }


def benchmark_end_to_end_profile(
    profile_name: str,
    image: np.ndarray,
    seg_checkpoint_path: Path,
    seg_onnx_path: Path,
    seg_input_size: tuple[int, int],
    depth_model_id: str,
    depth_onnx_path: Path,
    depth_input_size: int,
    num_threads: int,
    warm_frames: int = 5,
) -> dict[str, Any]:
    """Benchmark full single-frame pipeline including cold load, warm FPS, and RSS stability."""
    logger.info(
        "Benchmarking end-to-end '%s' profile (seg=%s ONNX, depth=%d PyTorch, threads=%d)...",
        profile_name,
        seg_input_size,
        depth_input_size,
        num_threads,
    )
    gc.collect()
    configure_cpu_runtime(num_threads)
    initial_rss = get_process_rss_mb()

    t_load_start = time.perf_counter()
    seg_predictor = SegmentationPredictor(
        model_path=seg_checkpoint_path,
        onnx_path=seg_onnx_path,
        backend="onnx",
        device="cpu",
        input_size=seg_input_size,
        num_threads=num_threads,
    )
    depth_predictor = DepthPredictor(
        model_id=depth_model_id,
        onnx_path=depth_onnx_path,
        backend="pytorch",
        device="cpu",
        input_size=depth_input_size,
        keep_aspect_ratio=False,
        num_threads=num_threads,
    )
    cold_load_ms = (time.perf_counter() - t_load_start) * 1000.0
    post_load_rss = get_process_rss_mb()

    # Warmup frame
    _, _, _, objects = process_single_frame(
        image=image,
        seg_model=seg_predictor,
        depth_model=depth_predictor,
        device=torch.device("cpu"),
    )
    gc.collect()
    rss_after_warmup = get_process_rss_mb()

    frame_times_ms: list[float] = []
    rss_trace_mb: list[float] = []
    peak_rss = rss_after_warmup

    for _ in range(max(1, warm_frames)):
        t0 = time.perf_counter()
        _, _, _, objects = process_single_frame(
            image=image,
            seg_model=seg_predictor,
            depth_model=depth_predictor,
            device=torch.device("cpu"),
        )
        frame_times_ms.append((time.perf_counter() - t0) * 1000.0)
        current_rss = get_process_rss_mb()
        rss_trace_mb.append(round(current_rss, 2))
        peak_rss = max(peak_rss, current_rss)

    gc.collect()
    steady_state_rss = get_process_rss_mb()
    rss_delta_warm = rss_trace_mb[-1] - rss_trace_mb[0] if len(rss_trace_mb) >= 2 else 0.0

    arr = np.asarray(frame_times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())

    del seg_predictor, depth_predictor
    gc.collect()

    return {
        "profile": profile_name,
        "seg_backend": "onnx",
        "seg_input_size": list(seg_input_size),
        "depth_backend": "pytorch",
        "depth_input_size": [depth_input_size, depth_input_size],
        "num_threads": num_threads,
        "cold_model_load_ms": round(cold_load_ms, 2),
        "warm_frames": len(frame_times_ms),
        "warm_mean_ms": round(mean_ms, 2),
        "warm_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "warm_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "effective_fps": round(1000.0 / mean_ms, 3) if mean_ms > 0 else 0.0,
        "detected_objects_count": len(objects),
        "memory_mb": {
            "initial_rss_mb": round(initial_rss, 2),
            "post_load_rss_mb": round(post_load_rss, 2),
            "after_warmup_rss_mb": round(rss_after_warmup, 2),
            "peak_rss_mb": round(peak_rss, 2),
            "steady_state_rss_mb": round(steady_state_rss, 2),
            "warm_loop_rss_delta_mb": round(rss_delta_warm, 2),
            "per_frame_rss_mb": rss_trace_mb,
        },
    }


def print_summary(report: dict[str, Any]) -> None:
    """Print clean human-readable benchmark summary tables to stdout."""
    hw = report["hardware"]
    local = report["measured_local_cpu_benchmarks"]

    print("\n" + "=" * 78)
    print(
        f"LOCAL CPU BENCHMARK SUMMARY — {hw['cpu_model']} "
        f"({hw['physical_cores']}C/{hw['logical_cores']}T, {hw['total_ram_gb']} GB RAM)"
    )
    print(
        f"PyTorch {hw['torch_version']} | ORT {hw['onnxruntime_version']} | "
        f"Transformers {hw['transformers_version']} | Input {report['input_image_shape']}"
    )
    print("=" * 78)

    print("\n[1] SegFormer-B2 (mit_b2) — PyTorch CPU vs ONNX Runtime CPU")
    print(f"{'Resolution':<12} {'PyTorch (ms)':>13} {'ORT (ms)':>11} {'ORT Speedup':>12} {'Argmax Parity':>15}")
    for res, entry in local["segformer_b2"].items():
        print(
            f"{res:<12} "
            f"{entry['pytorch_cpu']['mean_ms']:>13.1f} "
            f"{entry['onnxruntime_cpu']['mean_ms']:>11.1f} "
            f"{entry['ort_speedup_vs_pytorch']:>11.2f}x "
            f"{entry['parity']['argmax_agreement'] * 100:>14.4f}%"
        )

    print("\n[2] Depth Anything V2 Metric Outdoor Small — PyTorch CPU vs ONNX Runtime CPU")
    print(f"{'Resolution':<12} {'PyTorch (ms)':>13} {'ORT (ms)':>11} {'PT Speedup':>11} {'MAE (m)':>10} {'Pearson r':>11}")
    for res, entry in local["depth_anything_v2_metric_small"].items():
        print(
            f"{res:<12} "
            f"{entry['pytorch_cpu']['mean_ms']:>13.1f} "
            f"{entry['onnxruntime_cpu']['mean_ms']:>11.1f} "
            f"{entry['pytorch_speedup_vs_ort']:>10.2f}x "
            f"{entry['parity']['mae_m']:>10.6f} "
            f"{entry['parity']['pearson_r']:>11.6f}"
        )

    print("\n[3] CPU Thread Scaling (SegFormer 512x1024 ONNX + Depth 518x518 PyTorch)")
    ts = local["thread_scaling"]
    print(f"{'Threads':<12} {'Seg ONNX (ms)':>14} {'Depth PT (ms)':>14} {'Combined (ms)':>14} {'FPS':>8}")
    for entry in ts["results"].values():
        print(
            f"{entry['num_threads']:<12} "
            f"{entry['segformer_512x1024_onnx_mean_ms']:>14.1f} "
            f"{entry['depth_518x518_pytorch_mean_ms']:>14.1f} "
            f"{entry['combined_mean_ms']:>14.1f} "
            f"{entry['combined_fps']:>8.3f}"
        )
    print(f"Recommended CPU_NUM_THREADS: {ts['recommended_cpu_num_threads']}")

    print("\n[4] End-to-End Pipeline (SegFormer-B2 ONNX + Depth V2 PyTorch + Fusion + Analysis)")
    print(f"{'Profile':<14} {'Cold Load (ms)':>15} {'Warm Mean':>11} {'Warm p95':>10} {'FPS':>7} {'Peak RSS':>10} {'Warm Delta':>11}")
    for profile in local["end_to_end_pipeline"].values():
        mem = profile["memory_mb"]
        print(
            f"{profile['profile']:<14} "
            f"{profile['cold_model_load_ms']:>15.1f} "
            f"{profile['warm_mean_ms']:>10.1f}ms "
            f"{profile['warm_p95_ms']:>9.1f}ms "
            f"{profile['effective_fps']:>7.3f} "
            f"{mem['peak_rss_mb']:>8.1f}MB "
            f"{mem['warm_loop_rss_delta_mb']:>+9.1f}MB"
        )
    print("=" * 78 + "\n")


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the CPU benchmark runner."""
    parser = argparse.ArgumentParser(
        description="Run local CPU benchmarks for SegFormer-B2, Depth Anything V2, and full pipeline.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/cpu_benchmark.json",
        help="Destination path for JSON benchmark report.",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Optional RGB test image path (defaults to a synthetic 1024x2048 street scene).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help=(
            "Optional explicit CPU thread count override for model & end-to-end benchmarks "
            "(defaults to the optimal thread count selected by thread scaling)."
        ),
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Warmup iterations before timing.",
    )
    parser.add_argument(
        "--timed-runs",
        type=int,
        default=3,
        help="Timed iterations per standalone model benchmark.",
    )
    parser.add_argument(
        "--warm-frames",
        type=int,
        default=5,
        help="Warm frames per end-to-end pipeline profile.",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        default=5.0,
        help="Cooldown pause between benchmark sections to prevent mobile CPU thermal throttling.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the full CPU benchmark suite and write JSON results."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()

    if args.image:
        image = load_rgb_image(args.image)
        image_source = str(args.image)
    else:
        image = build_synthetic_cityscapes_scene(1024, 2048)
        image_source = "synthetic_cityscapes_1024x2048"

    seg_ckpt = settings.resolved_seg_model_path
    seg_onnx = settings.resolved_seg_onnx_path
    depth_model_id = settings.depth_model_id
    depth_onnx = settings.resolved_depth_onnx_path

    hardware = collect_hardware_metadata()
    thread_scaling = benchmark_thread_scaling(
        image=image,
        seg_checkpoint_path=seg_ckpt,
        seg_onnx_path=seg_onnx,
        depth_model_id=depth_model_id,
        depth_onnx_path=depth_onnx,
        thread_counts=(4, 8),
        warmup_runs=args.warmup_runs,
        timed_runs=args.timed_runs,
    )
    optimal_threads = (
        int(args.threads)
        if args.threads is not None and args.threads > 0
        else int(thread_scaling["recommended_cpu_num_threads"])
    )

    thermal_cooldown(args.cooldown_seconds)
    segformer_results = benchmark_segformer(
        image=image,
        checkpoint_path=seg_ckpt,
        onnx_path=seg_onnx,
        num_threads=optimal_threads,
        warmup_runs=args.warmup_runs,
        timed_runs=args.timed_runs,
        cooldown_seconds=args.cooldown_seconds,
    )

    thermal_cooldown(args.cooldown_seconds)
    depth_results = benchmark_depth(
        image=image,
        model_id=depth_model_id,
        onnx_path=depth_onnx,
        num_threads=optimal_threads,
        warmup_runs=args.warmup_runs,
        timed_runs=args.timed_runs,
        cooldown_seconds=args.cooldown_seconds,
    )

    thermal_cooldown(args.cooldown_seconds)
    e2e_quality = benchmark_end_to_end_profile(
        profile_name="quality",
        image=image,
        seg_checkpoint_path=seg_ckpt,
        seg_onnx_path=seg_onnx,
        seg_input_size=(512, 1024),
        depth_model_id=depth_model_id,
        depth_onnx_path=depth_onnx,
        depth_input_size=518,
        num_threads=optimal_threads,
        warm_frames=args.warm_frames,
    )

    thermal_cooldown(args.cooldown_seconds)
    e2e_fast = benchmark_end_to_end_profile(
        profile_name="fast_cpu",
        image=image,
        seg_checkpoint_path=seg_ckpt,
        seg_onnx_path=seg_onnx,
        seg_input_size=(384, 768),
        depth_model_id=depth_model_id,
        depth_onnx_path=depth_onnx,
        depth_input_size=392,
        num_threads=optimal_threads,
        warm_frames=args.warm_frames,
    )

    report: dict[str, Any] = {
        "hardware": hardware,
        "input_image_source": image_source,
        "input_image_shape": list(image.shape),
        "measured_local_cpu_benchmarks": {
            "primary_threads_used": optimal_threads,
            "thread_scaling": thread_scaling,
            "segformer_b2": segformer_results,
            "depth_anything_v2_metric_small": depth_results,
            "end_to_end_pipeline": {
                "quality": e2e_quality,
                "fast_cpu": e2e_fast,
            },
        },
        "published_kitti_reference": PUBLISHED_KITTI_REFERENCE,
    }

    output_path = resolve_project_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved CPU benchmark report to %s", output_path)
    print_summary(report)


if __name__ == "__main__":
    main()
