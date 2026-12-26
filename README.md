# Traffic Scene Understanding

Production-grade monocular **Traffic Scene Understanding** combining **SegFormer-B2** semantic segmentation (19 Cityscapes classes) with **Depth Anything V2 Metric Outdoor Small** monocular metric depth estimation (direct physical distance in meters), engineered for lean **CPU-only inference** with `uv`, ONNX Runtime, PyTorch CPU, and FastAPI.

![SegFormer-B2 Validation Predictions on Cityscapes](docs/figures/sample_predictions.png)

## Key Highlights

- **High-Accuracy Semantic Segmentation (`SegFormer-B2`):** Trained on Cityscapes (`mit_b2` encoder + 256-channel All-MLP decoder, 24.73M params, Kaggle 2x Tesla T4 DDP with EMA), achieving **`0.7569` mIoU** single-scale (`512x1024`) and **`0.7994` mIoU** sliding-window (`1024x2048`), improving `+0.07–0.11` mIoU over the legacy ResNet34 U-Net baseline (`~0.69`).
- **Calibrated Metric Depth in Meters (`Depth Anything V2 Metric Outdoor Small`):** Replaces relative MiDaS inverse depth with direct physical distances (`0–80 m`) and fixed outdoor proximity thresholds (`< 10 m` Near, `10–25 m` Medium, `>= 25 m` Far) across 7 salient road-user classes (`person`, `rider`, `car`, `truck`, `bus`, `motorcycle`, `bicycle`).
- **Heterogeneous CPU-Only Optimization:** Zero CUDA/NVIDIA bloat (`torch+cpu` via `uv`). Uses **ONNX Runtime CPU** for SegFormer-B2 (`1.59x` speedup, `100.00%` argmax parity) and **PyTorch CPU fused SDPA** for Depth Anything V2 (`1.88x` speedup over unfused ORT, `Pearson r = 1.000000`), tuned with `CPU_NUM_THREADS=4` and ORT spin-wait disabled (`session.{intra,inter}_op.allow_spinning="0"`).
- **Clear Operational Split:** Interactive **FastAPI Web UI** for single-image upload & metric distance table inspection (`~1.0–1.8 s/image` on a 15W mobile CPU) + **CLI** for images and offline batch video rendering (`*_fusion_output.mp4`).

## Model & Performance Summary

### Accuracy Overview

| Task & Model | Dataset / Protocol | Primary Metrics | Source |
| --- | --- | --- | --- |
| Segmentation — **SegFormer-B2** (Epoch 61 EMA) | Cityscapes Val, Single-Scale `512x1024` | **`0.7569` mIoU**, `95.41%` PA | [segformer_b2_metrics.json](artifacts/segformer_b2_metrics.json) (local eval) |
| Segmentation — **SegFormer-B2** (Epoch 61 EMA) | Cityscapes Val, Sliding-Window `1024x2048` | **`0.7994` mIoU**, `96.30%` PA | [segformer_b2_metrics.json](artifacts/segformer_b2_metrics.json) (local eval) |
| Metric Depth — **Depth Anything V2 Metric Outdoor Small** | KITTI Eigen Val *(published literature reference; not locally evaluated)* | `AbsRel 0.075`, `RMSE 2.845 m`, $\delta_1\ 0.946$ | Yang et al., NeurIPS 2024 ([depth-evaluation.md](docs/depth-evaluation.md)) |

### Measured Local CPU Performance (`AMD Ryzen 7 4700U`, 8C/8T, 6.63 GB RAM, 4 Threads)

Measured on full `1024 x 2048` RGB street scenes via `scripts/benchmark_cpu.py` ([cpu_benchmark.json](artifacts/cpu_benchmark.json)):

| End-to-End Profile | Configuration (Seg + Depth) | Cold Load | Warm Mean | Warm p95 | Effective FPS | Peak RSS | Warm 5-Frame RSS Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Quality (Default)** | `512x1024` ONNX + `518x518` PyTorch | 630.0 ms | **1,817.6 ms** | 1,832.0 ms | **0.550 FPS** | 1,895.3 MB | `+43.5 MB` |
| **Fast CPU** | `384x768` ONNX + `392x392` PyTorch | 631.1 ms | **979.0 ms** | 1,023.0 ms | **1.021 FPS** | 1,423.8 MB | **`-0.06 MB`** |

> **Scope note:** `0.55–1.02 FPS` on mobile CPU is designed for interactive single-image analysis and offline batch video rendering, not 30 FPS real-time video streaming.

## Quickstart

### 1. Install CPU-Only Dependencies with `uv`

Requires Python `3.11` or `3.12` and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --group dev
cp .env.example .env
```

All PyTorch wheels are pinned to the official CPU-only index (`https://download.pytorch.org/whl/cpu`) — no CUDA or `nvidia-*` packages are installed.

### 2. Prepare Model Artifacts

1. **Segmentation checkpoint:** Place your trained SegFormer-B2 checkpoint at `checkpoints/best_segformer_b2_model.pth`, then export the optimized CPU ONNX graph:

   ```bash
   uv run python scripts/export_onnx.py --model segformer
   ```

2. **Metric depth model:** `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` downloads automatically from Hugging Face on first run and uses PyTorch CPU by default (`DEPTH_BACKEND=auto`). To also export and verify the optional ONNX depth graph:

   ```bash
   uv run python scripts/export_onnx.py --model depth --depth-input-size 518
   ```

### 3. Run the Web Application (Single-Image UI & REST API)

```bash
uv run uvicorn traffic_scene.api.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` to upload a street image (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`) and inspect the segmentation mask, metric depth map, single-pass fusion overlay, and detected objects table sorted closest-first in meters.

API endpoints:
- `GET /api/health` — liveness check (`{"status": "ok"}`)
- `POST /api/predict` — multipart image upload returning output URLs, `object_distances` (in meters), and `latency_ms`
- `GET /api/result/{media_id}` — retrieve cached inference payload by media ID

To run with the **Fast CPU** profile (`~1.02 FPS`), set in `.env`:

```dotenv
SEG_INPUT_HEIGHT=384
SEG_INPUT_WIDTH=768
DEPTH_INPUT_SIZE=392
CPU_NUM_THREADS=4
```

### 4. Run CLI Inference (Images & Offline Batch Video)

```bash
# Single image
uv run python scripts/predict.py path/to/street_image.png --output-dir outputs

# Offline batch video (writes *_fusion_output.mp4)
uv run python scripts/predict.py path/to/dashcam_clip.mp4 --output-dir outputs
```

### 5. Benchmarks, Tests & Linting

```bash
# Run local CPU benchmark suite (writes artifacts/cpu_benchmark.json)
uv run python scripts/benchmark_cpu.py --threads 4 --output artifacts/cpu_benchmark.json

# Run full unit, integration, and performance pytest suite
uv run pytest -v

# Lint code with Ruff
uv run ruff check src scripts tests
```

## Documentation

- [Problem Definition](docs/problem-definition.md) — Problem statement, Cityscapes & metric depth context, metrics, and scope boundaries.
- [System Architecture](docs/architecture.md) — `src/traffic_scene/` layout, pipeline diagram, heterogeneous CPU optimization, singleton lifecycle, and REST API contract.
- [SegFormer-B2 Training Report](docs/training-report.md) — DDP training recipe, complete 19-class IoU table, convergence curves, and qualitative validation grids.
- [Depth Model Evaluation & CPU Benchmarks](docs/depth-evaluation.md) — MiDaS-to-Depth-Anything-V2 rationale, published KITTI reference vs. measured local Ryzen 7 4700U benchmarks, thread scaling, and ORT spin-wait tuning.
