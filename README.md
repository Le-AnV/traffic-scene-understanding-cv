# Traffic Scene Understanding

Production-grade monocular **Traffic Scene Understanding** combining **SegFormer-B2** semantic segmentation (19 Cityscapes classes) with **Depth Anything V2 Metric Outdoor Small** monocular metric depth estimation (direct physical distance in meters), engineered for lean **CPU-only inference** with `uv`, ONNX Runtime, PyTorch CPU, and FastAPI.

![Scene Fusion Inference Output](docs/figures/inference_fusion_output.png)

## Project Overview

Given a single street-scene RGB image, the pipeline jointly segments drivable surfaces and road users, estimates calibrated metric depth (`0–80 m`), computes object-level distances in meters across 7 salient classes (`person`, `rider`, `car`, `truck`, `bus`, `motorcycle`, `bicycle`), and renders a clean, collision-free overlay ready for interactive inspection.

```mermaid
flowchart LR
    A["Street Image (RGB)"] --> B["SegFormer-B2\n(ONNX Runtime CPU · 19 classes)"]
    A --> C["Depth Anything V2 Metric Small\n(PyTorch CPU · 0–80 m)"]
    B --> D["Connected-Component\nMetric Distance Analysis"]
    C --> D
    D --> E["Collision-Free\nFusion Overlay"]
    E --> F["FastAPI Web UI / REST API / CLI"]
```

### Key Engineering Decisions

- **SegFormer-B2 over Legacy U-Net:** Hierarchical `mit_b2` Transformer encoder + 256-channel All-MLP decoder (`24.73M` params, trained on Cityscapes with Kaggle 2x Tesla T4 DDP and EMA), improving validation mIoU from `~0.69` (legacy ResNet34 U-Net) to **`0.7569`** single-scale (`512x1024`) and **`0.7994`** sliding-window (`1024x2048`).
- **Calibrated Metric Depth over Relative MiDaS:** `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` outputs direct physical meters instead of scale/shift-invariant inverse depth, enabling fixed outdoor proximity thresholds (`< 10 m` Near, `10–25 m` Medium, `>= 25 m` Far).
- **Heterogeneous CPU-Only Runtime:** Zero CUDA/NVIDIA bloat (`torch+cpu` pinned via `uv`). Uses **ONNX Runtime CPU** for SegFormer-B2 (`1.59x` speedup, `100.00%` argmax parity) and **PyTorch CPU fused SDPA** for Depth Anything V2 (`1.88x` speedup over unfused ORT, `Pearson r = 1.000000`), tuned with `CPU_NUM_THREADS=4` and ORT spin-wait disabled (`session.{intra,inter}_op.allow_spinning="0"`).
- **Collision-Free Overlay & Minimal Studio UI:** Labels are placed closest-first with deterministic collision avoidance, leader lines, anchor dots, proximity color indicators, and safe edge-margin clamping. The FastAPI Web UI serves single-image analysis with zero external CSS/JS CDN dependencies, while `scripts/predict.py` handles images and offline batch video (`*_fusion_output.mp4`).

## Live Inference Demo

Captured directly from the live FastAPI Web UI on `mainz_000000_001068_leftImg8bit.png` (`1024 x 2048`, Quality profile, CPU-only warm request):

![Web UI Inference Results](docs/figures/inference_web_ui.png)

### Actual Detected Objects (`POST /api/predict` Warm Request)

| Class | Instance | Proximity | Median Distance (m) | Mean Distance (m) | Pixel Count |
| --- | --- | --- | ---: | ---: | ---: |
| Person | `#1` | Medium | `19.1 m` | `19.9 m` | 19,316 |
| Car | `#1` | Medium | `22.3 m` | `22.9 m` | 46,356 |
| Car | `#2` | Far | `54.4 m` | `55.0 m` | 8,184 |
| Rider | `#1` | Far | `55.3 m` | `56.1 m` | 200 |

- **Full-request warm wall latency:** `3,288.8 ms` (`~3.3 s`), including HTTP upload handling, segmentation + metric depth inference, connected-component analysis, Pillow label rendering, and PNG serialization of all 3 output images (`segmentation`, `depth`, `fusion`). Pure warm model-pipeline latency is benchmarked separately below.

## Results & Benchmarks

### Model Accuracy Overview

| Task & Model | Dataset / Protocol | Primary Metrics | Source |
| --- | --- | --- | --- |
| Segmentation — Legacy U-Net (`resnet34`, 50–85 ep) | Cityscapes Val, `512x1024` | `~0.69` mIoU | Legacy baseline |
| Segmentation — **SegFormer-B2** (Epoch 61 EMA) | Cityscapes Val, Single-Scale `512x1024` | **`0.7569` mIoU**, `95.41%` PA | [segformer_b2_metrics.json](artifacts/segformer_b2_metrics.json) (local eval) |
| Segmentation — **SegFormer-B2** (Epoch 61 EMA) | Cityscapes Val, Sliding-Window `1024x2048` | **`0.7994` mIoU**, `96.30%` PA | [segformer_b2_metrics.json](artifacts/segformer_b2_metrics.json) (local eval) |
| Metric Depth — **Depth Anything V2 Metric Outdoor Small** | KITTI Eigen Val *(published reference; not locally evaluated)* | `AbsRel 0.075`, `RMSE 2.845 m`, $\delta_1\ 0.946$ | Yang et al., NeurIPS 2024 ([depth-evaluation.md](docs/depth-evaluation.md)) |

### Measured Local CPU Benchmarks (`AMD Ryzen 7 4700U`, 8C/8T, 6.63 GB RAM, 4 Threads)

Measured on full `1024 x 2048` RGB street scenes via `scripts/benchmark_cpu.py` ([cpu_benchmark.json](artifacts/cpu_benchmark.json)):

#### Per-Model Backend Selection

| Model & Input Size | PyTorch CPU (Mean) | ONNX Runtime CPU (Mean) | Selected (`auto`) | Speedup | Parity |
| --- | ---: | ---: | --- | ---: | --- |
| SegFormer-B2 (`512x1024`) | 1,893.4 ms | **1,190.4 ms** | ONNX Runtime | `1.59x` | `100.00%` argmax (`max diff 6.6e-5`) |
| SegFormer-B2 (`384x768`) | 4,527.2 ms | **637.3 ms** | ONNX Runtime | `7.10x` | `100.00%` argmax (`max diff 7.2e-5`) |
| Depth Anything V2 Small (`518x518`) | **621.5 ms** | 1,168.9 ms | PyTorch CPU | `1.88x` | `Pearson r = 1.000000` (`MAE 6e-6 m`) |
| Depth Anything V2 Small (`392x392`) | **318.7 ms** | 537.7 ms | PyTorch CPU | `1.69x` | `Pearson r = 1.000000` (`MAE 8e-6 m`) |

#### End-to-End Inference Pipeline

| Profile | Configuration (Seg + Depth) | Cold Load | Warm Mean | Warm p95 | Effective FPS | Peak RSS | Warm 5-Frame RSS Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Quality (Default)** | `512x1024` ONNX + `518x518` PyTorch | 630.0 ms | **1,817.6 ms** | 1,832.0 ms | **0.550 FPS** | 1,895.3 MB | `+43.5 MB` |
| **Fast CPU** | `384x768` ONNX + `392x392` PyTorch | 631.1 ms | **979.0 ms** | 1,023.0 ms | **1.021 FPS** | 1,423.8 MB | **`-0.06 MB`** |

> **Scope note:** `0.55–1.02 FPS` on a 15W mobile CPU targets interactive single-image analysis and offline batch video rendering, not 30 FPS real-time video streaming.

## Training Loss, mIoU Curves & Validation Predictions

SegFormer-B2 (`mit_b2`) was trained on Cityscapes across 2x NVIDIA Tesla T4 GPUs (`ddp_2gpu` with `SyncBatchNorm`, effective batch size `8`, `512x1024` crops with scale `[0.5, 2.0]` and rare-class crop preference). Optimization used FP32 **`0.7 * CrossEntropyLoss + 0.3 * Multiclass DiceLoss(smooth=1.0)`**, differential `AdamW` (`backbone_lr = 6e-5`, `decoder_lr = 6e-4`), polynomial LR decay after 3 warmup epochs, and EMA (`0.999`). Early stopping triggered cleanly at **Epoch 75** (`5.32 h` total wall time).

![SegFormer-B2 Training Loss and mIoU Curves](docs/figures/training_curves.png)

| Milestone | Train Loss | Val EMA Loss | Overfit Gap (Val - Train) | Train mIoU | Val EMA mIoU | Val Raw mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch 1 | 0.8471 | 0.3608 | -0.4933 | 0.2797 | 0.4635 | 0.4820 |
| **Epoch 61 (Best EMA)** | **0.1416** | **0.1692** | **+0.0277** | **0.8218** | **0.7569** | **0.7540** |
| Epoch 75 (Early Stop) | 0.1350 | 0.1697 | +0.0348 | 0.8308 | 0.7556 | 0.7531 |

Validation EMA loss plateaued smoothly across the final 15 epochs (`0.1692 -> 0.1697`) with a tightly bounded overfit gap (`+0.0277 -> +0.0348`), confirming clean convergence without overfitting collapse. Full 19-class IoU tables are available in [docs/training-report.md](docs/training-report.md).

![SegFormer-B2 Qualitative Validation Predictions](docs/figures/sample_predictions.png)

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

Open `http://localhost:8000` to upload or drag-and-drop a street image (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`) and inspect the segmentation mask, metric depth map, collision-free fusion overlay, and detected objects table sorted closest-first in meters.

API endpoints:
- `GET /api/health` — liveness check (`{"status": "ok"}`)
- `POST /api/predict` — multipart image upload returning output URLs, `object_distances` (in meters), and `latency_ms`
- `GET /api/result/{media_id}` — retrieve cached inference payload by media ID

To switch to the **Fast CPU** profile (`~1.02 FPS` model pipeline), set in `.env`:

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

## Repository Structure

```text
traffic-scene-understanding-cv/
├── src/traffic_scene/
│   ├── api/                 # FastAPI app, routes, schemas, singleton inference service
│   ├── core/                # Settings (.env), CPU thread & ORT runtime tuning
│   ├── inference/
│   │   ├── segmentation/    # SegFormer-B2 loader (PyTorch / ONNX) & postprocess
│   │   ├── depth/           # Depth Anything V2 Metric Small loader & heatmap
│   │   └── pipeline/        # Distance analysis, collision-free overlay, runner
│   ├── models/segmentation/ # Cityscapes dataset & preprocessing helpers
│   ├── utils/               # Image I/O utilities
│   └── web/                 # Minimal HTML template, CSS tokens, vanilla JS + lightbox
├── scripts/                 # CLI predict, ONNX export, CPU benchmarking
├── tests/                   # Unit, integration, and performance pytest suites
├── docs/                    # Architecture, problem definition, reports & figures
├── artifacts/               # Measured training metrics & CPU benchmark JSON
└── checkpoints/             # Local model weights & ONNX exports (gitignored)
```

## Documentation

- [Problem Definition](docs/problem-definition.md) — Problem statement, Cityscapes & metric depth context, metrics, and scope boundaries.
- [System Architecture](docs/architecture.md) — `src/traffic_scene/` layout, pipeline diagram, heterogeneous CPU optimization, singleton lifecycle, and REST API contract.
- [SegFormer-B2 Training Report](docs/training-report.md) — DDP training recipe, complete 19-class IoU table, convergence curves, and qualitative validation grids.
- [Depth Model Evaluation & CPU Benchmarks](docs/depth-evaluation.md) — MiDaS-to-Depth-Anything-V2 rationale, published KITTI reference vs. measured local Ryzen 7 4700U benchmarks, thread scaling, and ORT spin-wait tuning.

## License

This project is licensed under the [MIT License](LICENSE).
