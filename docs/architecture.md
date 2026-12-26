# System Architecture

## 1. Repository Layout

The codebase follows a `src/`-layout Python package managed with `uv` (`pyproject.toml` + `uv.lock`) and CPU-only PyTorch wheels (`pytorch-cpu` index, zero `nvidia-*` or `cuda-*` packages):

```text
traffic-scene-understanding-cv/
├── artifacts/
│   ├── cpu_benchmark.json                 # Measured local Ryzen 7 4700U CPU benchmarks
│   └── segformer_b2_metrics.json          # Full Kaggle v16 SegFormer-B2 training & eval metrics
├── checkpoints/                           # Gitignored local model artifacts (.pth, .onnx)
├── docs/
│   ├── figures/                           # Training curves & validation prediction grids
│   ├── architecture.md                    # System design & runtime architecture (this file)
│   ├── depth-evaluation.md                # Depth Anything V2 evaluation & CPU benchmarks
│   ├── problem-definition.md              # Problem statement, datasets, metrics, scope
│   └── training-report.md                 # SegFormer-B2 training methodology & results
├── scripts/
│   ├── benchmark_cpu.py                   # Local CPU latency, thread scaling, memory benchmarks
│   ├── export_onnx.py                     # SegFormer-B2 & Depth V2 ONNX export + parity checks
│   └── predict.py                         # CLI entry point for images and offline batch video
├── src/traffic_scene/
│   ├── core/
│   │   ├── config.py                      # Pydantic Settings loaded from .env / environment
│   │   └── runtime.py                     # PyTorch, OpenCV, and ONNX Runtime CPU thread tuning
│   ├── models/segmentation/               # Cityscapes PyTorch Dataset & training preprocessing
│   ├── inference/
│   │   ├── segmentation/                  # SegFormer-B2 loader (auto-detect) + PyTorch/ONNX predictor
│   │   ├── depth/                         # Depth Anything V2 Metric loader + PyTorch/ONNX predictor
│   │   └── pipeline/                      # Frame processor, metric object analysis, fusion, runner
│   ├── api/
│   │   ├── main.py                        # FastAPI app, static mounts, optional warmup lifespan
│   │   ├── routes.py                      # /api/health, /api/predict, /api/result/{media_id}
│   │   ├── schemas.py                     # Pydantic response contracts
│   │   ├── services/inference_service.py  # Singleton MediaProcessor service wrapper
│   │   └── utils/file_utils.py            # Image upload validation and persistence
│   ├── web/                               # HTML template, Bootstrap UI, safe DOM JS & CSS
│   └── utils/image_io.py                  # RGB image loading and annotation helpers
├── tests/
│   ├── conftest.py                        # Session fixtures for checkpoints & synthetic scenes
│   ├── unit/                              # Config, runtime, loader, parity, object analysis tests
│   ├── integration/                       # FastAPI contract + real image/video pipeline tests
│   └── performance/                       # Warm-vs-cold latency & RSS stability tests
├── .env.example                           # Documented environment defaults
├── pyproject.toml                         # Build metadata, lean CPU deps, pytest & ruff config
└── uv.lock                                # Locked reproducible dependency graph
```

## 2. End-to-End Inference Pipeline

```mermaid
flowchart LR
    Input["Input RGB Image (H x W x 3)"] --> SegPre["Seg Preprocess (ImageNet norm, 512x1024 or 384x768)"]
    Input --> DepthPre["Depth Preprocess (DPT bicubic, multiple of 14)"]

    SegPre --> SegORT["SegFormer-B2 mit_b2 (ONNX Runtime CPU, ORT_ENABLE_ALL)"]
    DepthPre --> DepthPT["Depth Anything V2 Metric Outdoor Small (PyTorch CPU, fused SDPA)"]

    SegORT --> SegPost["Nearest Resize -> Mask (0..18) + Color Mask (clean 255, preserve sidewalk=1)"]
    DepthPT --> DepthPost["Bicubic Resize -> Metric Depth (0..80m) + INFERNO Heatmap (near=bright)"]

    SegPost --> ObjAnalysis["Connected Components (7 salient classes, area>=200, y<=0.85H) -> Median Distance (m)"]
    DepthPost --> ObjAnalysis

    Input --> Fusion["Single-Pass Fusion Overlay (alpha=0.4) + Distance Labels"]
    SegPost --> Fusion
    ObjAnalysis --> Fusion

    Fusion --> Outputs["Outputs: segmentation.png, depth.png, fusion.png + JSON object_distances"]
```

## 3. Heterogeneous CPU Inference Strategy

Training and deployment are cleanly decoupled:

- **Training (Cloud GPU):** `SegFormer-B2` (`smp.Segformer(encoder_name="mit_b2", decoder_segmentation_channels=256, classes=19)`) was trained on Kaggle 2x Tesla T4 GPUs using PyTorch DDP with `SyncBatchNorm` and EMA weights.
- **Inference (Local CPU-Only):** Empirical benchmarking on the target 8-core AMD Ryzen 7 4700U (x86_64 AVX2, 6.63 GB RAM) revealed that different architectures peak on different CPU runtimes:
  - **SegFormer-B2 (`SEG_BACKEND=auto` -> ONNX Runtime CPU):** Exported to `checkpoints/segformer_b2.onnx` (opset 18, dynamic batch/H/W axes divisible by 32). ONNX Runtime CPU delivers **`1.59x` speedup** at `512x1024` (`1,190.4 ms` vs `1,893.4 ms`) with **`100.00%` argmax parity** against PyTorch.
  - **Depth Anything V2 Metric Outdoor Small (`DEPTH_BACKEND=auto` -> PyTorch CPU):** PyTorch 2.16 CPU's fused `scaled_dot_product_attention` (SDPA) and oneDNN kernels run **`1.88x` faster** at `518x518` (`621.5 ms` vs `1,168.9 ms`) and **`1.69x` faster** at `392x392` (`318.7 ms` vs `537.7 ms`) than unfused ONNX Runtime attention graphs. Explicit `DEPTH_BACKEND=onnx` remains fully supported via `checkpoints/depth_anything_v2_metric_outdoor_small.onnx` (opset 18, dynamic multiples of 14, `MAE = 6e-6 m`, `Pearson r = 1.000000`).

### CPU Threading & Contention Elimination

Configured centrally in `src/traffic_scene/core/runtime.py`:

1. **`CPU_NUM_THREADS=4`:** On dual-CCX 8-core Ryzen 7 4700U (two 4-core CCX clusters sharing separate L3 caches under a 15W mobile TDP), 4 intra-op threads remain inside one CCX L3 cache and sustain higher boost clocks (`1,983 ms` combined vs `4,309 ms` at 8 threads).
2. **`cv2.setNumThreads(1)`:** Prevents OpenCV preprocessing/connected-components from spawning competing worker pools alongside PyTorch/ORT.
3. **`session.intra_op.allow_spinning = "0"` & `session.inter_op.allow_spinning = "0"`:** Disables ONNX Runtime worker thread spin-waiting after `session.run()` finishes. Without this setting, ORT spin-wait threads contended with PyTorch OpenMP threads during handoff to Depth Anything V2, causing multi-second scheduler convoying (`quality` p95 dropped from `9,118.6 ms` to **`1,832.0 ms`** once disabled).
4. **`ORT_SEQUENTIAL` + `inter_op_num_threads = 1` + `ORT_ENABLE_ALL`:** Maximizes intra-operator vectorization without graph-level thread oversubscription.

## 4. Model Lifecycle & Singleton Execution

- **`MediaProcessor`** (`src/traffic_scene/inference/pipeline/media_processor.py`) guards one-time model initialization with double-checked `threading.Lock` in `load_models()`. Subsequent image/video calls reuse the already-loaded `SegmentationPredictor` and `DepthPredictor` with `< 1 ms` check overhead.
- **`InferenceService`** (`src/traffic_scene/api/services/inference_service.py`) holds a single `MediaProcessor` instance across all FastAPI requests. Models load lazily on the first `/api/predict` request by default (`WARMUP_ON_STARTUP=false`) so `/api/health` and unit tests remain instant; setting `WARMUP_ON_STARTUP=true` triggers preloading inside the FastAPI `lifespan` hook.
- **`run_scene_understanding_pipeline`** (`src/traffic_scene/inference/pipeline/runner.py`) reuses cached `MediaProcessor` instances via `get_cached_media_processor(...)` keyed by `(segmentation_model_path, depth_model_id, device)`.

## 5. Scene Fusion & Metric Object Distance Analysis

1. **Mask Hygiene (`frame_processor.py`):** `clean_segmentation_mask()` neutralizes Cityscapes void label `255` without erasing class ID `1` (`sidewalk`), preserving all 19 valid semantic categories.
2. **Single-Pass Fusion (`visualization.py`):** `build_fusion_overlay()` blends the original RGB image directly with the unblended RGB `color_mask` once (`alpha = 0.4`), avoiding washed-out double blending.
3. **Metric Proximity Analysis (`object_analysis.py`):**
   - Tracks 7 salient traffic classes: `person`, `rider`, `car`, `truck`, `bus`, `motorcycle`, `bicycle`.
   - Extracts 8-connected components with area `>= 200` pixels and centroid `y <= 0.85 * H` (excluding ego-vehicle hood regions at the bottom edge of the frame).
   - Computes per-object `median_depth` and `mean_depth` directly in **meters** (`distance_unit = "meters"`).
   - Classifies proximity using configurable physical thresholds:
     - **`near`**: `< 10.0 m` (`DEPTH_NEAR_MAX_METERS`)
     - **`medium`**: `10.0 m <= d < 25.0 m` (`DEPTH_MEDIUM_MAX_METERS`)
     - **`far`**: `>= 25.0 m`
   - Sorts detections from closest to farthest and formats overlay tags as `Class #N (Proximity, X.Xm)` (e.g., `Car #1 (Near, 7.2m)`).

## 6. REST API Contract

Served by FastAPI (`src/traffic_scene/api/main.py` and `routes.py`) with strict Pydantic v2 response models (`src/traffic_scene/api/schemas.py`):

| Method & Endpoint | Request | Response Schema | Notes |
| --- | --- | --- | --- |
| `GET /` | None | `text/html` | Web demo UI rendering input preview, fusion overlay, segmentation, metric depth map, and detected objects table (DOM-safe, no `innerHTML`) |
| `GET /api/health` | None | `HealthResponse` (`{"status": "ok"}`) | Liveness check without triggering model load |
| `POST /api/predict` | `multipart/form-data` (`file`) | `PredictResponse` | Accepts valid images only (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`); rejects videos, empty, or corrupted payloads with HTTP `400` |
| `GET /api/result/{media_id}` | Path param `media_id` | `PredictResponse` | Returns cached prediction including `outputs` URLs, serialized `object_distances` (in meters), and `latency_ms`; HTTP `404` if unknown |

Example `PredictResponse` payload:

```json
{
  "media_id": "a1b2c3d4e5f6",
  "media_type": "image",
  "input_url": "/uploads/frame_uuid.png",
  "outputs": {
    "segmentation": "/outputs/a1b2c3d4e5f6/frame_uuid_segmentation.png",
    "depth": "/outputs/a1b2c3d4e5f6/frame_uuid_depth.png",
    "fusion": "/outputs/a1b2c3d4e5f6/frame_uuid_fusion.png"
  },
  "object_distances": [
    {
      "class_name": "car",
      "object_index": 1,
      "pixel_count": 4820,
      "median_depth": 7.2,
      "mean_depth": 7.45,
      "distance_label": "near",
      "distance_unit": "meters",
      "centroid_x": 640.0,
      "centroid_y": 420.5,
      "display_label": "Car #1 (Near, 7.2m)"
    }
  ],
  "latency_ms": 1817.6
}
```

## 7. Environment Configuration Reference

All runtime knobs are managed via `Settings` (`src/traffic_scene/core/config.py`) and documented in `.env.example`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SEG_MODEL_PATH` | `checkpoints/best_segformer_b2_model.pth` | PyTorch SegFormer-B2 checkpoint (auto-detects legacy U-Net too) |
| `SEG_ONNX_PATH` | `checkpoints/segformer_b2.onnx` | Exported SegFormer-B2 ONNX graph |
| `SEG_BACKEND` | `auto` | `auto` (prefers ONNX on CPU), `onnx`, or `pytorch` |
| `SEG_INPUT_HEIGHT` / `SEG_INPUT_WIDTH` | `512` / `1024` | Segmentation inference size (`384` / `768` for Fast CPU profile) |
| `DEPTH_MODEL_ID` | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` | Hugging Face metric depth model ID |
| `DEPTH_ONNX_PATH` | `checkpoints/depth_anything_v2_metric_outdoor_small.onnx` | Optional exported depth ONNX graph |
| `DEPTH_BACKEND` | `auto` | `auto` (prefers PyTorch CPU fused SDPA), `pytorch`, or `onnx` |
| `DEPTH_INPUT_SIZE` | `518` | DINOv2 ViT-S/14 base size (divisible by 14; `392` for Fast CPU profile) |
| `DEPTH_NEAR_MAX_METERS` / `DEPTH_MEDIUM_MAX_METERS` / `DEPTH_MAX_METERS` | `10.0` / `25.0` / `80.0` | Physical proximity bands and clamp ceiling in meters |
| `INFERENCE_DEVICE` | `cpu` | `cpu`, `auto`, or `cuda` |
| `CPU_NUM_THREADS` | `4` | Intra-op threads (`0` auto-detects physical cores) |
| `WARMUP_ON_STARTUP` | `false` | Pre-load models during FastAPI lifespan startup |
| `HOST` / `PORT` / `DEBUG` | `0.0.0.0` / `8000` / `false` | Uvicorn web server configuration |
