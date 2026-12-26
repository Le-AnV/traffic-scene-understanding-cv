# Problem Definition

## 1. Objective

**Traffic Scene Understanding** is a monocular computer-vision system that extracts dense semantic structure and metric spatial proximity from single street-level RGB images on CPU-only hardware. Given a front-facing driving frame, the system produces:

1. **Pixel-level semantic segmentation** across the 19 standard Cityscapes urban scene classes (road, sidewalk, vehicles, pedestrians, traffic signals, etc.).
2. **Dense metric depth estimation** directly in physical **meters** (`0–80 m` outdoor range), accompanied by an INFERNO depth heatmap where closer surfaces appear brighter.
3. **Object-level metric distance analysis and scene fusion**, identifying salient road users (`person`, `rider`, `car`, `truck`, `bus`, `motorcycle`, `bicycle`), filtering ego-vehicle hood artifacts and small noise fragments, estimating median and mean distances in meters, classifying proximity (`Near`, `Medium`, `Far`), and rendering a crisp single-pass annotated overlay.

## 2. Datasets & Model Provenance

### Semantic Segmentation: Cityscapes

Semantic segmentation models are trained and evaluated on the **Cityscapes** dataset (Cordts et al., CVPR 2016):

| Property | Specification |
| --- | --- |
| Domain | Urban street scenes across 50 European cities |
| Native resolution | `1024 x 2048` RGB |
| Splits | 2,975 finely annotated train / 500 val / 1,525 test images |
| Label schema | 19 evaluation `trainIds` (`0..18`); void/unlabeled pixels mapped to `ignore_index = 255` |

The 19 evaluation classes are:
`0: road`, `1: sidewalk`, `2: building`, `3: wall`, `4: fence`, `5: pole`, `6: traffic light`, `7: traffic sign`, `8: vegetation`, `9: terrain`, `10: sky`, `11: person`, `12: rider`, `13: car`, `14: truck`, `15: bus`, `16: train`, `17: motorcycle`, `18: bicycle`.

### Monocular Metric Depth: Depth Anything V2 Metric Outdoor Small

Monocular depth estimation uses the pretrained Hugging Face checkpoint **`depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`** (Yang et al., NeurIPS 2024; DINOv2 ViT-S/14 backbone, ~24.8M parameters, `depth_estimation_type = "metric"`, `max_depth = 80.0 m`):

- Trained by the authors using pseudo-labeled large-scale images distilled from a teacher model and fine-tuned on synthetic **Virtual KITTI 2** metric depth for outdoor driving scale (`0–80 m`).
- Deployed zero-shot in this project without local retraining or fine-tuning.
- **No local KITTI evaluation dataset is bundled in this repository.** Published KITTI Eigen validation metrics are cited strictly as literature reference alongside our locally measured CPU benchmarks and PyTorch-vs-ONNX parity checks (see [Depth Evaluation](depth-evaluation.md)).

## 3. Evaluation Metrics

| Component | Metrics |
| --- | --- |
| Semantic Segmentation (Cityscapes Val) | Mean Intersection-over-Union (**mIoU**), Pixel Accuracy (**PA**), per-class IoU across all 19 classes — evaluated at single-scale `512x1024`, upsampled `1024x2048`, and sliding-window `1024x2048` |
| Metric Depth (Published Reference) | Absolute Relative Error (**AbsRel**), Root Mean Squared Error (**RMSE** in meters), threshold accuracy ($\delta_1 < 1.25$) |
| Metric Depth (Local Verification) | PyTorch vs ONNX Runtime parity (**MAE** in meters, **RMSE** in meters, **AbsRel**, **Pearson $r$**), heatmap monotonicity (closer = brighter) |
| Runtime & Deployment (Local CPU) | Cold model load time (ms), warm per-frame mean / p50 / p95 latency (ms), effective throughput (FPS), peak RSS memory (MiB), and warm-loop RSS delta across repeated frames |

## 4. Scope Boundaries & Operational Assumptions

| Dimension | Supported Scope | Explicit Non-Goals / Constraints |
| --- | --- | --- |
| **Web UI & REST API** | Single-image upload & synchronous analysis (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`) | Video upload over HTTP is intentionally disabled (`HTTP 400`) to avoid blocking web workers on CPU |
| **CLI Pipeline (`scripts/predict.py`)** | Single images and **offline batch video** (`.mp4`, `.avi`, `.mov`, `.mkv` -> `*_fusion_output.mp4`) | Not intended for 30 FPS live camera streaming on a mobile CPU |
| **Training vs Inference Hardware** | Cloud GPU training (Kaggle 2x Tesla T4 DDP) + lean **CPU-only inference** (x86_64 AVX2, zero CUDA wheels) | No runtime GPU dependency required for deployment |
| **Depth Calibration** | Monocular metric estimates in meters (`0–80 m`) with fixed proximity bands (`< 10 m` Near, `10–25 m` Medium, `>= 25 m` Far) | Not a safety-critical ADAS sensor replacement; no LiDAR/stereo calibration or multi-frame tracking |
| **Real-Time Expectations** | Verified `0.55 FPS` (Quality profile) to `1.02 FPS` (Fast CPU profile) on AMD Ryzen 7 4700U (15W mobile CPU) | Interactive single-image inspection and offline video rendering, not real-time 30 FPS video |

## 5. Related Documentation

- [System Architecture](architecture.md)
- [SegFormer-B2 Training Report](training-report.md)
- [Depth Model Evaluation & CPU Benchmarks](depth-evaluation.md)
