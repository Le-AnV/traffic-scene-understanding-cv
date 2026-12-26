# SegFormer-B2 Semantic Segmentation Training Report

All metrics and configuration values in this report are sourced directly from `artifacts/segformer_b2_metrics.json` (Kaggle Version 16 run, `ddp_2gpu`).

## 1. Architecture & Training Configuration

To replace the legacy ResNet34 U-Net baseline (which plateaued around `~0.69` mIoU at both 50 and 85 epochs), we trained **SegFormer-B2** (`mit_b2` hierarchical Transformer encoder paired with a lightweight 256-channel All-MLP decoder) on the 19-class Cityscapes benchmark.

| Setting | Value |
| --- | --- |
| Architecture | `smp.Segformer(encoder_name="mit_b2", encoder_weights="imagenet", decoder_segmentation_channels=256, classes=19)` |
| Total Parameters | **24,726,995** (`24.73M`) |
| Training Hardware | Kaggle 2x NVIDIA Tesla T4 (`ddp_2gpu` with `SyncBatchNorm`) |
| Batch Size | `micro_batch_size = 4` per GPU (effective global `batch_size = 8`), `val_batch_size = 8` |
| Input Resolution | Train crop `512 x 1024`; validation single-scale `512 x 1024`; sliding-window eval on native `1024 x 2048` |
| Multi-Scale & Crop Strategy | Scale range `[0.5, 2.0]` (crop-before-upscale), `cat_max_ratio = 0.75` (`crop_max_tries = 10`), rare-class crop preference over 11 minority classes (`wall`, `fence`, `pole`, `traffic light`, `traffic sign`, `rider`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`) |
| Photometric / Geometric Augmentations | `HorizontalFlip`, `ColorJitter`, `RandomGamma`, `GaussianBlur` |
| Loss Function (FP32) | **`0.7 * CrossEntropyLoss(ignore_index=255, label_smoothing=0.0) + 0.3 * Multiclass DiceLoss(smooth=1.0)`** |
| Optimizer | Differential `AdamW`: `backbone_lr = 6e-5`, `decoder_lr = 6e-4`, `weight_decay = 0.01` (`0.0` on norm/bias), `grad_clip_norm = 1.0` |
| LR Schedule | `warmup_epochs = 3` + polynomial decay (`poly_power = 0.9`, `min_lr_ratio = 0.01`, planned 80 epochs) |
| Model EMA | Enabled (`ema_decay = 0.999`) |
| Early Stopping | `patience = 15`, `min_epoch = 35`, `min_delta = 0.0005` -> triggered at **Epoch 75** (`early_stopping_epoch_75`) |
| Best Checkpoint | **Epoch 61 (EMA)** — `best_val_miou_512x1024 = 0.756928` |
| Training Wall Time | `5.30 hours` across 75 epochs (`19,088.6 s`, `~5.32 hours` including final evaluations); peak GPU0 VRAM `8,223 MB` |

## 2. Quantitative Results vs. Legacy U-Net Baseline

| Model & Evaluation Protocol | Eval Resolution | Val mIoU | Val Pixel Acc | Notes |
| --- | --- | ---: | ---: | --- |
| Legacy U-Net (`resnet34`, 50–85 epochs) | `512 x 1024` | `~0.69` | — | Previous repository baseline (plateaued) |
| **SegFormer-B2 (Epoch 61 EMA) — Single-Scale** | `512 x 1024` | **0.7569** (`0.756926`) | **0.9541** (`0.954112`) | Eval loss `0.1728` (CE `0.1493`, Dice `0.2276`) |
| **SegFormer-B2 (Epoch 61 EMA) — Upsampled to Native GT** | `512 x 1024` -> `1024 x 2048` | **0.7568** (`0.756811`) | **0.9540** (`0.954046`) | Minimal degradation (`-0.0001` mIoU) against full-res GT |
| **SegFormer-B2 (Epoch 61 EMA) — Sliding Window** | `512 x 1024` tiles, stride `384 x 768` on `1024 x 2048` | **0.7994** (`0.799355`) | **0.9630** (`0.963043`) | `+0.0424` mIoU over single-scale; `395.01 ms/image` on Tesla T4 |

### Single-GPU Tesla T4 Reference Latency (`512 x 1024`, Batch Size 1)

- **FP16 (AMP):** `43.24 ms` (`23.13 FPS`)
- **FP32:** `74.01 ms` (`13.51 FPS`)

*(See [Depth Model Evaluation & CPU Benchmarks](depth-evaluation.md) for local CPU-only AMD Ryzen 7 4700U PyTorch vs ONNX Runtime latency.)*

## 3. Per-Class Validation IoU (All 19 Cityscapes Classes)

| ID | Class | Single-Scale (`512x1024`) | Upsampled (`1024x2048`) | Sliding-Window (`1024x2048`) | SW vs SS Gain |
| --: | --- | ---: | ---: | ---: | ---: |
| 0 | `road` | 0.9791 | 0.9789 | **0.9834** | +0.0042 |
| 1 | `sidewalk` | 0.8285 | 0.8274 | **0.8638** | +0.0353 |
| 2 | `building` | 0.9140 | 0.9140 | **0.9276** | +0.0136 |
| 3 | `wall` | **0.6189** | 0.6185 | 0.5911 | -0.0278 |
| 4 | `fence` | 0.5592 | 0.5583 | **0.6486** | +0.0894 |
| 5 | `pole` | 0.5267 | 0.5303 | **0.6441** | +0.1175 |
| 6 | `traffic light` | 0.6388 | 0.6402 | **0.7311** | +0.0923 |
| 7 | `traffic sign` | 0.7195 | 0.7182 | **0.7935** | +0.0740 |
| 8 | `vegetation` | 0.9134 | 0.9135 | **0.9275** | +0.0141 |
| 9 | `terrain` | 0.6274 | 0.6268 | **0.6562** | +0.0288 |
| 10 | `sky` | 0.9404 | 0.9405 | **0.9514** | +0.0110 |
| 11 | `person` | 0.7679 | 0.7680 | **0.8261** | +0.0582 |
| 12 | `rider` | 0.5840 | 0.5842 | **0.6288** | +0.0448 |
| 13 | `car` | 0.9362 | 0.9355 | **0.9521** | +0.0159 |
| 14 | `truck` | 0.8269 | 0.8268 | **0.8582** | +0.0313 |
| 15 | `bus` | 0.8669 | 0.8667 | **0.8967** | +0.0297 |
| 16 | `train` | 0.7859 | 0.7854 | **0.8335** | +0.0476 |
| 17 | `motorcycle` | 0.6207 | 0.6206 | **0.6886** | +0.0679 |
| 18 | `bicycle` | 0.7270 | 0.7258 | **0.7855** | +0.0585 |
| — | **Mean (mIoU)** | **0.7569** | **0.7568** | **0.7994** | **+0.0424** |

**Key Takeaways:**
- Large structural and vehicle classes exceed `0.91–0.98` IoU even at single-scale `512x1024` (`road 0.9791`, `sky 0.9404`, `car 0.9362`, `building 0.9140`, `vegetation 0.9134`).
- Sliding-window evaluation at native `1024x2048` yields its largest gains on thin and distant objects (`pole +0.1175`, `traffic light +0.0923`, `fence +0.0894`, `traffic sign +0.0740`, `motorcycle +0.0679`, `bicycle +0.0585`, `person +0.0582`), confirming that fine spatial detail is the primary bottleneck at `512x1024`.

## 4. Convergence & Generalization Analysis

| Milestone | Train Loss | Val EMA Loss | Val Raw Loss | Overfit Gap (Val - Train) | Train mIoU | Val EMA mIoU | Val Raw mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch 1 | 0.8471 | 0.3608 | 0.3538 | -0.4933 | 0.2797 | 0.4635 | 0.4820 |
| Epoch 60 | 0.1422 | 0.1693 | 0.1722 | +0.0270 | 0.8188 | 0.7566 | 0.7544 |
| **Epoch 61 (Best EMA)** | **0.1416** | **0.1692** | **0.1713** | **+0.0277** | **0.8218** | **0.7569** | **0.7540** |
| Epoch 74 | 0.1343 | 0.1697 | 0.1709 | +0.0354 | 0.8286 | 0.7560 | 0.7539 |
| Epoch 75 (Early Stop) | 0.1350 | 0.1697 | 0.1714 | +0.0348 | 0.8308 | 0.7556 | 0.7531 |

- **EMA Stabilization:** At Epoch 61, EMA weights outperformed raw weights by `+0.0030` mIoU (`0.7569` vs `0.7540`) with lower validation loss (`0.1692` vs `0.1713`).
- **No Overfitting Collapse:** Across the final 15 epochs (Epoch 61 to Epoch 75), validation EMA loss remained virtually flat (`0.1692 -> 0.1697`, only `+0.0005` drift) while the overfit gap stayed tightly bounded (`+0.0277 -> +0.0348`), confirming clean convergence when early stopping triggered.

## 5. Training Curves & Qualitative Validation Predictions

![SegFormer-B2 Training Curves](figures/training_curves.png)

![SegFormer-B2 Sample Validation Predictions](figures/sample_predictions.png)
