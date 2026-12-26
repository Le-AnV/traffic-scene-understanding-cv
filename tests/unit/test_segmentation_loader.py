"""Unit and parity tests for SegFormer-B2 loading, PyTorch/ONNX backends, and auto selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
import segmentation_models_pytorch as smp
import torch

from traffic_scene.inference.segmentation.config import NUM_CITYSCAPES_CLASSES
from traffic_scene.inference.segmentation.loader import (
    infer_model_config,
    load_segmentation_model,
    strip_state_dict_prefixes,
)
from traffic_scene.inference.segmentation.predictor import (
    SegmentationPredictor,
    resolve_segmentation_backend,
)


def test_strip_state_dict_prefixes() -> None:
    """strip_state_dict_prefixes removes DDP module. and torch.compile _orig_mod. prefixes."""
    raw = {
        "module.encoder.weight": torch.zeros(1),
        "_orig_mod.decoder.bias": torch.ones(1),
        "module._orig_mod.head.weight": torch.zeros(1),
        "plain.weight": torch.ones(1),
    }
    cleaned = strip_state_dict_prefixes(raw)
    assert set(cleaned.keys()) == {
        "encoder.weight",
        "decoder.bias",
        "head.weight",
        "plain.weight",
    }


def test_infer_model_config_segformer_and_legacy_unet() -> None:
    """Architecture detection identifies SegFormer-B2 metadata and falls back to ResNet34 U-Net."""
    segformer_cfg = infer_model_config(
        {
            "model_config": {
                "arch": "Segformer",
                "encoder_name": "mit_b2",
                "in_channels": 3,
                "classes": 19,
                "decoder_segmentation_channels": 256,
            }
        }
    )
    assert segformer_cfg.arch == "Segformer"
    assert segformer_cfg.encoder_name == "mit_b2"
    assert segformer_cfg.decoder_segmentation_channels == 256
    assert segformer_cfg.classes == 19

    # Infer SegFormer from state dict keys when model_config is absent
    inferred_segformer = infer_model_config(
        {},
        state_dict={"encoder.patch_embed1.proj.weight": torch.zeros(1)},
    )
    assert inferred_segformer.arch == "Segformer"
    assert inferred_segformer.encoder_name == "mit_b2"

    # Fallback to legacy ResNet34 U-Net
    legacy_unet = infer_model_config(
        {},
        state_dict={"encoder.conv1.weight": torch.zeros(1)},
    )
    assert legacy_unet.arch == "Unet"
    assert legacy_unet.encoder_name == "resnet34"
    assert legacy_unet.classes == 19


def test_load_legacy_unet_checkpoint_with_module_prefix(tmp_path: Path) -> None:
    """Loader handles legacy U-Net checkpoints wrapped with DataParallel 'module.' prefix."""
    unet = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=19)
    prefixed_state = {f"module.{k}": v for k, v in unet.state_dict().items()}
    ckpt_path = tmp_path / "legacy_unet.pth"
    torch.save({"model_state_dict": prefixed_state}, ckpt_path)

    loaded = load_segmentation_model(ckpt_path, device=torch.device("cpu"))
    assert isinstance(loaded, smp.Unet)
    assert not loaded.training


def test_resolve_segmentation_backend(tmp_path: Path) -> None:
    """Auto backend selects ONNX on CPU when present and falls back to PyTorch when absent."""
    existing_onnx = tmp_path / "model.onnx"
    existing_onnx.write_bytes(b"dummy")
    missing_onnx = tmp_path / "missing.onnx"

    cpu = torch.device("cpu")
    assert resolve_segmentation_backend("auto", existing_onnx, cpu) == "onnx"
    assert resolve_segmentation_backend("auto", missing_onnx, cpu) == "pytorch"
    assert resolve_segmentation_backend("pytorch", existing_onnx, cpu) == "pytorch"
    assert resolve_segmentation_backend("onnx", existing_onnx, cpu) == "onnx"

    with pytest.raises(FileNotFoundError, match="ONNX backend requested"):
        resolve_segmentation_backend("onnx", missing_onnx, cpu)

    with pytest.raises(ValueError, match="Unsupported segmentation backend"):
        resolve_segmentation_backend("invalid", existing_onnx, cpu)  # type: ignore[arg-type]


def test_load_real_segformer_b2_checkpoint(seg_checkpoint_path: Path) -> None:
    """Real Kaggle v16 SegFormer-B2 checkpoint loads into smp.Segformer in eval mode."""
    model = load_segmentation_model(seg_checkpoint_path, device=torch.device("cpu"))
    assert isinstance(model, smp.Segformer)
    assert not model.training


def test_onnx_model_graph_is_valid(seg_onnx_path: Path) -> None:
    """Exported SegFormer-B2 ONNX graph passes onnx.checker validation."""
    onnx_model = onnx.load(str(seg_onnx_path))
    onnx.checker.check_model(onnx_model)


def test_auto_backend_selection_with_real_artifacts(
    seg_checkpoint_path: Path,
    seg_onnx_path: Path,
    tmp_path: Path,
) -> None:
    """SegmentationPredictor(backend='auto') chooses ONNX when present and PyTorch otherwise."""
    auto_onnx = SegmentationPredictor(
        model_path=seg_checkpoint_path,
        onnx_path=seg_onnx_path,
        backend="auto",
        device="cpu",
    )
    assert auto_onnx.backend == "onnx"

    auto_pytorch = SegmentationPredictor(
        model_path=seg_checkpoint_path,
        onnx_path=tmp_path / "does_not_exist.onnx",
        backend="auto",
        device="cpu",
    )
    assert auto_pytorch.backend == "pytorch"


def test_pytorch_and_onnx_segformer_parity_and_outputs(
    seg_checkpoint_path: Path,
    seg_onnx_path: Path,
    synthetic_traffic_image: np.ndarray,
) -> None:
    """PyTorch CPU and ONNX Runtime CPU predictions match closely at 512x1024 and 384x768."""
    pt_predictor = SegmentationPredictor(
        model_path=seg_checkpoint_path,
        onnx_path=seg_onnx_path,
        backend="pytorch",
        device="cpu",
        input_size=(512, 1024),
    )
    ort_predictor = SegmentationPredictor(
        model_path=seg_checkpoint_path,
        onnx_path=seg_onnx_path,
        backend="onnx",
        device="cpu",
        input_size=(512, 1024),
    )

    for resolution in ((512, 1024), (384, 768)):
        pt_logits = pt_predictor.predict_logits(synthetic_traffic_image, input_size=resolution)
        ort_logits = ort_predictor.predict_logits(synthetic_traffic_image, input_size=resolution)

        expected_shape = (1, NUM_CITYSCAPES_CLASSES, resolution[0], resolution[1])
        assert pt_logits.shape == expected_shape
        assert ort_logits.shape == expected_shape

        max_abs_diff = float(np.abs(pt_logits - ort_logits).max())
        pt_mask = np.argmax(pt_logits, axis=1)[0]
        ort_mask = np.argmax(ort_logits, axis=1)[0]
        agreement = float((pt_mask == ort_mask).mean())

        assert pt_mask.shape == resolution
        assert ort_mask.shape == resolution
        assert int(pt_mask.min()) >= 0
        assert int(pt_mask.max()) < NUM_CITYSCAPES_CLASSES
        assert int(ort_mask.min()) >= 0
        assert int(ort_mask.max()) < NUM_CITYSCAPES_CLASSES
        assert max_abs_diff < 1e-3, f"max_abs_diff too high at {resolution}: {max_abs_diff}"
        assert agreement > 0.999, f"argmax agreement too low at {resolution}: {agreement:.6f}"

    # Verify full postprocessed SegmentationResult restores original image HxW
    result = ort_predictor.predict(synthetic_traffic_image, input_size=(384, 768))
    orig_h, orig_w = synthetic_traffic_image.shape[:2]
    assert result.mask.shape == (orig_h, orig_w)
    assert result.color_mask.shape == (orig_h, orig_w, 3)
    assert result.overlay.shape == (orig_h, orig_w, 3)
    assert int(result.mask.max()) < NUM_CITYSCAPES_CLASSES
