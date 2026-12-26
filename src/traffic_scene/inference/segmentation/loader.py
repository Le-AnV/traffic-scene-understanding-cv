"""Checkpoint loader with automatic architecture detection for segmentation models."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import segmentation_models_pytorch as smp
import torch

from traffic_scene.inference.segmentation.config import (
    DEFAULT_MODEL_PATH,
    NUM_CITYSCAPES_CLASSES,
)

logger = logging.getLogger(__name__)

_STATE_DICT_PREFIXES = ("module.", "_orig_mod.")


@dataclass(frozen=True, slots=True)
class SegmentationModelConfig:
    """Architecture metadata extracted from a segmentation checkpoint."""

    arch: str = "Segformer"
    encoder_name: str = "mit_b2"
    in_channels: int = 3
    classes: int = NUM_CITYSCAPES_CLASSES
    decoder_segmentation_channels: int = 256


def strip_state_dict_prefixes(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Strip wrapper prefixes such as ``module.`` or ``_orig_mod.`` from keys."""
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in _STATE_DICT_PREFIXES:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        cleaned[new_key] = value
    return cleaned


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Extract and normalize a model state dict from a loaded checkpoint object."""
    if isinstance(checkpoint, Mapping):
        for candidate_key in ("model_state_dict", "state_dict", "model"):
            candidate = checkpoint.get(candidate_key)
            if isinstance(candidate, Mapping):
                return strip_state_dict_prefixes(candidate)

        if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return strip_state_dict_prefixes(checkpoint)

    raise ValueError(
        "Unsupported checkpoint format: expected a state_dict or a mapping containing "
        "'model_state_dict', 'state_dict', or 'model'."
    )


def infer_model_config(
    checkpoint: Mapping[str, Any],
    state_dict: Mapping[str, torch.Tensor] | None = None,
) -> SegmentationModelConfig:
    """Detect segmentation model architecture from checkpoint metadata or state dict keys.

    Checks ``checkpoint["model_config"]`` first. If metadata is absent, inspects
    parameter keys to distinguish SegFormer (``mit_*`` patch embeddings) from legacy
    ResNet34 U-Net checkpoints.
    """
    raw_config = checkpoint.get("model_config") if isinstance(checkpoint, Mapping) else None
    if isinstance(raw_config, Mapping):
        arch = str(
            raw_config.get("arch")
            or raw_config.get("architecture")
            or raw_config.get("model_name")
            or "Segformer"
        )
        encoder_name = str(
            raw_config.get("encoder_name")
            or ("mit_b2" if arch.lower() == "segformer" else "resnet34")
        )
        in_channels = int(raw_config.get("in_channels", 3))
        classes = int(raw_config.get("classes", NUM_CITYSCAPES_CLASSES))
        decoder_channels = int(raw_config.get("decoder_segmentation_channels", 256))
        return SegmentationModelConfig(
            arch=arch,
            encoder_name=encoder_name,
            in_channels=in_channels,
            classes=classes,
            decoder_segmentation_channels=decoder_channels,
        )

    # Legacy checkpoint without model_config: inspect weight key patterns
    keys = state_dict.keys() if state_dict is not None else ()
    if any(k.startswith("encoder.patch_embed1.") for k in keys):
        return SegmentationModelConfig(
            arch="Segformer",
            encoder_name="mit_b2",
            in_channels=3,
            classes=NUM_CITYSCAPES_CLASSES,
            decoder_segmentation_channels=256,
        )

    return SegmentationModelConfig(
        arch="Unet",
        encoder_name="resnet34",
        in_channels=3,
        classes=NUM_CITYSCAPES_CLASSES,
    )


def build_segmentation_model(config: SegmentationModelConfig) -> torch.nn.Module:
    """Instantiate an SMP segmentation architecture without downloading pretrained weights."""
    arch_normalized = config.arch.strip().lower()
    if arch_normalized == "segformer":
        return smp.Segformer(
            encoder_name=config.encoder_name,
            encoder_weights=None,
            in_channels=config.in_channels,
            classes=config.classes,
            decoder_segmentation_channels=config.decoder_segmentation_channels,
        )

    if arch_normalized in {"unet", "u-net"}:
        return smp.Unet(
            encoder_name=config.encoder_name,
            encoder_weights=None,
            in_channels=config.in_channels,
            classes=config.classes,
        )

    raise ValueError(f"Unsupported segmentation architecture: {config.arch!r}")


def load_segmentation_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: torch.device | None = None,
) -> torch.nn.Module:
    """Load a segmentation model from a PyTorch checkpoint with architecture auto-detection.

    Supports SegFormer-B2 (``mit_b2``, ``decoder_segmentation_channels=256``, 19 classes)
    as well as legacy ResNet34 U-Net checkpoints. Strips optional ``module.`` /
    ``_orig_mod.`` state-dict prefixes and returns the model in ``eval()`` mode.

    Args:
        model_path: Path to the ``.pth`` checkpoint file.
        device: Target PyTorch device. Defaults to CPU when omitted.

    Returns:
        Loaded segmentation ``torch.nn.Module`` in evaluation mode.
    """
    checkpoint_path = Path(model_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Segmentation checkpoint not found: {checkpoint_path}")

    target_device = device or torch.device("cpu")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=target_device,
        weights_only=False,
    )

    state_dict = extract_state_dict(checkpoint)
    model_config = infer_model_config(
        checkpoint if isinstance(checkpoint, Mapping) else {},
        state_dict=state_dict,
    )

    model = build_segmentation_model(model_config)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(target_device)
    model.eval()

    logger.info(
        "Loaded %s (%s) segmentation model from %s on device %s",
        model_config.arch,
        model_config.encoder_name,
        checkpoint_path,
        target_device,
    )
    return model
