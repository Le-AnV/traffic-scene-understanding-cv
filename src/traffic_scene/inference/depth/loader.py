"""Model loader for MiDaS monocular depth estimation."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

from traffic_scene.inference.depth.config import DEFAULT_MODEL_NAME, DEFAULT_MODEL_PATH

logger = logging.getLogger(__name__)


def load_depth_model(
    device: torch.device | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    model_path: str = DEFAULT_MODEL_PATH,
) -> tuple[torch.nn.Module, Any]:
    """Load a pretrained MiDaS depth estimation model and its preprocessing transform.

    Args:
        device: Target PyTorch device.
        model_name: MiDaS architecture name (for example, ``DPT_Hybrid``).
        model_path: Path to the local pretrained checkpoint file.

    Returns:
        Tuple containing the loaded MiDaS model and its preprocessing transform.
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    logger.info("Loading depth model from: %s", model_path)

    model = torch.hub.load(
        repo_or_dir="intel-isl/MiDaS",
        model=model_name,
        pretrained=False,
        trust_repo=True,
    )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        checkpoint = checkpoint["model"]

    model.load_state_dict(checkpoint)
    if device is not None:
        model.to(device)
    model.eval()

    transforms = torch.hub.load(
        repo_or_dir="intel-isl/MiDaS",
        model="transforms",
        trust_repo=True,
    )

    transform = (
        transforms.dpt_transform
        if model_name.startswith("DPT")
        else transforms.small_transform
    )

    return model, transform
