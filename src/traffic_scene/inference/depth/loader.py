"""Model loader for Hugging Face Depth Anything V2 Metric Outdoor Small."""

from __future__ import annotations

import logging

import torch
from transformers import AutoModelForDepthEstimation

from traffic_scene.inference.depth.config import DEFAULT_DEPTH_MODEL_ID

logger = logging.getLogger(__name__)


def load_depth_model(
    model_id: str = DEFAULT_DEPTH_MODEL_ID,
    device: torch.device | None = None,
) -> torch.nn.Module:
    """Load a pretrained Depth Anything V2 metric depth model from Hugging Face.

    Args:
        model_id: Hugging Face model identifier or local directory path.
        device: Target PyTorch device. Defaults to CPU when omitted.

    Returns:
        Loaded ``DepthAnythingForDepthEstimation`` module in evaluation mode.
    """
    target_device = device or torch.device("cpu")
    logger.info("Loading metric depth model '%s' on device %s...", model_id, target_device)

    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model = model.to(target_device)
    model.eval()

    logger.info(
        "Loaded depth model %s (type=%s, max_depth=%s)",
        type(model).__name__,
        getattr(model.config, "depth_estimation_type", "unknown"),
        getattr(model.config, "max_depth", "unknown"),
    )
    return model
