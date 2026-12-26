"""Model loader for semantic segmentation checkpoints."""

from __future__ import annotations

import logging

import segmentation_models_pytorch as smp
import torch

from traffic_scene.inference.segmentation.config import DEFAULT_MODEL_PATH

logger = logging.getLogger(__name__)


def load_segmentation_model(
    model_path: str = DEFAULT_MODEL_PATH,
    device: torch.device | None = None,
) -> torch.nn.Module:
    """Load a semantic segmentation model from a PyTorch checkpoint.

    Args:
        model_path: Path to the checkpoint file (.pth).
        device: Target PyTorch device for inference. Defaults to CPU.

    Returns:
        Loaded segmentation model in evaluation mode.
    """
    target_device = device or torch.device("cpu")
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=19,
    )

    checkpoint = torch.load(model_path, map_location=target_device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(target_device)
    model.eval()

    logger.info("Loaded segmentation model successfully on device: %s", target_device)
    return model
