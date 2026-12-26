"""Semantic segmentation inference runner."""

from __future__ import annotations

import numpy as np
import torch


def segmentation_inference(
    input_tensor: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device | None = None,
) -> np.ndarray:
    """Run semantic segmentation inference on a preprocessed tensor.

    Args:
        input_tensor: Preprocessed CHW float32 input tensor.
        model: Loaded segmentation model.
        device: Target inference device.

    Returns:
        Predicted segmentation mask with shape (H_model, W_model).
    """
    batch = input_tensor.unsqueeze(0)
    if device is not None:
        batch = batch.to(device)

    with torch.inference_mode():
        prediction = model(batch)
        mask = prediction.argmax(dim=1).squeeze(0).cpu().numpy()

    return mask
