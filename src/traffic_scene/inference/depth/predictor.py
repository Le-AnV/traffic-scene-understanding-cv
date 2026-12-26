"""Depth estimation forward-pass helper."""

from __future__ import annotations

import torch


def depth_inference(
    input_tensor: torch.Tensor,
    model: torch.nn.Module,
) -> torch.Tensor:
    """Run depth estimation inference on a preprocessed tensor."""
    with torch.inference_mode():
        prediction = model(input_tensor)
    return prediction
