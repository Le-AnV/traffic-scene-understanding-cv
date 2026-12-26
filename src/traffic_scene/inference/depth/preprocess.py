"""Input preprocessing matching Depth Anything V2 (DPTImageProcessor) normalization."""

from __future__ import annotations

import math

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tv_functional

from traffic_scene.inference.depth.config import (
    DEFAULT_DEPTH_INPUT_SIZE,
    DEPTH_PATCH_MULTIPLE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def _constrain_to_multiple(value: float, multiple: int) -> int:
    """Round a spatial dimension to a positive multiple of ``multiple``."""
    rounded = round(value / multiple) * multiple
    if rounded < multiple:
        rounded = math.ceil(value / multiple) * multiple
    return max(multiple, int(rounded))


def compute_depth_resize_hw(
    orig_height: int,
    orig_width: int,
    input_size: int = DEFAULT_DEPTH_INPUT_SIZE,
    keep_aspect_ratio: bool = True,
    multiple: int = DEPTH_PATCH_MULTIPLE,
) -> tuple[int, int]:
    """Compute DINOv2-compatible ``(height, width)`` matching Hugging Face DPTImageProcessor.

    Args:
        orig_height: Original image height in pixels.
        orig_width: Original image width in pixels.
        input_size: Target base spatial size (must be divisible by 14).
        keep_aspect_ratio: Preserve original aspect ratio while ensuring both
            output dimensions are multiples of 14.
        multiple: Patch stride multiple (14 for ViT-S/14).

    Returns:
        Tuple ``(resized_height, resized_width)`` divisible by ``multiple``.
    """
    if input_size % multiple != 0:
        raise ValueError(
            f"input_size must be divisible by {multiple}, got {input_size}."
        )
    if not keep_aspect_ratio:
        return (input_size, input_size)

    scale_height = input_size / orig_height
    scale_width = input_size / orig_width

    # Match DPTImageProcessor keep_aspect_ratio behavior: scale as little as possible
    if abs(1.0 - scale_width) < abs(1.0 - scale_height):
        scale_height = scale_width
    else:
        scale_width = scale_height

    new_height = _constrain_to_multiple(scale_height * orig_height, multiple)
    new_width = _constrain_to_multiple(scale_width * orig_width, multiple)
    return (new_height, new_width)


def preprocess_depth_numpy(
    image: np.ndarray,
    input_size: int = DEFAULT_DEPTH_INPUT_SIZE,
    keep_aspect_ratio: bool = True,
) -> np.ndarray:
    """Resize and ImageNet-normalize an RGB uint8 image into an NCHW float32 array.

    Matches Hugging Face ``DPTImageProcessor`` (bicubic antialias resize to multiple of 14,
    rescaling by 1/255, and ImageNet channel normalization) to float32 precision.

    Args:
        image: RGB uint8 image with shape ``(H, W, 3)``.
        input_size: Target base spatial size divisible by 14 (e.g., 518 or 392).
        keep_aspect_ratio: Whether to preserve image aspect ratio.

    Returns:
        Contiguous float32 array with shape ``(1, 3, H_model, W_model)``.
    """
    orig_height, orig_width = image.shape[:2]
    target_h, target_w = compute_depth_resize_hw(
        orig_height=orig_height,
        orig_width=orig_width,
        input_size=input_size,
        keep_aspect_ratio=keep_aspect_ratio,
    )

    chw_uint8 = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    resized = tv_functional.resize(
        chw_uint8,
        [target_h, target_w],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    normalized = resized.to(dtype=torch.float32).div_(255.0)
    mean = torch.from_numpy(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.from_numpy(IMAGENET_STD).view(3, 1, 1)
    normalized = (normalized - mean) / std
    return np.ascontiguousarray(normalized.unsqueeze(0).numpy(), dtype=np.float32)


def preprocess_depth_image(
    image: np.ndarray,
    input_size: int = DEFAULT_DEPTH_INPUT_SIZE,
    keep_aspect_ratio: bool = True,
) -> torch.Tensor:
    """Preprocess an RGB image into a ``(1, 3, H_model, W_model)`` float32 PyTorch tensor."""
    nchw = preprocess_depth_numpy(
        image,
        input_size=input_size,
        keep_aspect_ratio=keep_aspect_ratio,
    )
    return torch.from_numpy(nchw).contiguous()
