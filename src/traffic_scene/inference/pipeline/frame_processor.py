"""Single-frame scene understanding execution combining segmentation and metric depth."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from traffic_scene.inference.depth.predictor import DepthPredictor, depth_inference
from traffic_scene.inference.depth.preprocess import preprocess_depth_image
from traffic_scene.inference.pipeline.depth_utils import (
    align_depth_to_image,
    build_depth_heatmap,
)
from traffic_scene.inference.pipeline.object_analysis import (
    analyze_class_depth_statistics,
)
from traffic_scene.inference.pipeline.schemas import SceneObjectDistance
from traffic_scene.inference.pipeline.visualization import build_fusion_overlay
from traffic_scene.inference.segmentation.postprocess import postprocess_segmentation
from traffic_scene.inference.segmentation.predictor import (
    SegmentationPredictor,
    segmentation_inference,
)
from traffic_scene.inference.segmentation.preprocess import (
    preprocess_segmentation_image,
)

IGNORE_LABEL_ID = 255


def clean_segmentation_mask(mask: np.ndarray) -> np.ndarray:
    """Return a copy of the class-ID mask with Cityscapes ignore labels (255) neutralized.

    Preserves all 19 valid Cityscapes trainIds (0..18), including sidewalk (class ID 1).
    """
    cleaned = mask.copy()
    cleaned[cleaned == IGNORE_LABEL_ID] = 0
    return cleaned


def process_single_frame(
    image: np.ndarray,
    seg_model: Any,
    depth_model: Any,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[SceneObjectDistance]]:
    """Process a single RGB frame through semantic segmentation, metric depth, and fusion.

    Args:
        image: Input RGB image as a uint8 NumPy array.
        seg_model: Loaded ``SegmentationPredictor`` or PyTorch segmentation model.
        depth_model: Loaded ``DepthPredictor`` or PyTorch metric depth model.
        device: Optional PyTorch device when passing raw ``torch.nn.Module`` models.

    Returns:
        Tuple of ``(segmentation_color_mask, depth_heatmap, fusion_overlay, object_distances)``.
    """
    target_device = device or torch.device("cpu")

    # 1. Semantic segmentation
    if isinstance(seg_model, SegmentationPredictor):
        segmentation_result = seg_model.predict(image)
    else:
        segmentation_input = preprocess_segmentation_image(image)
        segmentation_mask = segmentation_inference(
            input_tensor=segmentation_input,
            model=seg_model,
            device=target_device,
        )
        segmentation_result = postprocess_segmentation(
            mask=segmentation_mask,
            original_image=image,
        )

    segmentation_mask_clean = clean_segmentation_mask(segmentation_result.mask)

    # 2. Monocular metric depth estimation (meters)
    if isinstance(depth_model, DepthPredictor):
        depth_meters, depth_heatmap = depth_model.predict(image)
    else:
        depth_input = preprocess_depth_image(image)
        depth_prediction = depth_inference(
            input_tensor=depth_input,
            model=depth_model,
            device=target_device,
        )
        depth_meters = align_depth_to_image(depth_prediction, image)
        depth_heatmap = build_depth_heatmap(depth_meters)

    # 3. Fusion and object-level metric distance statistics
    object_distances = analyze_class_depth_statistics(
        segmentation_mask=segmentation_mask_clean,
        depth_meters=depth_meters,
        ego_vehicle_bottom_ratio=0.85,
    )
    fusion_overlay = build_fusion_overlay(
        original_image=image,
        segmentation_mask=segmentation_result.color_mask,
        object_distances=object_distances,
    )

    return (
        segmentation_result.color_mask,
        depth_heatmap,
        fusion_overlay,
        object_distances,
    )
