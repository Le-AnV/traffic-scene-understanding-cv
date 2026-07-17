"""Core frame processing functionality."""

import numpy as np
import torch

from inference.depth.inference import depth_inference
from inference.depth.postprocess import postprocess_depth
from inference.depth.preprocess import preprocess_depth_image
from inference.segmentation.inference import segmentation_inference
from inference.segmentation.postprocess import postprocess_segmentation
from inference.segmentation.preprocess import preprocess_segmentation_image

from .data_structures import SceneObjectDistance
from .depth_utils import align_depth_to_image, normalize_depth, build_depth_heatmap
from .object_analysis import analyze_class_depth_statistics
from .visualization import build_fusion_overlay


def process_single_frame(
    image: np.ndarray, 
    seg_model, 
    depth_model, 
    depth_transform, 
    device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[SceneObjectDistance]]:
    """
    Core function that processes a single frame (RGB numpy array) through the inference pipeline.
    
    Args:
        image: Input RGB image as numpy array
        seg_model: Loaded segmentation model
        depth_model: Loaded depth estimation model
        depth_transform: Depth preprocessing transform
        device: PyTorch device for inference
        
    Returns:
        Tuple of (segmentation_mask, depth_heatmap, fusion_overlay, object_distances)
    """
    # 1. Segmentation Pipeline
    segmentation_input = preprocess_segmentation_image(image)
    segmentation_mask = segmentation_inference(
        input_tensor=segmentation_input, model=seg_model, device=device
    )
    segmentation_result = postprocess_segmentation(
        mask=segmentation_mask, original_image=image
    )

    # Clean segmentation mask (remove ego vehicle and invalid classes)
    segmentation_mask_clean = segmentation_result.mask.copy()
    segmentation_mask_clean[segmentation_mask_clean == 255] = 0
    segmentation_mask_clean[segmentation_mask_clean == 1] = 0  # remove ego vehicle

    # 2. Depth Pipeline
    depth_input = preprocess_depth_image(image, depth_transform)
    depth_prediction = depth_inference(depth_input.to(device), depth_model)
    raw_depth_map = align_depth_to_image(depth_prediction, image)
    depth_normalized = normalize_depth(raw_depth_map)
    depth_heatmap = build_depth_heatmap(depth_normalized)

    # 3. Fusion & Statistics
    object_distances = analyze_class_depth_statistics(
        segmentation_mask=segmentation_mask_clean,
        depth_normalized=depth_normalized,
        ego_vehicle_bottom_ratio=0.85,
    )
    
    fusion_overlay = build_fusion_overlay(
        original_image=image,
        segmentation_mask=segmentation_result.overlay,
        object_distances=object_distances,
    )

    return (
        segmentation_result.color_mask,
        depth_heatmap,
        fusion_overlay,
        object_distances,
    )