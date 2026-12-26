"""Image loading and visualization helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch


def load_rgb_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk as an RGB uint8 NumPy array."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def visualize_depth_image(depth_map: torch.Tensor | np.ndarray) -> None:
    """Display a predicted depth map using the INFERNO colormap.

    Args:
        depth_map: Predicted depth map tensor or array with shape (H, W).
    """
    import matplotlib.pyplot as plt

    depth_map_np = (
        depth_map.detach().cpu().numpy() if isinstance(depth_map, torch.Tensor) else depth_map
    )

    depth_map_normalized = cv2.normalize(
        src=depth_map_np,
        dst=None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    ).astype(np.uint8)

    depth_colormap = cv2.applyColorMap(
        src=depth_map_normalized,
        colormap=cv2.COLORMAP_INFERNO,
    )
    depth_colormap_rgb = cv2.cvtColor(depth_colormap, cv2.COLOR_BGR2RGB)

    plt.imshow(depth_colormap_rgb)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def draw_class_names(
    image: np.ndarray,
    mask: np.ndarray,
    class_names: list[str],
    min_area: int = 1000,
) -> np.ndarray:
    """Draw class names at the center of each segmented region.

    Args:
        image: RGB image to annotate.
        mask: Segmentation mask containing class IDs.
        class_names: List of class names indexed by class ID.
        min_area: Minimum contour area in pixels required to draw a label.

    Returns:
        Annotated RGB image copy.
    """
    output = image.copy()

    for class_id in np.unique(mask):
        class_idx = int(class_id)
        if class_idx < 0 or class_idx >= len(class_names):
            continue

        binary_mask = (mask == class_idx).astype(np.uint8)
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue

            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue

            center_x = int(moments["m10"] / moments["m00"])
            center_y = int(moments["m01"] / moments["m00"])

            cv2.putText(
                output,
                class_names[class_idx],
                (center_x, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                3,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )

    return output
