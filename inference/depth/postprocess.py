import cv2
import numpy as np
import torch
import torch.nn.functional as F


def postprocess_depth(
    prediction: torch.Tensor,
    original_image: np.ndarray,
) -> np.ndarray:
    """
    Restore the predicted depth map to the original image size and generate
    an RGB depth colormap.

    Args:
        prediction: Predicted depth map of shape (1, H, W).
        original_image: Original input image.

    Returns:
        RGB depth colormap.
    """
    height, width = original_image.shape[:2]

    depth = F.interpolate(
        input=prediction.unsqueeze(dim=1),
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    )

    depth = depth.squeeze().cpu().numpy()

    depth = cv2.normalize(  # type: ignore
        src=depth,
        dst=None,  # type: ignore
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    ).astype(np.uint8)

    depth = cv2.applyColorMap(
        src=depth,
        colormap=cv2.COLORMAP_INFERNO,
    )

    depth = cv2.cvtColor(
        depth,
        cv2.COLOR_BGR2RGB,
    )

    return depth
