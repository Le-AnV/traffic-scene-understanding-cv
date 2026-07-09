import cv2
import numpy as np
import torch
import torch.nn.functional as F


def postprocess_depth(
    prediction: torch.Tensor,
    original_image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        depth_normalized: Float32 depth map in [0, 1], 0=near, 1=far (for analysis)
        depth_colormap: RGB colormap (for visualization)
    """
    height, width = original_image.shape[:2]

    depth = F.interpolate(
        input=prediction.unsqueeze(dim=1),
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    )

    depth = depth.squeeze().cpu().numpy()

    # ✅ Normalize về [0, 1] để dùng cho analysis
    depth_min = depth.min()
    depth_max = depth.max()
    depth_normalized = (depth - depth_min) / (depth_max - depth_min + 1e-8)
    depth_normalized = 1.0 - depth_normalized  # MiDaS: đảo ngược, 0=near, 1=far

    # Visualize (giữ nguyên như cũ)
    depth_uint8 = (depth_normalized * 255).astype(np.uint8)

    depth_colormap = cv2.applyColorMap(
        src=depth_uint8,
        colormap=cv2.COLORMAP_INFERNO,
    )
    depth_colormap = cv2.cvtColor(depth_colormap, cv2.COLOR_BGR2RGB)

    return depth_normalized, depth_colormap
