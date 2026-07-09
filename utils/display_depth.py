import cv2
import torch
import matplotlib.pyplot as plt
import numpy as np


def visualize_depth_image(
    depth_map: torch.Tensor,
) -> None:
    """
    Hiển thị ảnh RGB và Depth Map dự đoán bởi MiDaS.

    Args:
        image: Ảnh RGB gốc, shape (H, W, 3)
        depth_map: Tensor độ sâu, shape (H, W)
    """

    if hasattr(depth_map, "cpu"):
        depth_map_np = depth_map.cpu().numpy()
    else:
        depth_map_np = depth_map
    # Chuẩn hóa về khoảng [0,255] để hiển thị
    depth_map_normalized = cv2.normalize(  # type: ignore
        src=depth_map_np,  # type: ignore
        dst=None,  # type: ignore
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    ).astype(np.uint8)

    # Áp dụng ColorMap
    depth_colormap = cv2.applyColorMap(
        src=depth_map_normalized,
        colormap=cv2.COLORMAP_INFERNO,
    )

    # OpenCV dùng BGR, Matplotlib dùng RGB
    depth_colormap_rgb = cv2.cvtColor(
        src=depth_colormap,
        code=cv2.COLOR_BGR2RGB,
    )

    # Depth Map
    plt.imshow(depth_colormap_rgb)
    plt.axis("off")

    plt.tight_layout()
    plt.show()
