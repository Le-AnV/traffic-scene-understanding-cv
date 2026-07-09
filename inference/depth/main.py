import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
import matplotlib

matplotlib.use("Agg")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

from inference.depth.model_loader import load_depth_model
from inference.depth.inference import depth_inference
from inference.depth.preprocess import preprocess_depth_image

from inference.depth.postprocess import postprocess_depth

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

image_path = (
    "datasets/cityscapes/leftImg8bit/test/bonn/bonn_000035_000019_leftImg8bit.png"
)
image = read_rgb_image(image_path)  # type: ignore

model, transform_fn = load_depth_model(device=device)  # type: ignore

input_tensor = preprocess_depth_image(image, transform_fn)
depth_map = depth_inference(input_tensor, model)
depth_map = postprocess_depth(depth_map, image)  # type: ignore

fig, axes = plt.subplots(1, 2, figsize=(15, 7))

axes[0].imshow(image)
axes[0].set_title("Original Image (RGB)")
axes[0].axis("off")

depth_min = depth_map.min()
depth_max = depth_map.max()
if depth_max - depth_min > 0:
    depth_norm = (depth_map - depth_min) / (depth_max - depth_min)
else:
    depth_norm = depth_map

axes[1].imshow(depth_norm, cmap="plasma")
axes[1].set_title("Depth Map")
axes[1].axis("off")

plt.savefig("depth_result.png", bbox_inches="tight")
plt.close(fig)
print("Đã lưu kết quả so sánh (ảnh gốc và bản đồ độ sâu) vào file depth_result.png")
