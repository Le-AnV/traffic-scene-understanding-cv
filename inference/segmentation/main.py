import cv2

from inference.segmentation.model_loader import load_segmentation_model
from inference.segmentation.inference import segmentation_inference

from inference.segmentation.postprocess import postprocess_segmentation
from inference.segmentation.preprocess import preprocess_segmentation_image
from utils.read_image import read_rgb_image
from utils.segmentation_image_handler import draw_class_names
import numpy as np
import torch
import sys, os

from inference.segmentation.config import (
    CITY_SCAPES_CLASS_NAMES,
    CITYSCAPES_COLORS as COLOR_PALETTE,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

image_path = (
    "datasets/cityscapes/leftImg8bit/test/munich/munich_000374_000019_leftImg8bit.png"
)

model = load_segmentation_model(
    model_path="modeling/checkpoints/best_unet_model.pth", device=device
)

image = read_rgb_image(image_path)
input_tensor = preprocess_segmentation_image(image)
mask = segmentation_inference(
    input_tensor=input_tensor,
    model=model,
    device=device,
)

result = postprocess_segmentation(
    mask=mask,
    original_image=image,
)

import matplotlib.pyplot as plt

fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(18, 6),
)

# Original image
axes[0].imshow(image)
axes[0].set_title("Original Image")
axes[0].axis("off")

# Segmentation mask
axes[1].imshow(result.color_mask)
axes[1].set_title("Segmentation")
axes[1].axis("off")

# Overlay
axes[2].imshow(result.overlay)
axes[2].set_title("Overlay")
axes[2].axis("off")

plt.tight_layout()
plt.savefig(
    "segmentation_result.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
