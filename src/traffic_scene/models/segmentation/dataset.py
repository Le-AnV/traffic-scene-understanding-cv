"""Cityscapes PyTorch Dataset for semantic segmentation training."""

from __future__ import annotations

import glob
import os
from typing import Any

import cv2
from torch.utils.data import Dataset

from traffic_scene.models.segmentation.config import IMAGE_SIZE
from traffic_scene.models.segmentation.preprocessing import (
    preprocess_image,
    preprocess_mask,
)
from traffic_scene.utils.image_io import load_rgb_image


def resolve_cityscapes_mask_path(
    image_path: str,
    image_root: str,
    mask_root: str,
) -> str:
    """Resolve the matching gtFine_labelTrainIds mask path for a Cityscapes image."""
    relative_path = os.path.relpath(image_path, image_root)
    city_name = relative_path.split(os.sep)[0]
    image_name = os.path.basename(image_path)
    mask_name = image_name.replace("_leftImg8bit.png", "_gtFine_labelTrainIds.png")

    split_name = os.path.basename(os.path.normpath(image_root))
    normalized_mask_root = os.path.normpath(mask_root)
    if os.path.basename(normalized_mask_root) == split_name:
        normalized_mask_root = os.path.dirname(normalized_mask_root)

    return os.path.join(normalized_mask_root, split_name, city_name, mask_name)


class CityScapesSegmentationDataset(Dataset):
    """Dataset loader for Cityscapes RGB images and 19-class train-ID masks."""

    def __init__(
        self,
        image_dir: str,
        mask_dir: str | None = None,
        augment: Any | None = None,
        image_size: tuple[int, int] = IMAGE_SIZE,
        return_mask: bool = True,
    ) -> None:
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.augment = augment
        self.image_size = image_size
        self.return_mask = return_mask

        self.image_paths = sorted(
            glob.glob(
                os.path.join(image_dir, "**", "*_leftImg8bit.png"),
                recursive=True,
            )
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image_path = self.image_paths[index]
        image = load_rgb_image(image_path)
        mask = None

        if self.return_mask and self.mask_dir is not None:
            mask_path = resolve_cityscapes_mask_path(
                image_path=image_path,
                image_root=self.image_dir,
                mask_root=self.mask_dir,
            )
            if not os.path.exists(mask_path):
                raise FileNotFoundError(
                    f"Cannot find the matching mask for {image_path}: {mask_path}"
                )
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if self.augment is not None:
            if mask is None:
                augmented = self.augment(image=image)
                image = augmented["image"]
            else:
                augmented = self.augment(image=image, mask=mask)
                image = augmented["image"]
                mask = augmented["mask"]

        image_tensor = preprocess_image(image, image_size=self.image_size)

        if self.return_mask and mask is not None:
            mask_tensor = preprocess_mask(mask, image_size=self.image_size)
            return image_tensor, mask_tensor

        return image_tensor, os.path.basename(image_path)
