from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from inference.depth.inference import depth_inference
from inference.depth.model_loader import load_depth_model
from inference.depth.postprocess import postprocess_depth
from inference.depth.preprocess import preprocess_depth_image
from inference.segmentation.config import CITY_SCAPES_CLASS_NAMES
from inference.segmentation.inference import segmentation_inference
from inference.segmentation.model_loader import load_segmentation_model
from inference.segmentation.postprocess import postprocess_segmentation
from inference.segmentation.preprocess import preprocess_segmentation_image
from utils.read_image import load_rgb_image

IMPORTANT_CLASSES = {"person", "rider", "car", "truck", "bus"}
MIN_COMPONENT_AREA = 200


@dataclass(slots=True)
class SceneObjectDistance:
    class_name: str
    object_index: int
    pixel_count: int
    median_depth: float
    mean_depth: float
    distance_label: str
    centroid_x: float
    centroid_y: float
    display_label: str


@dataclass(slots=True)
class SceneUnderstandingResult:
    image_path: str
    original_image: np.ndarray
    segmentation_mask: np.ndarray
    segmentation_color_mask: np.ndarray
    segmentation_overlay: np.ndarray
    depth_normalized: np.ndarray
    depth_heatmap: np.ndarray
    fusion_overlay: np.ndarray
    object_distances: list[SceneObjectDistance]
    outputs: dict[str, str]


def _align_depth_to_image(
    prediction: torch.Tensor,
    original_image: np.ndarray,
) -> np.ndarray:
    """Resize raw depth prediction to the original image size."""
    height, width = original_image.shape[:2]

    aligned_depth = F.interpolate(
        prediction.unsqueeze(1),
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    ).squeeze()

    return aligned_depth.detach().cpu().numpy()


def _normalize_depth(raw_depth: np.ndarray) -> np.ndarray:
    depth_min = raw_depth.min()
    depth_max = raw_depth.max()

    depth_normalized = (raw_depth - depth_min) / (depth_max - depth_min + 1e-8)

    # MiDaS predicts inverse depth
    # Convert to:
    #   0 = Near
    #   1 = Far
    depth_normalized = 1.0 - depth_normalized

    return depth_normalized.astype(np.float32)


def _build_depth_heatmap(depth_normalized: np.ndarray) -> np.ndarray:
    """Convert normalized depth [0,1] to RGB heatmap for visualization."""
    depth_uint8 = (depth_normalized * 255).astype(np.uint8)
    depth_colormap = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(depth_colormap, cv2.COLOR_BGR2RGB)


# def _class_depth_statistics(
#     segmentation_mask: np.ndarray,
#     depth_normalized: np.ndarray,  # float32 [0,1], 0=near, 1=far
#     class_names: list[str] = CITY_SCAPES_CLASS_NAMES,
# ) -> list[SceneObjectDistance]:
#     near_threshold = float(np.percentile(depth_normalized, 25))
#     far_threshold = float(np.percentile(depth_normalized, 75))

#     results: list[SceneObjectDistance] = []
#     class_object_counts: dict[str, int] = {}

#     for class_id, class_name in enumerate(class_names):
#         if class_name not in IMPORTANT_CLASSES:
#             continue

#         if class_id == 255:
#             continue

#         class_mask = (segmentation_mask == class_id).astype(np.uint8)
#         if int(class_mask.sum()) == 0:
#             continue

#         num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
#             class_mask,
#             connectivity=8,
#         )

#         for component_id in range(1, num_labels):
#             pixel_count = int(stats[component_id, cv2.CC_STAT_AREA])
#             if pixel_count < MIN_COMPONENT_AREA:
#                 continue

#             component_mask = labels == component_id

#             class_depth_values = depth_normalized[component_mask]
#             if class_depth_values.size == 0:
#                 continue

#             median_depth = float(np.median(class_depth_values))
#             mean_depth = float(np.mean(class_depth_values))
#             representative_depth = median_depth

#             if representative_depth < near_threshold:
#                 distance_label = "near"
#             elif representative_depth < far_threshold:
#                 distance_label = "medium"
#             else:
#                 distance_label = "far"

#             class_object_counts[class_name] = class_object_counts.get(class_name, 0) + 1
#             object_index = class_object_counts[class_name]
#             centroid_x = float(centroids[component_id][0])
#             centroid_y = float(centroids[component_id][1])
#             display_label = f"{class_name.capitalize()} #{object_index} ({distance_label.capitalize()})"

#             results.append(
#                 SceneObjectDistance(
#                     class_name=class_name,
#                     object_index=object_index,
#                     pixel_count=pixel_count,
#                     median_depth=median_depth,
#                     mean_depth=mean_depth,
#                     distance_label=distance_label,
#                     centroid_x=centroid_x,
#                     centroid_y=centroid_y,
#                     display_label=display_label,
#                 )
#             )

#     results.sort(key=lambda x: x.median_depth)
#     return results


def _class_depth_statistics(
    segmentation_mask: np.ndarray,
    depth_normalized: np.ndarray,
    class_names: list[str] = CITY_SCAPES_CLASS_NAMES,
    ego_vehicle_bottom_ratio: float = 0.85,
) -> list[SceneObjectDistance]:
    img_h, img_w = segmentation_mask.shape[:2]
    ego_y_threshold = img_h * ego_vehicle_bottom_ratio

    near_threshold = float(np.percentile(depth_normalized, 25))
    far_threshold = float(np.percentile(depth_normalized, 75))

    results: list[SceneObjectDistance] = []
    class_object_counts: dict[str, int] = {}

    for class_id, class_name in enumerate(class_names):
        if class_name not in IMPORTANT_CLASSES:
            continue
        if class_id == 255:
            continue

        class_mask = (segmentation_mask == class_id).astype(np.uint8)
        if int(class_mask.sum()) == 0:
            continue

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            class_mask,
            connectivity=8,
        )

        for component_id in range(1, num_labels):
            pixel_count = int(stats[component_id, cv2.CC_STAT_AREA])
            if pixel_count < MIN_COMPONENT_AREA:
                continue

            centroid_x = float(centroids[component_id][0])
            centroid_y = float(centroids[component_id][1])

            if centroid_y > ego_y_threshold:
                continue

            component_mask = labels == component_id
            class_depth_values = depth_normalized[component_mask]
            if class_depth_values.size == 0:
                continue

            median_depth = float(np.median(class_depth_values))
            mean_depth = float(np.mean(class_depth_values))
            representative_depth = median_depth

            if representative_depth < near_threshold:
                distance_label = "near"
            elif representative_depth < far_threshold:
                distance_label = "medium"
            else:
                distance_label = "far"

            class_object_counts[class_name] = class_object_counts.get(class_name, 0) + 1
            object_index = class_object_counts[class_name]
            display_label = f"{class_name.capitalize()} #{object_index} ({distance_label.capitalize()})"

            results.append(
                SceneObjectDistance(
                    class_name=class_name,
                    object_index=object_index,
                    pixel_count=pixel_count,
                    median_depth=median_depth,
                    mean_depth=mean_depth,
                    distance_label=distance_label,
                    centroid_x=centroid_x,
                    centroid_y=centroid_y,
                    display_label=display_label,
                )
            )

    results.sort(key=lambda x: x.median_depth)
    return results


# def _build_fusion_overlay(
#     depth_heatmap: np.ndarray,
#     segmentation_overlay: np.ndarray,
#     object_distances: list[SceneObjectDistance],
# ) -> np.ndarray:
#     base_overlay = cv2.addWeighted(
#         src1=depth_heatmap,
#         alpha=0.30,
#         src2=segmentation_overlay,
#         beta=0.70,
#         gamma=0.0,
#     )

#     annotated = base_overlay.copy()

#     for item in object_distances:
#         label_position = (
#             int(round(item.centroid_x)) + 10,
#             int(round(item.centroid_y)) - 10,
#         )
#         if label_position[1] < 25:
#             label_position = (label_position[0], label_position[1] + 30)
#         cv2.putText(
#             annotated,
#             item.display_label,
#             label_position,
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.7,
#             (255, 255, 255),
#             2,
#             cv2.LINE_AA,
#         )


#     return annotated
def _build_fusion_overlay(
    depth_heatmap: np.ndarray,
    segmentation_overlay: np.ndarray,
    object_distances: list[SceneObjectDistance],
) -> np.ndarray:
    base_overlay = cv2.addWeighted(
        src1=depth_heatmap,
        alpha=0.30,
        src2=segmentation_overlay,
        beta=0.70,
        gamma=0.0,
    )

    annotated = base_overlay.copy()

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    padding = 4
    for item in object_distances:
        text = item.display_label

        # Tính kích thước text để căn giữa
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )

        cx = int(round(item.centroid_x))
        cy = int(round(item.centroid_y))

        # Căn giữa text theo centroid
        text_x = cx - text_width // 2
        text_y = cy + text_height // 2

        # Clamp để không bị ra ngoài ảnh
        img_h, img_w = annotated.shape[:2]
        text_x = max(0, min(text_x, img_w - text_width))
        text_y = max(text_height, min(text_y, img_h - baseline - padding - 5))
        if not (0 <= cx < img_w and 0 <= cy < img_h):
            continue
        # Vẽ background tối để text dễ đọc hơn

        cv2.rectangle(
            annotated,
            (text_x - padding, text_y - text_height - padding),
            (text_x + text_width + padding, text_y + baseline + padding),
            (0, 0, 0),
            cv2.FILLED,
        )

        cv2.putText(
            annotated,
            text,
            (text_x, text_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return annotated


def _save_scene_summary(
    image: np.ndarray,
    segmentation_color_mask: np.ndarray,
    depth_heatmap: np.ndarray,
    fusion_overlay: np.ndarray,
    output_path: str,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(24, 7))

    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(segmentation_color_mask)
    axes[1].set_title("Segmentation")
    axes[1].axis("off")

    axes[2].imshow(depth_heatmap)
    axes[2].set_title("Depth")
    axes[2].axis("off")

    axes[3].imshow(fusion_overlay)
    axes[3].set_title("Fusion")
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_scene_understanding_pipeline(
    image_path: str,
    output_dir: str = "outputs",
    device: torch.device | None = None,
    segmentation_model_path: str = "modeling/checkpoints/best_unet_model.pth",
    depth_model_path: str = "pretrained_models/dpt_hybrid_384.pt",
) -> SceneUnderstandingResult:
    """Run segmentation + depth inference on a single image and save a composite view."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    image = load_rgb_image(image_path)

    segmentation_model = load_segmentation_model(
        model_path=segmentation_model_path,
        device=device,
    )
    depth_model, depth_transform = load_depth_model(
        device=device,
        model_path=depth_model_path,
    )

    segmentation_input = preprocess_segmentation_image(image)
    segmentation_mask = segmentation_inference(
        input_tensor=segmentation_input,
        model=segmentation_model,
        device=device,
    )
    segmentation_result = postprocess_segmentation(
        mask=segmentation_mask,
        original_image=image,
    )

    segmentation_mask_clean = segmentation_result.mask.copy()
    segmentation_mask_clean[segmentation_mask_clean == 255] = 0
    segmentation_mask_clean[segmentation_mask_clean == 1] = 0  # ego vehicle

    depth_input = preprocess_depth_image(image, depth_transform)
    depth_prediction = depth_inference(depth_input.to(device), depth_model)

    raw_depth_map = _align_depth_to_image(depth_prediction, image)
    depth_normalized = _normalize_depth(raw_depth_map)
    depth_heatmap = _build_depth_heatmap(depth_normalized)

    object_distances = _class_depth_statistics(
        segmentation_mask=segmentation_mask_clean,
        depth_normalized=depth_normalized,
        ego_vehicle_bottom_ratio=0.85,
    )

    fusion_overlay = _build_fusion_overlay(
        depth_heatmap=depth_heatmap,
        segmentation_overlay=segmentation_result.overlay,
        object_distances=object_distances,
    )

    image_stem = Path(image_path).stem
    summary_path = output_dir_path / f"{image_stem}_scene_summary.png"
    segmentation_path = output_dir_path / f"{image_stem}_segmentation.png"
    depth_path = output_dir_path / f"{image_stem}_depth.png"
    fusion_path = output_dir_path / f"{image_stem}_fusion.png"

    _save_scene_summary(
        image=image,
        segmentation_color_mask=segmentation_result.color_mask,
        depth_heatmap=depth_heatmap,
        fusion_overlay=fusion_overlay,
        output_path=str(summary_path),
    )

    cv2.imwrite(
        str(segmentation_path),
        cv2.cvtColor(segmentation_result.color_mask, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(str(depth_path), cv2.cvtColor(depth_heatmap, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(fusion_path), cv2.cvtColor(fusion_overlay, cv2.COLOR_RGB2BGR))

    outputs = {
        "summary": str(summary_path),
        "segmentation": str(segmentation_path),
        "depth": str(depth_path),
        "fusion": str(fusion_path),
    }

    return SceneUnderstandingResult(
        image_path=image_path,
        original_image=image,
        segmentation_mask=segmentation_result.mask,
        segmentation_color_mask=segmentation_result.color_mask,
        segmentation_overlay=segmentation_result.overlay,
        depth_normalized=depth_normalized,
        depth_heatmap=depth_heatmap,
        fusion_overlay=fusion_overlay,
        object_distances=object_distances,
        outputs=outputs,
    )


if __name__ == "__main__":
    sample_image = (
        "datasets/cityscapes/leftImg8bit/test/mainz/mainz_000000_010550_leftImg8bit.png"
    )
    result = run_scene_understanding_pipeline(sample_image)
    print("Saved outputs:")
    for name, path in result.outputs.items():
        print(f"- {name}: {path}")
    if result.object_distances:
        print("Object distances:")
        for item in result.object_distances:
            print(
                f"- {item.class_name}: {item.distance_label}, "
                f"median={item.median_depth:.3f}, count={item.pixel_count}"
            )
