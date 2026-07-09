import cv2
import numpy as np


def draw_class_names(
    image: np.ndarray,
    mask: np.ndarray,
    class_names: list[str],
    min_area: int = 1000,
) -> np.ndarray:
    """
    Draw class names at the center of each segmented region.

    Args:
        image: RGB image to draw on.
        mask: Segmentation mask containing class IDs.
        class_names: List of class names indexed by class ID.
        min_area: Ignore small regions.

    Returns:
        Annotated RGB image.
    """
    output = image.copy()

    for class_id in np.unique(mask):

        # Bỏ qua background nếu muốn
        # if class_id == 0:
        #     continue

        binary_mask = (mask == class_id).astype(np.uint8)

        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < min_area:
                continue

            moments = cv2.moments(contour)

            if moments["m00"] == 0:
                continue

            center_x = int(moments["m10"] / moments["m00"])
            center_y = int(moments["m01"] / moments["m00"])

            cv2.putText(
                output,
                class_names[class_id],
                (center_x, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                3,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )

    return output
