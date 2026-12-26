"""Visualization utilities for rendering fused segmentation and depth overlays."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from traffic_scene.inference.pipeline.schemas import SceneObjectDistance

_PROXIMITY_COLORS: dict[str, tuple[int, int, int]] = {
    "near": (239, 68, 68),
    "medium": (245, 158, 11),
    "far": (16, 185, 129),
}
_DEFAULT_PROXIMITY_COLOR: tuple[int, int, int] = (156, 163, 175)

_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/noto/NotoSans-SemiBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
)

_CHIP_FILL: tuple[int, int, int, int] = (17, 24, 39, 210)
_CHIP_OUTLINE: tuple[int, int, int, int] = (255, 255, 255, 55)
_TEXT_FILL: tuple[int, int, int, int] = (249, 250, 251, 255)
_LEADER_CASING: tuple[int, int, int, int] = (17, 24, 39, 150)
_LEADER_FILL: tuple[int, int, int, int] = (255, 255, 255, 220)
_ANCHOR_RING_FILL: tuple[int, int, int, int] = (17, 24, 39, 220)


@dataclass(frozen=True, slots=True)
class LabelBox:
    """Axis-aligned integer bounding box for a rendered overlay label chip."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        """Return box width in pixels."""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """Return box height in pixels."""
        return self.y2 - self.y1

    def intersects(self, other: LabelBox, margin: int = 0) -> bool:
        """Return True if this box overlaps ``other`` when expanded by ``margin`` pixels."""
        return not (
            self.x2 + margin <= other.x1
            or other.x2 + margin <= self.x1
            or self.y2 + margin <= other.y1
            or other.y2 + margin <= self.y1
        )

    def overlap_area(self, other: LabelBox, margin: int = 0) -> int:
        """Return pixel overlap area with ``other`` expanded by ``margin`` pixels."""
        ix1 = max(self.x1 - margin, other.x1)
        iy1 = max(self.y1 - margin, other.y1)
        ix2 = min(self.x2 + margin, other.x2)
        iy2 = min(self.y2 + margin, other.y2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0
        return (ix2 - ix1) * (iy2 - iy1)


@dataclass(frozen=True, slots=True)
class PlacedLabel:
    """Resolved label text, bounding box, and anchor metadata for drawing."""

    item: SceneObjectDistance
    text: str
    box: LabelBox
    anchor_x: int
    anchor_y: int
    displaced: bool


@dataclass(frozen=True, slots=True)
class _OverlayMetrics:
    font_size: int
    pad_x: int
    pad_y: int
    dot_radius: int
    dot_gap: int
    edge_margin: int
    box_gap: int
    anchor_offset: int
    corner_radius: int
    anchor_radius: int


def _overlay_metrics(img_w: int, img_h: int) -> _OverlayMetrics:
    """Compute resolution-scaled layout metrics for overlay chips."""
    scale = max(0.75, min(1.35, min(img_w, img_h) / 900.0))
    font_size = max(12, min(22, int(round(15 * scale))))
    pad_x = max(7, int(round(9 * scale)))
    pad_y = max(4, int(round(6 * scale)))
    dot_radius = max(3, int(round(4 * scale)))
    dot_gap = max(5, int(round(7 * scale)))
    edge_margin = max(6, int(round(10 * scale)))
    box_gap = max(4, int(round(6 * scale)))
    anchor_offset = max(8, int(round(14 * scale)))
    corner_radius = max(5, int(round(7 * scale)))
    anchor_radius = max(3, int(round(4 * scale)))
    return _OverlayMetrics(
        font_size=font_size,
        pad_x=pad_x,
        pad_y=pad_y,
        dot_radius=dot_radius,
        dot_gap=dot_gap,
        edge_margin=edge_margin,
        box_gap=box_gap,
        anchor_offset=anchor_offset,
        corner_radius=corner_radius,
        anchor_radius=anchor_radius,
    )


def _format_overlay_label(item: SceneObjectDistance) -> str:
    """Format a compact on-image label while leaving API ``display_label`` intact."""
    return f"{item.class_name.capitalize()} #{item.object_index} · {item.median_depth:.1f}m"


@lru_cache(maxsize=16)
def _load_overlay_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp sans-serif TrueType font with fallback to Pillow's built-in font."""
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=font_size)
            except OSError:
                continue
    return ImageFont.load_default(size=font_size)


def _clamp_box(
    x1: int,
    y1: int,
    width: int,
    height: int,
    img_w: int,
    img_h: int,
    margin: int,
) -> LabelBox:
    """Clamp a label rectangle inside image bounds while respecting edge margins."""
    eff_mx = margin if width + 2 * margin <= img_w else 0
    eff_my = margin if height + 2 * margin <= img_h else 0

    max_x1 = max(eff_mx, img_w - eff_mx - width)
    max_y1 = max(eff_my, img_h - eff_my - height)
    clamped_x1 = max(eff_mx, min(x1, max_x1))
    clamped_y1 = max(eff_my, min(y1, max_y1))
    clamped_x2 = min(img_w, clamped_x1 + width)
    clamped_y2 = min(img_h, clamped_y1 + height)
    return LabelBox(x1=clamped_x1, y1=clamped_y1, x2=clamped_x2, y2=clamped_y2)


def _candidate_origins(
    cx: int,
    cy: int,
    chip_w: int,
    chip_h: int,
    metrics: _OverlayMetrics,
) -> list[tuple[int, int]]:
    """Generate deterministic candidate top-left origins around an object centroid."""
    base_x = cx - chip_w // 2
    above_y = cy - chip_h - metrics.anchor_offset
    below_y = cy + metrics.anchor_offset
    step_y = chip_h + metrics.box_gap
    step_x = max(chip_w // 2 + metrics.box_gap, 40)

    origins: list[tuple[int, int]] = [(base_x, above_y), (base_x, below_y)]
    for tier in range(1, 7):
        origins.append((base_x, above_y - tier * step_y))
        origins.append((base_x, below_y + tier * step_y))

    for dx in (-step_x, step_x, -2 * step_x, 2 * step_x):
        shifted_x = base_x + dx
        origins.append((shifted_x, above_y))
        origins.append((shifted_x, below_y))
        for tier in range(1, 6):
            origins.append((shifted_x, above_y - tier * step_y))
            origins.append((shifted_x, below_y + tier * step_y))

    return origins


def compute_label_placements(
    object_distances: list[SceneObjectDistance],
    img_w: int,
    img_h: int,
) -> list[PlacedLabel]:
    """Compute deterministic, collision-free label placements prioritized closest-first.

    Args:
        object_distances: Detected objects with metric distances and centroids.
        img_w: Target image width in pixels.
        img_h: Target image height in pixels.

    Returns:
        Resolved list of ``PlacedLabel`` entries guaranteed inside ``[0, img_w] x [0, img_h]``.
    """
    if not object_distances or img_w <= 0 or img_h <= 0:
        return []

    metrics = _overlay_metrics(img_w, img_h)
    font = _load_overlay_font(metrics.font_size)
    sorted_items = sorted(object_distances, key=lambda obj: obj.median_depth)

    placed: list[PlacedLabel] = []
    placed_boxes: list[LabelBox] = []

    for item in sorted_items:
        cx = int(round(item.centroid_x))
        cy = int(round(item.centroid_y))
        if not (0 <= cx < img_w and 0 <= cy < img_h):
            continue

        text = _format_overlay_label(item)
        bbox = font.getbbox(text)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        chip_w = metrics.pad_x + 2 * metrics.dot_radius + metrics.dot_gap + text_w + metrics.pad_x
        chip_h = metrics.pad_y + text_h + metrics.pad_y

        chosen_box: LabelBox | None = None
        seen_boxes: set[LabelBox] = set()
        best_fallback: tuple[int, int, LabelBox] | None = None

        for ox, oy in _candidate_origins(cx, cy, chip_w, chip_h, metrics):
            candidate = _clamp_box(ox, oy, chip_w, chip_h, img_w, img_h, metrics.edge_margin)
            if candidate in seen_boxes:
                continue
            seen_boxes.add(candidate)

            if not any(candidate.intersects(other, margin=metrics.box_gap) for other in placed_boxes):
                chosen_box = candidate
                break

            total_overlap = sum(
                candidate.overlap_area(other, margin=metrics.box_gap) for other in placed_boxes
            )
            lx = max(candidate.x1, min(cx, candidate.x2))
            ly = max(candidate.y1, min(cy, candidate.y2))
            dist_sq = (lx - cx) ** 2 + (ly - cy) ** 2
            score = (total_overlap, dist_sq, candidate)
            if best_fallback is None or score[:2] < best_fallback[:2]:
                best_fallback = score

        final_box = chosen_box if chosen_box is not None else best_fallback[2]  # type: ignore[index]
        displaced = not (final_box.x1 <= cx <= final_box.x2 and final_box.y1 <= cy <= final_box.y2)

        placed.append(
            PlacedLabel(
                item=item,
                text=text,
                box=final_box,
                anchor_x=cx,
                anchor_y=cy,
                displaced=displaced,
            )
        )
        placed_boxes.append(final_box)

    return placed


def build_fusion_overlay(
    original_image: np.ndarray,
    segmentation_mask: np.ndarray,
    object_distances: list[SceneObjectDistance],
    alpha: float = 0.4,
) -> np.ndarray:
    """Blend original image with a raw RGB color segmentation mask and draw crisp labels.

    Args:
        original_image: Original RGB image with shape ``(H, W, 3)``.
        segmentation_mask: Unblended RGB color segmentation mask with shape ``(H, W, 3)``.
        object_distances: List of detected objects with centroid coordinates and distances.
        alpha: Single-pass blend weight for ``segmentation_mask`` in ``[0, 1]``.

    Returns:
        Annotated RGB image with single-pass mask blending and collision-free distance chips.
    """
    overlay = cv2.addWeighted(
        src1=original_image,
        alpha=1.0 - alpha,
        src2=segmentation_mask,
        beta=alpha,
        gamma=0.0,
    )

    if not object_distances:
        return overlay

    img_h, img_w = overlay.shape[:2]
    placements = compute_label_placements(object_distances, img_w, img_h)
    if not placements:
        return overlay

    metrics = _overlay_metrics(img_w, img_h)
    font = _load_overlay_font(metrics.font_size)

    canvas = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    # Pass 1: subtle leader lines and object centroid anchor dots beneath label chips.
    for placed in placements:
        box = placed.box
        ax, ay = placed.anchor_x, placed.anchor_y
        lx = max(box.x1, min(ax, box.x2))
        ly = max(box.y1, min(ay, box.y2))
        if math.hypot(lx - ax, ly - ay) > 4.0:
            draw.line([(ax, ay), (lx, ly)], fill=_LEADER_CASING, width=3)
            draw.line([(ax, ay), (lx, ly)], fill=_LEADER_FILL, width=1)

        dot_rgb = _PROXIMITY_COLORS.get(
            str(placed.item.distance_label).lower(),
            _DEFAULT_PROXIMITY_COLOR,
        )
        r_outer = metrics.anchor_radius + 1
        r_inner = max(2, metrics.anchor_radius - 1)
        draw.ellipse(
            (ax - r_outer, ay - r_outer, ax + r_outer, ay + r_outer),
            fill=_ANCHOR_RING_FILL,
        )
        draw.ellipse(
            (ax - r_inner, ay - r_inner, ax + r_inner, ay + r_inner),
            fill=(*dot_rgb, 245),
        )

    # Pass 2: semi-transparent rounded chips with proximity dot and anti-aliased text.
    for placed in placements:
        box = placed.box
        dot_rgb = _PROXIMITY_COLORS.get(
            str(placed.item.distance_label).lower(),
            _DEFAULT_PROXIMITY_COLOR,
        )
        draw.rounded_rectangle(
            (box.x1, box.y1, box.x2, box.y2),
            radius=metrics.corner_radius,
            fill=_CHIP_FILL,
            outline=_CHIP_OUTLINE,
            width=1,
        )

        dot_cx = box.x1 + metrics.pad_x + metrics.dot_radius
        dot_cy = (box.y1 + box.y2) // 2
        draw.ellipse(
            (
                dot_cx - metrics.dot_radius,
                dot_cy - metrics.dot_radius,
                dot_cx + metrics.dot_radius,
                dot_cy + metrics.dot_radius,
            ),
            fill=(*dot_rgb, 255),
        )

        bbox = font.getbbox(placed.text)
        text_x = box.x1 + metrics.pad_x + 2 * metrics.dot_radius + metrics.dot_gap - bbox[0]
        text_y = box.y1 + metrics.pad_y - bbox[1]
        draw.text((text_x, text_y), placed.text, font=font, fill=_TEXT_FILL)

    base = Image.fromarray(overlay, mode="RGB").convert("RGBA")
    composed = Image.alpha_composite(base, canvas).convert("RGB")
    return np.asarray(composed, dtype=np.uint8)
