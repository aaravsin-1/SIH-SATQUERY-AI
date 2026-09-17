"""
Visualization utilities for bitemporal change detection.

Shows:
    - T1 and T2 images side by side
    - Predicted change map (probability heatmap)
    - Cloud/unknown mask
    - Detected change regions with bounding boxes
    - Per-region T1 and T2 crops (for debugging)
"""

import torch
import numpy as np
from typing import Dict, Optional, List, Tuple
from PIL import Image, ImageDraw, ImageFont
import math


def change_map_to_heatmap(
    change_probs: torch.Tensor,
    spatial_size: int = 36,
    output_size: int = 504,
) -> np.ndarray:
    """
    Convert patch-level change probabilities to a visual heatmap.

    Args:
        change_probs: [N, 1] or [N] probabilities
        spatial_size: patch grid side length
        output_size: output image size

    Returns:
        heatmap: [output_size, output_size, 3] uint8 RGB
    """
    probs = change_probs.reshape(spatial_size, spatial_size).cpu().numpy()

    # Upsample to output size
    from PIL import Image as PILImage
    probs_img = PILImage.fromarray((probs * 255).astype(np.uint8), mode="L")
    probs_img = probs_img.resize((output_size, output_size), PILImage.NEAREST)
    probs_upsampled = np.array(probs_img).astype(np.float32) / 255.0

    # Apply colormap: blue (no change) → red (change)
    heatmap = np.zeros((*probs_upsampled.shape, 3), dtype=np.uint8)
    heatmap[:, :, 0] = (probs_upsampled * 255).astype(np.uint8)  # R
    heatmap[:, :, 2] = ((1 - probs_upsampled) * 255).astype(np.uint8)  # B
    # Green for mid-range
    heatmap[:, :, 1] = (np.minimum(probs_upsampled, 1 - probs_upsampled) * 2 * 128).astype(np.uint8)

    return heatmap


def overlay_change_map(
    image: np.ndarray,
    change_probs: torch.Tensor,
    spatial_size: int = 36,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Overlay change heatmap on an image.

    Args:
        image: [H, W, 3] uint8 RGB
        change_probs: [N, 1] or [N] probabilities
        spatial_size: patch grid side length
        alpha: blend factor (0 = image only, 1 = heatmap only)

    Returns:
        blended: [H, W, 3] uint8 RGB
    """
    h, w = image.shape[:2]
    heatmap = change_map_to_heatmap(change_probs, spatial_size, max(h, w))
    heatmap = heatmap[:h, :w]

    blended = (
        (1 - alpha) * image.astype(np.float32)
        + alpha * heatmap.astype(np.float32)
    ).astype(np.uint8)
    return blended


def draw_regions(
    image: np.ndarray,
    bboxes: torch.Tensor,
    confidences: torch.Tensor,
    region_mask: torch.Tensor,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw detected change regions on an image.

    Args:
        image: [H, W, 3] uint8 RGB
        bboxes: [R, 4] normalized bounding boxes [x1, y1, x2, y2]
        confidences: [R] confidence scores
        region_mask: [R] boolean mask (True = valid region)
        color: box color
        thickness: line thickness

    Returns:
        annotated: [H, W, 3] uint8 RGB
    """
    h, w = image.shape[:2]
    pil_img = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_img)

    for i in range(len(bboxes)):
        if not region_mask[i]:
            continue

        x1, y1, x2, y2 = bboxes[i].cpu().numpy()
        x1, x2 = int(x1 * w), int(x2 * w)
        y1, y2 = int(y1 * h), int(y2 * h)
        conf = confidences[i].item()

        draw.rectangle([x1, y1, x2, y2], outline=color, width=thickness)
        draw.text((x1, y1 - 12), f"{conf:.2f}", fill=color)

    return np.array(pil_img)


def create_visualization_grid(
    image_t1: np.ndarray,
    image_t2: np.ndarray,
    change_probs: torch.Tensor,
    region_data: Optional[Dict] = None,
    cloud_mask: Optional[np.ndarray] = None,
    gt_change: Optional[np.ndarray] = None,
    spatial_size: int = 36,
) -> np.ndarray:
    """
    Create a visualization grid showing all change detection outputs.

    Layout:
        [ T1 image | T2 image ]
        [ Change map | GT / Cloud mask ]
        [ T2 + regions | T2 + heatmap overlay ]

    Returns:
        grid: concatenated visualization image
    """
    h, w = image_t1.shape[:2]
    target_h, target_w = h, w

    panels = []

    # Row 1: T1 and T2
    row1 = np.concatenate([image_t1, image_t2], axis=1)
    panels.append(row1)

    # Row 2: Change heatmap and GT/cloud
    heatmap = change_map_to_heatmap(change_probs, spatial_size, h)[:h, :w]
    if gt_change is not None:
        gt_vis = np.zeros((h, w, 3), dtype=np.uint8)
        gt_vis[:, :, 1] = (gt_change * 255).astype(np.uint8)  # green = changed
    elif cloud_mask is not None:
        gt_vis = np.zeros((h, w, 3), dtype=np.uint8)
        gt_vis[:, :, 0] = ((1 - cloud_mask) * 255).astype(np.uint8)  # red = cloudy
    else:
        gt_vis = np.zeros((h, w, 3), dtype=np.uint8)

    row2 = np.concatenate([heatmap, gt_vis], axis=1)
    panels.append(row2)

    # Row 3: T2 with regions and overlay
    overlay = overlay_change_map(image_t2, change_probs, spatial_size)
    if region_data is not None:
        t2_regions = draw_regions(
            image_t2.copy(),
            region_data["region_bboxes"][0],
            region_data["region_confidences"][0],
            region_data["region_mask"][0],
        )
    else:
        t2_regions = image_t2.copy()
    row3 = np.concatenate([t2_regions, overlay], axis=1)
    panels.append(row3)

    grid = np.concatenate(panels, axis=0)
    return grid
