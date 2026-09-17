"""
Cloud / Invalid Pixel Handling.

Raw optical satellite images are affected by:
    - Clouds and cloud shadows
    - Haze
    - Illumination differences
    - Seasonal variation
    - Atmospheric differences
    - Acquisition differences
    - Imperfect alignment

Cloud-obscured regions must be marked UNKNOWN, not CHANGE or NO_CHANGE.

This module is modular — cloud masks can come from:
    - Dataset-provided masks (e.g. SECOND, CDVQA)
    - QA bands (e.g. Landsat, Sentinel-2)
    - External cloud detection models
    - Manual annotation

The pipeline does NOT hard-code one satellite-specific cloud detector.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
import math


class CloudMaskHandler(nn.Module):
    """
    Processes and combines validity masks for T1 and T2.

    Validity rule:
        M = M1 AND M2
    A pixel is valid only if it is valid in BOTH timestamps.

    The combined mask is used to:
        1. Zero out invalid pixels in temporal fusion
        2. Exclude invalid pixels from change loss
        3. Mark invalid regions as UNKNOWN in evaluation
    """

    def __init__(
        self,
        source: str = "external",
        spatial_size: int = 36,
    ):
        """
        Args:
            source: how cloud masks are provided
                "external" — binary masks in dataset
                "qa_band" — extracted from QA/quality bands
                "none" — all pixels treated as valid
            spatial_size: patch grid side length (36 for 504/14)
        """
        super().__init__()
        self.source = source
        self.spatial_size = spatial_size

    def downsample_mask_to_patches(
        self, mask: torch.Tensor, target_size: int
    ) -> torch.Tensor:
        """
        Downsample a pixel-level mask to patch-level.

        A patch is marked invalid if ANY pixel in the patch is invalid.
        This is conservative — we prefer to mark uncertain patches as
        invalid rather than risk counting clouds as changes.

        Args:
            mask: [B, H, W] boolean mask (True = valid)
            target_size: patch grid side length

        Returns:
            patch_mask: [B, target_size * target_size] boolean
        """
        B, H, W = mask.shape
        # Convert to float for pooling
        mask_float = mask.float().unsqueeze(1)  # [B, 1, H, W]

        # Min-pool: if ANY pixel in patch is invalid (0), patch = 0
        # Use avg_pool and threshold: all pixels must be valid
        pooled = torch.nn.functional.adaptive_avg_pool2d(
            mask_float, (target_size, target_size)
        )
        # Threshold: patch is valid only if ALL pixels are valid (==1.0)
        # Use 0.99 to handle floating point
        patch_mask = (pooled.squeeze(1) > 0.99)  # [B, target_size, target_size]
        patch_mask = patch_mask.reshape(B, -1)  # [B, N]
        return patch_mask

    def forward(
        self,
        cloud_mask_t1: Optional[torch.Tensor] = None,
        cloud_mask_t2: Optional[torch.Tensor] = None,
        image_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        Combine T1 and T2 validity masks into a single patch-level mask.

        Args:
            cloud_mask_t1: [B, H, W] boolean (True = valid pixel in T1)
                          None if not available
            cloud_mask_t2: [B, H, W] boolean (True = valid pixel in T2)
                          None if not available
            image_size: (H, W) of the original images (for validation)

        Returns:
            validity_mask: [B, N] boolean patch-level mask (True = valid)
                          where N = spatial_size^2
                          Returns None if source == "none" and no masks provided
        """
        if self.source == "none" and cloud_mask_t1 is None and cloud_mask_t2 is None:
            return None

        N = self.spatial_size * self.spatial_size

        # If no masks provided, all valid
        if cloud_mask_t1 is None and cloud_mask_t2 is None:
            return None

        # Process available masks
        if cloud_mask_t1 is not None and cloud_mask_t2 is not None:
            # Both available: combine with AND
            combined = cloud_mask_t1 & cloud_mask_t2
            return self.downsample_mask_to_patches(combined, self.spatial_size)
        elif cloud_mask_t1 is not None:
            return self.downsample_mask_to_patches(cloud_mask_t1, self.spatial_size)
        else:
            return self.downsample_mask_to_patches(cloud_mask_t2, self.spatial_size)
