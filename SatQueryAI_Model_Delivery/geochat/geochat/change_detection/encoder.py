"""
Shared Encoder for Bitemporal Change Detection.

Reuses GeoChat's CLIP Vision Tower as the shared feature extractor.
Both T1 and T2 pass through the SAME encoder (weight-shared),
producing spatial feature maps F1 and F2.

Architecture:
    T1 → CLIP ViT → F1  [B, num_patches, hidden_dim]
    T2 → CLIP ViT → F2  [B, num_patches, hidden_dim]

The encoder is ALWAYS frozen — it's shared with GeoChat's image understanding.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class SharedChangeEncoder(nn.Module):
    """
    Wraps GeoChat's CLIP vision tower to extract features from T1 and T2.

    The same encoder processes both images — weight sharing is enforced
    by using a single CLIPVisionTower instance.

    Output shapes (for 504×504 input, patch_size=14):
        F1: [B, 1296, 1024]
        F2: [B, 1296, 1024]
    where 1296 = (504/14)^2 = 36*36 patches, 1024 = CLIP hidden dim.
    """

    def __init__(self, vision_tower: nn.Module):
        """
        Args:
            vision_tower: GeoChat's CLIPVisionTower instance (already loaded).
                          This module does NOT create a new encoder —
                          it reuses the existing one.
        """
        super().__init__()
        self.vision_tower = vision_tower
        # Freeze — encoder is always shared and frozen
        for param in self.vision_tower.parameters():
            param.requires_grad = False

    @property
    def hidden_size(self) -> int:
        return self.vision_tower.hidden_size

    @property
    def num_patches(self) -> int:
        return self.vision_tower.num_patches

    @property
    def spatial_size(self) -> int:
        """Side length of the square patch grid (e.g. 36 for 504/14)."""
        import math
        return int(math.sqrt(self.num_patches))

    @torch.no_grad()
    def encode_single(self, image: torch.Tensor) -> torch.Tensor:
        """
        Encode a single image through the CLIP vision tower.

        Args:
            image: [B, 3, H, W] preprocessed image tensor

        Returns:
            features: [B, num_patches, hidden_dim]
        """
        return self.vision_tower(image)

    @torch.no_grad()
    def forward(
        self,
        image_t1: torch.Tensor,
        image_t2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract features from both temporal images using the shared encoder.

        Args:
            image_t1: [B, 3, H, W] preprocessed T1 image
            image_t2: [B, 3, H, W] preprocessed T2 image

        Returns:
            f1: [B, num_patches, hidden_dim] features from T1
            f2: [B, num_patches, hidden_dim] features from T2
        """
        f1 = self.encode_single(image_t1)
        f2 = self.encode_single(image_t2)
        return f1, f2
