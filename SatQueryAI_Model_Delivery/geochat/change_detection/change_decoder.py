"""
Change Decoder — spatial change prediction from fused temporal features.

Produces:
    1. Binary change probability map: P(change | T1, T2) per spatial position
    2. Spatial change feature map (for region extraction + projection to GeoChat)
    3. (Optional, Stage 2+) T1 semantic segmentation
    4. (Optional, Stage 2+) T2 semantic segmentation
    5. (Optional, Stage 2+) Semantic transition prediction

The decoder preserves spatial resolution — it does NOT collapse to a
single global embedding. Spatial features are needed for:
    - Change map visualization
    - Region-level feature extraction
    - Grounding (answering "where did the change occur?")
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class ChangeDecoder(nn.Module):
    """
    Decodes fused temporal features into change predictions.

    Input:
        fused: [B, N, D]  — from TemporalFusionModule
        where N = num_patches (spatial), D = fusion_hidden_dim

    Output dict:
        "change_logits": [B, N, 1]  — binary change logit per patch
        "change_probs":  [B, N, 1]  — sigmoid probability
        "change_features": [B, N, F] — spatial feature map for downstream use
    """

    def __init__(
        self,
        input_dim: int = 512,
        feature_dim: int = 256,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        """
        Args:
            input_dim: fusion output dimension
            feature_dim: change feature dimension (used by region extractor)
            num_layers: number of decoder layers
            dropout: dropout rate
        """
        super().__init__()
        self.feature_dim = feature_dim

        # Feature refinement layers
        layers = []
        in_d = input_dim
        for i in range(num_layers - 1):
            out_d = feature_dim
            layers.extend([
                nn.Linear(in_d, out_d),
                nn.LayerNorm(out_d),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_d = out_d
        # Final feature layer (no activation — features used by multiple heads)
        layers.append(nn.Linear(in_d, feature_dim))
        layers.append(nn.LayerNorm(feature_dim))
        self.feature_net = nn.Sequential(*layers)

        # Binary change head
        self.change_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GELU(),
            nn.Linear(feature_dim // 2, 1),
        )

        # 2D Spatial Context Block (depthwise-separable 3x3 conv over patch grid)
        # Enables neighboring patches to share contiguous spatial context
        self.spatial_context = nn.Sequential(
            nn.Conv2d(
                feature_dim, feature_dim,
                kernel_size=3, padding=1, groups=feature_dim
            ),
            nn.GroupNorm(8, feature_dim),
            nn.GELU(),
            nn.Conv2d(feature_dim, feature_dim, kernel_size=1),
        )
        # Zero-initialize the final conv so initial output is an exact identity
        # allowing seamless warm-start when fine-tuning from existing checkpoints
        nn.init.zeros_(self.spatial_context[-1].weight)
        nn.init.zeros_(self.spatial_context[-1].bias)

    def forward(
        self,
        fused: torch.Tensor,
        validity_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            fused: [B, N, D] — fused temporal features
            validity_mask: [B, N] — True where pixels are valid

        Returns:
            dict with:
                "change_logits": [B, N, 1]
                "change_probs":  [B, N, 1]
                "change_features": [B, N, feature_dim]
        """
        # Extract change features (spatial, per-patch)
        change_features = self.feature_net(fused)  # [B, N, feature_dim]

        # Apply 2D spatial context block across the 36x36 grid
        B, N, C = change_features.shape
        S = int(N ** 0.5)
        if S * S == N:
            feats_2d = change_features.permute(0, 2, 1).reshape(B, C, S, S)
            spatial_residual = self.spatial_context(feats_2d)
            change_features = change_features + spatial_residual.reshape(B, C, N).permute(0, 2, 1)

        # Binary change prediction
        change_logits = self.change_head(change_features)  # [B, N, 1]
        change_probs = torch.sigmoid(change_logits)

        # Mask invalid pixels
        if validity_mask is not None:
            mask = validity_mask.unsqueeze(-1).float()
            change_logits = change_logits * mask
            change_probs = change_probs * mask
            change_features = change_features * mask

        return {
            "change_logits": change_logits,
            "change_probs": change_probs,
            "change_features": change_features,
        }


class SemanticChangeHead(nn.Module):
    """
    Optional semantic heads for Stage 2+ training.

    Predicts:
        - T1 land cover class (per patch)
        - T2 land cover class (per patch)
        - Semantic transition (T1 class → T2 class)

    These heads are trained with semantic supervision when labels are available.
    They are NOT required for Stage 1 (binary change detection).
    """

    def __init__(
        self,
        feature_dim: int = 256,
        num_landcover_classes: int = 7,
        enable_transition: bool = False,
    ):
        super().__init__()
        self.num_classes = num_landcover_classes
        self.enable_transition = enable_transition

        # T1 semantic segmentation head
        self.t1_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, num_landcover_classes),
        )

        # T2 semantic segmentation head
        self.t2_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, num_landcover_classes),
        )

        if enable_transition:
            # Transition head: predicts (from_class, to_class) pair
            # Output: num_classes * num_classes logits
            num_transitions = num_landcover_classes * num_landcover_classes
            self.transition_head = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.GELU(),
                nn.Linear(feature_dim, num_transitions),
            )

    def forward(
        self,
        change_features: torch.Tensor,
        f1_features: Optional[torch.Tensor] = None,
        f2_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            change_features: [B, N, D] — from ChangeDecoder
            f1_features: [B, N, C] — original T1 encoder features (optional)
            f2_features: [B, N, C] — original T2 encoder features (optional)

        Returns:
            dict with:
                "t1_logits": [B, N, num_classes]
                "t2_logits": [B, N, num_classes]
                "transition_logits": [B, N, num_classes^2] (if enabled)
        """
        out = {}
        out["t1_logits"] = self.t1_head(change_features)
        out["t2_logits"] = self.t2_head(change_features)

        if self.enable_transition:
            out["transition_logits"] = self.transition_head(change_features)

        return out
