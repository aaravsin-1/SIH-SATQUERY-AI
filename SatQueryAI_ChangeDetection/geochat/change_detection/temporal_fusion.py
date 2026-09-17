"""
Temporal Fusion Module for Bitemporal Change Detection.

Takes F1, F2 from the shared encoder and produces a fused temporal
representation that captures WHAT changed, WHERE, and in WHICH DIRECTION.

Input representation:
    concat(F1, F2, |F1 - F2|)

This preserves:
    - F1: what was there at T1
    - F2: what is there at T2
    - |F1 - F2|: evidence that something changed

The fused representation is NOT the final change decision —
it's a rich temporal feature map that the ChangeDecoder will
interpret into semantic change predictions.

IMPORTANT: abs(F1-F2) alone does NOT contain semantic meaning.
Semantic meaning comes from supervised training of downstream heads.
"""

import torch
import torch.nn as nn
from typing import Optional


class TemporalFusionModule(nn.Module):
    """
    Fuses bi-temporal features into a unified temporal representation.

    Input:
        F1: [B, N, C]  — T1 encoder features
        F2: [B, N, C]  — T2 encoder features

    Output:
        fused: [B, N, D]  — fused temporal features
        where D = fusion_hidden_dim

    The module operates on the sequence (patch) dimension,
    preserving spatial structure for downstream spatial decoding.
    """

    def __init__(
        self,
        encoder_dim: int = 1024,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
        fusion_type: str = "concat_conv",
    ):
        """
        Args:
            encoder_dim: CLIP hidden dimension (1024)
            hidden_dim: output feature dimension
            num_layers: depth of the fusion network
            dropout: dropout rate
            fusion_type: "concat_conv" or "concat_transformer"
        """
        super().__init__()
        self.encoder_dim = encoder_dim
        self.hidden_dim = hidden_dim
        self.fusion_type = fusion_type

        # Input: concat(F1, F2, |F1-F2|) → 3 * encoder_dim
        input_dim = 3 * encoder_dim

        if fusion_type == "concat_conv":
            layers = []
            in_d = input_dim
            for i in range(num_layers):
                out_d = hidden_dim
                layers.extend([
                    nn.Linear(in_d, out_d),
                    nn.LayerNorm(out_d),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ])
                in_d = out_d
            self.fusion_net = nn.Sequential(*layers)

        elif fusion_type == "concat_transformer":
            # Project to hidden_dim first, then apply transformer layers
            self.input_proj = nn.Linear(input_dim, hidden_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers
            )
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

    def forward(
        self,
        f1: torch.Tensor,
        f2: torch.Tensor,
        validity_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Fuse bi-temporal features.

        Args:
            f1: [B, N, C] — T1 features from shared encoder
            f2: [B, N, C] — T2 features from shared encoder
            validity_mask: [B, N] — optional boolean mask (True = valid pixel)
                           Invalid pixels (clouds, etc.) are zeroed out.

        Returns:
            fused: [B, N, hidden_dim] — fused temporal features
        """
        # Compute absolute difference (evidence of change, not semantic label)
        diff = torch.abs(f1 - f2)

        # Concatenate: preserves T1→T2 direction
        # F1 and F2 are kept separate so the model can learn
        # "agriculture → building" not just "something changed"
        x = torch.cat([f1, f2, diff], dim=-1)  # [B, N, 3*C]

        if self.fusion_type == "concat_conv":
            fused = self.fusion_net(x)  # [B, N, hidden_dim]
        elif self.fusion_type == "concat_transformer":
            x = self.input_proj(x)  # [B, N, hidden_dim]
            # Transformer with optional masking for invalid pixels
            if validity_mask is not None:
                # TransformerEncoder expects src_key_padding_mask:
                # True = ignore, so invert validity_mask
                src_key_padding_mask = ~validity_mask
                fused = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
            else:
                fused = self.transformer(x)

        # Zero out invalid pixels if mask provided
        if validity_mask is not None:
            fused = fused * validity_mask.unsqueeze(-1).float()

        return fused
