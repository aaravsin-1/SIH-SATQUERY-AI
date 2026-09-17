"""
Change Projector — projects change features into GeoChat's LLM embedding space.

This is the KEY research component that bridges the change detection module
with GeoChat's multimodal language model.

The change module produces features in its own feature space (dim=256).
GeoChat/LLM expects visual embeddings in its embedding space (dim=4096).

Architecture:
    change_features (region or global)
        │
        ▼
    Linear(256 → 1024) → GELU → Linear(1024 → 4096)
        │
        ▼
    change_tokens (compatible with GeoChat's LLM input)

Design follows GeoChat's own mm_projector pattern (Linear or MLP)
to ensure compatibility.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional


class ChangeProjector(nn.Module):
    """
    Projects change features into GeoChat's LLM embedding dimension.

    Produces change tokens that can be injected alongside image tokens
    in the LLM's input sequence.

    Input:
        region_features: [B, R, D_change]  — per-region change features
        global_feature:  [B, 1, D_change]  — global change summary
        region_mask:     [B, R]            — which regions are valid

    Output:
        change_tokens: [B, T, D_llm]  — projected tokens for LLM
        change_token_mask: [B, T]      — which tokens are valid
        where T = 1 (global) + R (region tokens)
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 1024,
        output_dim: int = 4096,
        max_tokens: int = 16,
    ):
        """
        Args:
            input_dim: change feature dimension (from ChangeDecoder/RegionExtractor)
            hidden_dim: intermediate projection dimension
            output_dim: LLM hidden dimension (4096 for Vicuna-7B/13B)
            max_tokens: maximum change tokens (1 global + up to max_tokens-1 regions)
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.max_tokens = max_tokens

        # MLP projector: mirrors GeoChat's mm_projector architecture
        # Linear → GELU → Linear
        self.projector = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

        # Learnable type embedding to distinguish change tokens from image tokens
        # The LLM needs to know these are "change" information, not regular visual tokens
        self.change_type_embedding = nn.Parameter(
            torch.randn(1, 1, output_dim) * 0.02
        )

    def forward(
        self,
        region_features: torch.Tensor,
        global_feature: torch.Tensor,
        region_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Project change features into LLM embedding space.

        Args:
            region_features: [B, R, D_in] — per-region features
            global_feature: [B, 1, D_in] — global change summary
            region_mask: [B, R] — True where region exists

        Returns:
            dict with:
                "change_tokens": [B, T, D_out] — projected change tokens
                "change_token_mask": [B, T] — True for valid tokens
                where T = 1 + R (global token first, then region tokens)
        """
        B, R, D = region_features.shape

        # Project global feature
        global_projected = self.projector(global_feature)  # [B, 1, D_out]

        # Project region features
        region_projected = self.projector(region_features)  # [B, R, D_out]

        # Concatenate: [global_token, region_1, region_2, ..., region_R]
        change_tokens = torch.cat(
            [global_projected, region_projected], dim=1
        )  # [B, 1+R, D_out]

        # Add change type embedding so LLM can distinguish from image tokens
        change_tokens = change_tokens + self.change_type_embedding

        # Build mask: global token always valid, region tokens follow region_mask
        global_mask = torch.ones(B, 1, dtype=torch.bool, device=region_mask.device)
        change_token_mask = torch.cat(
            [global_mask, region_mask], dim=1
        )  # [B, 1+R]

        # Truncate to max_tokens
        T = min(change_tokens.shape[1], self.max_tokens)
        change_tokens = change_tokens[:, :T, :]
        change_token_mask = change_token_mask[:, :T]

        # Zero out invalid tokens (padding)
        change_tokens = change_tokens * change_token_mask.unsqueeze(-1).float()

        return {
            "change_tokens": change_tokens,
            "change_token_mask": change_token_mask,
        }
