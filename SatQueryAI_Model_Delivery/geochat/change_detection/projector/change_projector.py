"""
Stage 3 VLM Change Projector — Bridges Change Decoder Features with GeoChat's LLM Space.
======================================================================================

Architecture:
    Input:
        change_features: [B, N, 256] (e.g. N=1296 from 36x36 patch grid)
        change_prob:     [B, N, 1] or [B, N] (predicted binary change probability map)
    
    1. Spatial Token Compression (36x36 -> 8x8 = 64 tokens):
       - If use_weighted_pooling:
           Computes change-probability-weighted average across each cell:
           cell = sum(w * x) / (sum(w) + eps), where w = change_prob + eps.
           Preserves sparse change signals (e.g., small new buildings) from being
           diluted by dominant unchanged background patches.
       - Else:
           Uniform AdaptiveAvgPool2d(8, 8).
       Output: [B, 64, 256] before Linear layers.
    
    2. Learned 2D Positional Embedding:
       - If use_positional_embedding:
           pooled_features = pooled_features + pos_embed ([1, 64, 256])
           Provides explicit spatial grid coordinates for CDVQA questions
           (e.g., "in the top-left corner", "near the river").
    
    3. Multi-Layer Perceptron (MLP) Projection:
       LayerNorm(256) -> Linear(256 -> 2048) -> GELU() -> Linear(2048 -> 4096)
       Output: [B, 64, 4096] matching Vicuna-7B LLM hidden dimension.
"""

import math
import torch
import torch.nn as nn
from typing import Optional, Dict, Union


class ChangeProjector(nn.Module):
    """
    Change Projector with Change-Probability-Weighted Pooling, Learned 2D Positional
    Embeddings, and 2-Layer MLP Projection to GeoChat/Vicuna-7B (dim=4096).
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 2048,
        output_dim: int = 4096,
        dropout: float = 0.0,
        pool_tokens: Optional[int] = 64,  # e.g., 64 (8x8 grid), 144 (12x12 grid), or None (dense 1296)
        use_weighted_pooling: bool = True,
        use_positional_embedding: bool = True,
        use_aux_binary_loss: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.pool_tokens = pool_tokens
        self.use_weighted_pooling = use_weighted_pooling
        self.use_positional_embedding = use_positional_embedding
        self.use_aux_binary_loss = use_aux_binary_loss

        # Spatial pooling module for token compression into LLM context
        if self.pool_tokens is not None and self.pool_tokens > 0:
            grid_size = int(math.isqrt(self.pool_tokens))
            assert grid_size * grid_size == self.pool_tokens, (
                f"pool_tokens must be a perfect square (e.g. 64=8x8, 144=12x12), got {self.pool_tokens}"
            )
            self.grid_size = grid_size
            self.spatial_pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))

            # Learned 2D positional embedding: [1, pool_tokens, input_dim]
            if self.use_positional_embedding:
                self.pos_embed = nn.Parameter(torch.empty(1, self.pool_tokens, input_dim))
                nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
            else:
                self.register_parameter("pos_embed", None)
        else:
            self.grid_size = None
            self.spatial_pool = None
            self.register_parameter("pos_embed", None)

        # Auxiliary binary change head (Task 3: Stage 3 training only, predicts 8x8 binary logits from [B, 64, 256])
        if self.use_aux_binary_loss:
            self.aux_binary_head = nn.Linear(input_dim, 1)
            nn.init.normal_(self.aux_binary_head.weight, std=0.02)
            nn.init.zeros_(self.aux_binary_head.bias)
        else:
            self.register_parameter("aux_binary_head", None)

        # Architecture: LayerNorm(256) -> Linear(256 -> 2048) -> GELU -> Linear(2048 -> 4096)
        self.ln_pre = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

        self._init_weights()

    def _init_weights(self):
        """Initialize projection layers with normal distributions."""
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def pool_features(
        self,
        change_features: torch.Tensor,
        change_prob: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Pools change features from [B, N, input_dim] down to [B, pool_tokens, input_dim].

        If use_weighted_pooling is True and change_prob is provided:
            Applies normalized change-probability weighting per cell:
            cell = sum((change_prob + eps) * x) / sum(change_prob + eps)
        Else:
            Applies uniform AdaptiveAvgPool2d(grid_size, grid_size).
        """
        if self.spatial_pool is None:
            return change_features

        B, N, C = change_features.shape
        H = W = int(math.isqrt(N))
        if H * W != N:
            raise ValueError(f"Token count N={N} cannot be reshaped to square grid [H, H]")

        # [B, N, C] -> [B, C, H, W]
        x_2d = change_features.permute(0, 2, 1).view(B, C, H, W)

        if self.use_weighted_pooling and change_prob is not None:
            # Reshape change_prob to [B, 1, H, W]
            if change_prob.dim() == 3 and change_prob.shape[-1] == 1:
                prob_2d = change_prob.squeeze(-1).view(B, 1, H, W)
            elif change_prob.dim() == 2:
                prob_2d = change_prob.view(B, 1, H, W)
            elif change_prob.dim() == 4:
                prob_2d = change_prob
            elif change_prob.dim() == 3 and change_prob.shape[1] == 1:
                prob_2d = change_prob.view(B, 1, H, W)
            else:
                prob_2d = change_prob.view(B, 1, H, W)

            # Ensure prob_2d is on same device & dtype as x_2d
            prob_2d = prob_2d.to(device=x_2d.device, dtype=x_2d.dtype)

            # Add epsilon to prevent division by zero in completely unchanged patches
            eps = 1e-4
            w = prob_2d + eps

            # Normalized weighted average per cell:
            # sum(w * x) / sum(w) = AdaptiveAvgPool2d(w * x) / AdaptiveAvgPool2d(w)
            weighted_x = self.spatial_pool(x_2d * w)
            weight_sum = self.spatial_pool(w)
            pooled_2d = weighted_x / weight_sum
        else:
            # Uniform average pooling
            pooled_2d = self.spatial_pool(x_2d)

        # [B, C, pool_h, pool_w] -> [B, pool_tokens, C]
        pool_h, pool_w = pooled_2d.shape[2], pooled_2d.shape[3]
        pooled_features = pooled_2d.permute(0, 2, 3, 1).reshape(B, pool_h * pool_w, C)
        return pooled_features

    def forward(
        self,
        change_features: torch.Tensor,
        change_prob: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        return_dense: bool = False,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass projecting change features into LLM token embedding space.

        Args:
            change_features: [B, N, input_dim] — change feature tokens from ChangeDecoder
                             (e.g., [B, 1296, 256]).
            change_prob: Optional [B, N, 1] or [B, N] binary change probabilities from ChangeDecoder.
            token_mask: Optional [B, N] boolean mask (True for valid tokens).
            return_dense: If True, returns dict with {"change_tokens", "dense_tokens"}.
            return_aux: If True, returns dict with {"change_tokens", "aux_logits", "pooled_features"}.

        Returns:
            projected_tokens: [B, pool_tokens, output_dim] if pooling enabled (e.g. [B, 64, 4096]),
                              or [B, N, output_dim] if pooling disabled (dense [B, 1296, 4096]).
        """
        # Backward-compatibility: if a bool mask was passed as change_prob
        if change_prob is not None and change_prob.dtype == torch.bool and token_mask is None:
            token_mask = change_prob
            change_prob = None

        if change_features.dim() != 3:
            raise ValueError(
                f"Expected change_features to have 3 dimensions [B, N, D], but got shape {list(change_features.shape)}"
            )

        B, N, D = change_features.shape
        if D != self.input_dim:
            raise ValueError(
                f"Expected feature dimension {self.input_dim}, but got {D}"
            )

        # 1. Spatial Token Pooling (e.g. 1296 -> 64 tokens, [B, 64, 256])
        if self.pool_tokens is not None and self.pool_tokens > 0:
            pooled_features = self.pool_features(change_features, change_prob=change_prob)

            # 2. Add Learned 2D Positional Embedding before projection
            if self.use_positional_embedding and self.pos_embed is not None:
                pooled_features = pooled_features + self.pos_embed
        else:
            pooled_features = change_features

        # Auxiliary head computation (Stage 3 training)
        aux_logits = None
        if return_aux and self.aux_binary_head is not None:
            aux_logits = self.aux_binary_head(pooled_features)  # [B, 64, 1]

        # 3. Project pooled tokens through MLP into LLM space [B, 64, 4096]
        x = self.ln_pre(pooled_features)
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        projected_tokens = self.fc2(x)

        if token_mask is not None and token_mask.shape[1] == projected_tokens.shape[1]:
            projected_tokens = projected_tokens * token_mask.unsqueeze(-1).to(projected_tokens.dtype)

        if return_aux or return_dense:
            res = {"change_tokens": projected_tokens, "pooled_features": pooled_features}
            if aux_logits is not None:
                res["aux_logits"] = aux_logits
            if return_dense:
                dense_x = self.ln_pre(change_features)
                dense_x = self.fc1(dense_x)
                dense_x = self.act(dense_x)
                dense_x = self.dropout(dense_x)
                dense_tokens = self.fc2(dense_x)
                if token_mask is not None and token_mask.shape[1] == dense_tokens.shape[1]:
                    dense_tokens = dense_tokens * token_mask.unsqueeze(-1).to(dense_tokens.dtype)
                res["dense_tokens"] = dense_tokens
            return res

        return projected_tokens

    def predict_aux_change(self, pooled_features: torch.Tensor) -> Optional[torch.Tensor]:
        """Predict 8x8 binary change logits from pre-LLM pooled features [B, 64, 256]."""
        if self.aux_binary_head is not None:
            return self.aux_binary_head(pooled_features)
        return None

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, hidden_dim={self.hidden_dim}, "
            f"output_dim={self.output_dim}, pool_tokens={self.pool_tokens}, "
            f"use_weighted_pooling={self.use_weighted_pooling}, "
            f"use_positional_embedding={self.use_positional_embedding}, "
            f"use_aux_binary_loss={self.use_aux_binary_loss}"
        )
