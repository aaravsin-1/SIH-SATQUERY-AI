"""
Fusion Adapter: projects frozen SSL4EO S1 + S2 spatial tokens into GeoChat's
LLM embedding space, replacing GeoChat's native CLIP vision-token stream for
this tool.

Mirrors GeoChat/LLaVA's own `mlp2x_gelu` projector shape (Linear -> GELU ->
Linear) so the injected tokens are the same "shape of information" the LLM's
attention layers already know how to consume, just from a different source.

Two deliberate design choices, both driven by earlier project discussion:

1. Separate S1 / S2 projection heads + a learned per-modality embedding added
   to every token, rather than concatenating features before one shared
   projector. This keeps each modality's raw statistics from being blended
   before the LLM ever sees them, and gives the LLM an explicit "this token
   is SAR" / "this token is optical" signal to condition on.

2. Modality dropout during training: with probability `modality_dropout_p`,
   one modality's entire token block is dropped for a training step. Because
   BigEarthNet.txt's captions are generated from ground-truth LULC reference
   maps (not from inspecting pixels — see project notes), both towers get
   valid gradient signal, but the optical tower is the easier predictor for
   most classes and can otherwise dominate. Forcing SAR-only (and
   optical-only) steps prevents the adapter/LoRA from learning to ignore the
   SAR branch.
"""
from __future__ import annotations

import torch
import torch.nn as nn

S1_TOKEN = 0
S2_TOKEN = 1


class Mlp2xGelu(nn.Module):
    """Same shape as LLaVA/GeoChat's `mlp2x_gelu` mm_projector."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SinusoidalGridPositionalEncoding(nn.Module):
    """Fixed 2D sin/cos positional encoding for an H x W spatial token grid.

    Kept separate per modality grid (S1 and S2 may in principle have
    different grid sizes if input resolutions differ) and added *after*
    projection, in llm_dim space.
    """

    def __init__(self, dim: int, max_grid: int = 32):
        super().__init__()
        assert dim % 4 == 0, "positional encoding dim must be divisible by 4"
        self.dim = dim
        self.max_grid = max_grid
        pe = self._build(dim, max_grid)
        self.register_buffer("pe", pe, persistent=False)  # [max_grid, max_grid, dim]

    @staticmethod
    def _build(dim: int, max_grid: int) -> torch.Tensor:
        quarter = dim // 4
        div_term = torch.exp(
            torch.arange(0, quarter, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / quarter)
        )
        pos = torch.arange(max_grid, dtype=torch.float32)
        args = pos[:, None] * div_term[None, :]  # [max_grid, quarter]
        row = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [max_grid, dim/2]
        col = row.clone()
        pe = torch.zeros(max_grid, max_grid, dim)
        pe[:, :, : dim // 2] = row[:, None, :].expand(-1, max_grid, -1)
        pe[:, :, dim // 2 :] = col[None, :, :].expand(max_grid, -1, -1)
        return pe

    def forward(self, h: int, w: int) -> torch.Tensor:
        if h > self.max_grid or w > self.max_grid:
            raise ValueError(f"grid {h}x{w} exceeds max_grid={self.max_grid}; increase max_grid")
        return self.pe[:h, :w, :].reshape(h * w, self.dim)  # [N, dim]


class CrossModalAttention(nn.Module):
    """Bidirectional cross-attention: S1 attends to S2 and S2 attends to S1.

    Lets SAR features condition on optical context and vice versa — e.g.
    a dark SAR return can attend to the corresponding water body in the
    optical tokens — before the combined sequence reaches the LLM.
    """

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.s1_to_s2 = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.s2_to_s1 = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_s1 = nn.LayerNorm(dim)
        self.norm_s2 = nn.LayerNorm(dim)
        self.ffn_s1 = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.ffn_s2 = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.norm_ffn_s1 = nn.LayerNorm(dim)
        self.norm_ffn_s2 = nn.LayerNorm(dim)

    def forward(self, s1_tokens: torch.Tensor, s2_tokens: torch.Tensor):
        # Cross-attention: S1 queries attend to S2 keys/values, and vice versa
        s1_cross, _ = self.s1_to_s2(s1_tokens, s2_tokens, s2_tokens)
        s2_cross, _ = self.s2_to_s1(s2_tokens, s1_tokens, s1_tokens)
        # Residual + norm
        s1_out = self.norm_s1(s1_tokens + s1_cross)
        s2_out = self.norm_s2(s2_tokens + s2_cross)
        # FFN with residual
        s1_out = self.norm_ffn_s1(s1_out + self.ffn_s1(s1_out))
        s2_out = self.norm_ffn_s2(s2_out + self.ffn_s2(s2_out))
        return s1_out, s2_out


class FusionAdapter(nn.Module):
    def __init__(
        self,
        tower_dim: int = 2048,
        proj_hidden_dim: int = 4096,
        llm_dim: int = 4096,
        modality_dropout_p: float = 0.15,
        use_positional_encoding: bool = True,
        use_cross_attention: bool = False,
        cross_attn_heads: int = 8,
    ):
        super().__init__()
        self.s1_proj = Mlp2xGelu(tower_dim, proj_hidden_dim, llm_dim)
        self.s2_proj = Mlp2xGelu(tower_dim, proj_hidden_dim, llm_dim)
        self.modality_embed = nn.Embedding(2, llm_dim)
        self.modality_dropout_p = modality_dropout_p
        self.use_positional_encoding = use_positional_encoding
        self.use_cross_attention = use_cross_attention
        if use_positional_encoding:
            self.pos_enc = SinusoidalGridPositionalEncoding(llm_dim)
        if use_cross_attention:
            self.cross_attn = CrossModalAttention(llm_dim, num_heads=cross_attn_heads)

    def _add_modality_and_pos(
        self, tokens: torch.Tensor, modality_id: int, grid_hw: tuple[int, int]
    ) -> torch.Tensor:
        tokens = tokens + self.modality_embed.weight[modality_id]
        if self.use_positional_encoding:
            h, w = grid_hw
            pos = self.pos_enc(h, w).to(tokens.dtype).to(tokens.device)  # [N, llm_dim]
            tokens = tokens + pos.unsqueeze(0)
        return tokens

    def forward(
        self,
        s1_tower_out=None,   # SSL4EOTowerOutput or None
        s2_tower_out=None,   # SSL4EOTowerOutput or None
    ) -> torch.Tensor:
        """
        Returns [B, N_total, llm_dim] token sequence, S1 tokens then S2 tokens.

        Modality dropout is gated on `self.training` (the standard nn.Module
        flag toggled by .train()/.eval()), NOT a manually-passed argument —
        GeoChat's real vision-tower call site (VisionTowerShim.forward) has
        no way to thread an extra kwarg through, so this MUST ride the
        module's actual train/eval state to behave correctly under
        model.eval() at inference. Callers just need model.eval() /
        fusion_adapter.eval() (already done in optical_sar_tool.py) — do not
        reintroduce an explicit `training` parameter here.
        """
        if s1_tower_out is None and s2_tower_out is None:
            raise ValueError("FusionAdapter.forward requires at least one modality")

        drop_s1 = drop_s2 = False
        if self.training and self.modality_dropout_p > 0:
            r = torch.rand(1).item()
            if r < self.modality_dropout_p:
                drop_s1 = True
            elif r < 2 * self.modality_dropout_p:
                drop_s2 = True
        # Never drop the only modality present in this call.
        if s1_tower_out is None:
            drop_s1 = True
        if s2_tower_out is None:
            drop_s2 = True
        if drop_s1 and drop_s2:
            # both requested to drop by chance but both modalities were
            # actually provided -> keep S2 so we never emit an empty sequence
            drop_s1 = False

        s1_tokens = None
        s2_tokens = None
        if s1_tower_out is not None and not drop_s1:
            s1_tokens = self.s1_proj(s1_tower_out.spatial)
            s1_tokens = self._add_modality_and_pos(s1_tokens, S1_TOKEN, s1_tower_out.grid_hw)
        if s2_tower_out is not None and not drop_s2:
            s2_tokens = self.s2_proj(s2_tower_out.spatial)
            s2_tokens = self._add_modality_and_pos(s2_tokens, S2_TOKEN, s2_tower_out.grid_hw)

        # Cross-attention when both modalities are present
        if self.use_cross_attention and s1_tokens is not None and s2_tokens is not None:
            s1_tokens, s2_tokens = self.cross_attn(s1_tokens, s2_tokens)

        pieces = []
        if s1_tokens is not None:
            pieces.append(s1_tokens)
        if s2_tokens is not None:
            pieces.append(s2_tokens)

        return torch.cat(pieces, dim=1)
