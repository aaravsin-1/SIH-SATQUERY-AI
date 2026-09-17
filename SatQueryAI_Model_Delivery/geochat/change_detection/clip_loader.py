"""
Standalone CLIP ViT-L/14 loader that avoids the broken geochat import chain.

The geochat top-level __init__.py imports MPT which imports
transformers.models.bloom.modeling_bloom._expand_mask — removed in newer
transformers. This module loads CLIP directly without touching that chain.
"""

import torch
import torch.nn as nn
from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig


class StandaloneCLIPVisionTower(nn.Module):
    """
    Minimal reimplementation of GeoChat's CLIPVisionTower that loads
    CLIP ViT-L/14 (patch14, 336→504 interpolation) without going through
    the geochat model import chain.

    Matches GeoChat's CLIPVisionTower interface:
        - .forward(images) → [B, num_patches, hidden_size]
        - .hidden_size = 1024
        - .num_patches = 1296 (36×36)
        - .image_processor
        - .is_loaded
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        select_layer: int = -2,
        select_feature: str = "patch",
        image_size: int = 504,
        use_lora: bool = False,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_layers: list = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.select_layer = select_layer
        self.select_feature = select_feature
        self.image_size = image_size
        self.is_loaded = False
        self.use_lora = use_lora
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_layers = lora_target_layers or [20, 21, 22, 23]

        self.vision_model = None
        self.image_processor = None
        self._hidden_size = 1024
        self._num_patches = (image_size // 14) ** 2  # 36*36 = 1296

    def load_model(self):
        """Load the CLIP vision model and processor."""
        print(f"Loading CLIP vision tower: {self.model_name}")
        self.image_processor = CLIPImageProcessor.from_pretrained(self.model_name)
        self.vision_model = CLIPVisionModel.from_pretrained(self.model_name)
        self.vision_model.requires_grad_(False)

        # Interpolate position embeddings for 504×504 input
        self._interpolate_pos_embed()

        # Apply LoRA if requested (only to specified top transformer blocks)
        if self.use_lora:
            from peft import LoraConfig, get_peft_model
            lora_config = LoraConfig(
                r=self.lora_rank,
                lora_alpha=self.lora_alpha,
                target_modules=["q_proj", "v_proj"],
                layers_to_transform=self.lora_target_layers,
                layers_pattern="layers",
                lora_dropout=self.lora_dropout,
                bias="none",
            )
            self.vision_model = get_peft_model(self.vision_model, lora_config)
            if hasattr(self.vision_model, "gradient_checkpointing_enable"):
                self.vision_model.gradient_checkpointing_enable()
            print(f"  [LoRA Backbone] Attached LoRA (r={self.lora_rank}, alpha={self.lora_alpha}) with gradient checkpointing to CLIP layers {self.lora_target_layers}")
            self.vision_model.print_trainable_parameters()

        self.is_loaded = True
        print(f"  Loaded. hidden_size={self.hidden_size}, num_patches={self.num_patches}")

    def _interpolate_pos_embed(self):
        """
        Interpolate CLIP's position embeddings from 224×224 (16×16=256 patches)
        to 504×504 (36×36=1296 patches).
        """
        embed = self.vision_model.embeddings
        old_pos = embed.position_embedding.weight.data  # [257, 1024] (256+1 CLS)
        old_num = old_pos.shape[0] - 1  # 256
        new_num = self._num_patches  # 1296

        if old_num == new_num:
            return

        cls_pos = old_pos[:1]  # CLS token
        patch_pos = old_pos[1:]  # [256, 1024]

        # Reshape to spatial grid
        old_size = int(old_num ** 0.5)  # 16
        new_size = int(new_num ** 0.5)  # 36

        patch_pos = patch_pos.reshape(1, old_size, old_size, -1).permute(0, 3, 1, 2)
        patch_pos = torch.nn.functional.interpolate(
            patch_pos.float(),
            size=(new_size, new_size),
            mode="bicubic",
            align_corners=False,
        )
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(new_num, -1)

        new_pos = torch.cat([cls_pos, patch_pos], dim=0)
        embed.position_embedding = nn.Embedding(new_num + 1, old_pos.shape[1])
        embed.position_embedding.weight.data = new_pos
        embed.position_embedding.requires_grad_(False)
        embed.position_ids = torch.arange(new_num + 1).unsqueeze(0)

        # Update image_size so the forward size-check passes
        embed.image_size = self.image_size
        embed.num_patches = new_num
        embed.num_positions = new_num + 1

        # Rebuild the patch_embedding Conv2d if needed (kernel stays 14×14)
        # but the position check uses image_size, which we just set

    @property
    def hidden_size(self):
        return self._hidden_size

    @property
    def num_patches(self):
        return self._num_patches

    @property
    def spatial_size(self):
        return int(self._num_patches ** 0.5)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: [B, 3, 504, 504]
        Returns:
            features: [B, 1296, 1024] patch features (CLS token dropped)
        """
        if not self.is_loaded:
            raise RuntimeError("Call load_model() before forward()")

        if self.use_lora and self.training:
            outputs = self.vision_model(
                pixel_values=images,
                output_hidden_states=True,
            )
        else:
            with torch.no_grad():
                outputs = self.vision_model(
                    pixel_values=images,
                    output_hidden_states=True,
                )

        # Select features from the specified layer
        hidden_states = outputs.hidden_states[self.select_layer]

        if self.select_feature == "patch":
            # Drop CLS token
            features = hidden_states[:, 1:]
        else:
            features = hidden_states

        return features
