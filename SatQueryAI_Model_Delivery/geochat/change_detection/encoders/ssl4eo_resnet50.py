"""
SSL4EO-pretrained ResNet-50 Encoder Wrapper for Bitemporal Change Detection.

=============================================================================
EXPLORATORY ALTERNATIVE ENCODER EXPERIMENT:
Tests whether Remote Sensing domain self-supervised pretraining (SSL4EO-S12,
trained on Sentinel-1/2 multi-spectral Earth Observation data via MoCo-v2/DINO)
outperforms the frozen natural-image EVA-02-CLIP ViT-L/14 backbone on
bitemporal change detection.

NOTE: This is an alternative encoder experiment, NOT the primary pipeline.
EVA-02-CLIP remains the default and primary backbone.
=============================================================================
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
import torchvision.models as models
from transformers import CLIPImageProcessor


class SSL4EOResNet50Backbone(nn.Module):
    """
    ResNet-50 backbone adapted for SSL4EO weights with token projection.

    Extracts stage 4 convolutional feature maps (stride 32, 2048 channels),
    projects them to 1024 dimensions via 1x1 convolution, and resamples
    spatially to a 36x36 grid (1296 tokens) to match the spatial token
    interface expected by TemporalFusionModule and ChangeDecoder.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        target_dim: int = 1024,
        target_spatial_size: int = 36,
    ):
        super().__init__()
        self.target_dim = target_dim
        self.target_spatial_size = target_spatial_size
        self.num_patches = target_spatial_size * target_spatial_size  # 36*36 = 1296

        # Standard ResNet-50 architecture
        self.resnet = models.resnet50(weights=None)
        # Remove average pooling and final classification layer
        self.resnet.fc = nn.Identity()
        self.resnet.avgpool = nn.Identity()

        # Projection from ResNet layer4 (2048 channels) to target token dimension (1024 channels)
        self.proj_conv = nn.Sequential(
            nn.Conv2d(2048, target_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(target_dim),
            nn.ReLU(inplace=True),
        )

        # Load weights if checkpoint provided
        self.load_ssl4eo_weights(checkpoint_path)

        # Freeze entire backbone and projection (per constraint: starts frozen)
        self.freeze()

    def freeze(self):
        """Freeze all backbone and projection parameters."""
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    def load_ssl4eo_weights(self, checkpoint_path: Optional[str]):
        """
        Load SSL4EO pretrained weights from checkpoint file.

        Supports standard SSL4EO-S12 / MoCo-v2 / DINO / TorchGeo checkpoint structures:
        - Keys prefixed with 'module.encoder_q.', 'module.', 'encoder.', or 'backbone.'
        - Handles checkpoint dict wrappers ('state_dict', 'model', 'teacher', etc.)
        """
        if not checkpoint_path:
            print("[SSL4EO ResNet-50] No checkpoint path specified. Initialized with uninitialized weights.")
            print("  To load SSL4EO weights, specify --ssl4eo_checkpoint_path /path/to/ssl4eo_s12_resnet50.pth")
            return

        if not os.path.exists(checkpoint_path):
            print(f"[SSL4EO ResNet-50] Warning: Checkpoint file not found: {checkpoint_path}")
            print("  Falling back to uninitialized weights.")
            return

        print(f"[SSL4EO ResNet-50] Loading weights from: {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(checkpoint, dict):
                # Try common checkpoint container keys
                for key in ["state_dict", "model", "teacher", "student"]:
                    if key in checkpoint:
                        checkpoint = checkpoint[key]
                        break

            # Strip common distributed/SSL prefixes
            cleaned_state = {}
            for k, v in checkpoint.items():
                name = k
                for prefix in [
                    "module.encoder_q.",
                    "module.encoder.",
                    "module.backbone.",
                    "module.",
                    "encoder_q.",
                    "encoder.",
                    "backbone.",
                ]:
                    if name.startswith(prefix):
                        name = name[len(prefix):]
                cleaned_state[name] = v

            # Load matching weights into ResNet-50
            missing, unexpected = self.resnet.load_state_dict(cleaned_state, strict=False)
            matched = len(cleaned_state) - len(unexpected)
            print(f"[SSL4EO ResNet-50] Successfully loaded {matched} matching weight tensors.")
            if missing:
                print(f"  Missing keys in backbone: {len(missing)}")
        except Exception as e:
            print(f"[SSL4EO ResNet-50] Error loading checkpoint: {e}")
            print("  Continuing with default initialization.")

    def forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract convolutional feature map through ResNet-50 layers 1-4.
        Input:  [B, 3, H, W]
        Output: [B, 2048, H/32, W/32]
        """
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)  # [B, 2048, H/32, W/32]
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input image to spatial token sequence.

        Args:
            x: [B, 3, H, W] input image tensor (e.g. 504x504 or 512x512)

        Returns:
            tokens: [B, 1296, 1024] spatial tokens matching ViT-L/14 patch grid
        """
        B = x.shape[0]

        # 1. Forward through ResNet convolutional stages: [B, 2048, H_conv, W_conv]
        feat_conv = self.forward_conv(x)

        # 2. Project channels 2048 -> 1024: [B, 1024, H_conv, W_conv]
        feat_proj = self.proj_conv(feat_conv)

        # 3. Resample spatial grid to exact target size (36x36): [B, 1024, 36, 36]
        if feat_proj.shape[-2:] != (self.target_spatial_size, self.target_spatial_size):
            feat_resampled = F.interpolate(
                feat_proj,
                size=(self.target_spatial_size, self.target_spatial_size),
                mode="bilinear",
                align_corners=False,
            )
        else:
            feat_resampled = feat_proj

        # 4. Reshape to token sequence: [B, 36*36, 1024] = [B, 1296, 1024]
        tokens = feat_resampled.permute(0, 2, 3, 1).reshape(B, self.num_patches, self.target_dim)
        return tokens


class SSL4EOResNet50VisionTower(nn.Module):
    """
    Vision Tower wrapper for SSL4EO ResNet-50.

    Exposes the exact same interface as StandaloneCLIPVisionTower so it can
    be swapped in place of CLIP in train_change.py and BiTemporalChangeModule:
        - .forward(images) -> [B, num_patches, hidden_size]
        - .hidden_size = 1024
        - .num_patches = 1296 (36x36)
        - .image_processor
        - .is_loaded
        - .load_model()
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        image_size: int = 504,
        target_dim: int = 1024,
    ):
        super().__init__()
        self.checkpoint_path = checkpoint_path
        self.image_size = image_size
        self._hidden_size = target_dim
        self._spatial_size = 36
        self._num_patches = self._spatial_size * self._spatial_size  # 1296
        self.is_loaded = False

        self.backbone: Optional[SSL4EOResNet50Backbone] = None
        self.image_processor = None

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def num_patches(self) -> int:
        return self._num_patches

    @property
    def spatial_size(self) -> int:
        return self._spatial_size

    def load_model(self):
        """Instantiate backbone and image processor."""
        print(f"[SSL4EOResNet50VisionTower] Initializing SSL4EO ResNet-50 Vision Tower...")
        self.backbone = SSL4EOResNet50Backbone(
            checkpoint_path=self.checkpoint_path,
            target_dim=self._hidden_size,
            target_spatial_size=self._spatial_size,
        )
        # Reuse standard CLIP image processor for matching 504x504 padding/normalization
        self.image_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.is_loaded = True
        print(f"  Loaded. hidden_size={self.hidden_size}, num_patches={self.num_patches} ({self.spatial_size}x{self.spatial_size})")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode images to spatial token sequence.
        Args:
            images: [B, 3, H, W]
        Returns:
            [B, 1296, 1024]
        """
        if not self.is_loaded or self.backbone is None:
            raise RuntimeError("SSL4EOResNet50VisionTower must be loaded via .load_model() before forward pass.")
        return self.backbone(images)


class SSL4EOResNet50Encoder(nn.Module):
    """
    Siamese Encoder Wrapper for SSL4EO ResNet-50.

    Replicates the exact Siamese signature of SharedChangeEncoder:
        - .encode_single(image) -> [B, 1296, 1024]
        - .forward(image_t1, image_t2) -> (f1, f2) both [B, 1296, 1024]
        - .hidden_size = 1024
        - .num_patches = 1296
        - .spatial_size = 36
    """

    def __init__(self, vision_tower: SSL4EOResNet50VisionTower):
        super().__init__()
        self.vision_tower = vision_tower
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
        return self.vision_tower.spatial_size

    @torch.no_grad()
    def encode_single(self, image: torch.Tensor) -> torch.Tensor:
        return self.vision_tower(image)

    @torch.no_grad()
    def forward(
        self, image_t1: torch.Tensor, image_t2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f1 = self.encode_single(image_t1)
        f2 = self.encode_single(image_t2)
        return f1, f2
