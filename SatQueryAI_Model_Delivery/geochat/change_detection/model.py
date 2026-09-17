"""
BiTemporalChangeModule — the full end-to-end change detection pipeline.

Connects:
    SharedEncoder → TemporalFusion → ChangeDecoder → RegionExtractor → ChangeProjector

Two operating modes:
    MODE A: Normal GeoChat image understanding (change module inactive)
    MODE B: GeoChat + bitemporal change tokens

Tensor shapes at every stage (for B=1, 504×504 input, patch_size=14):
    T1, T2:          [1, 3, 504, 504]
    F1, F2:          [1, 1296, 1024]     (36×36 patches, CLIP hidden)
    concat input:    [1, 1296, 3072]     (3 × 1024)
    fused:           [1, 1296, 512]      (fusion_hidden_dim)
    change_features: [1, 1296, 256]      (change_feature_dim)
    change_logits:   [1, 1296, 1]        (binary per patch)
    region_features: [1, 16, 256]        (max_regions × feature_dim)
    global_feature:  [1, 1, 256]         (attention-pooled)
    change_tokens:   [1, 17, 4096]       (1 global + 16 regions, LLM dim)
"""

import os
import sys
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

from .config import ChangeDetectionConfig
from .encoder import SharedChangeEncoder
from .temporal_fusion import TemporalFusionModule
from .change_decoder import ChangeDecoder, SemanticChangeHead
from .region_extractor import RegionExtractor
from .projector.change_projector import ChangeProjector
from .cloud_mask import CloudMaskHandler
from .losses import ChangeLoss, SemanticChangeLoss


class BiTemporalChangeModule(nn.Module):
    """
    Full bitemporal change detection module for GeoChat.

    This module:
        1. Encodes T1 and T2 through GeoChat's shared CLIP encoder
        2. Fuses temporal features (preserving direction)
        3. Decodes binary + semantic change predictions
        4. Extracts region-level change features
        5. Projects them into GeoChat's LLM embedding space
        6. Produces change tokens for LLM injection

    The encoder is always frozen (shared with GeoChat).
    Other components are trainable depending on training stage.
    """

    def __init__(self, config: ChangeDetectionConfig, vision_tower: nn.Module):
        """
        Args:
            config: ChangeDetectionConfig with all hyperparameters
            vision_tower: GeoChat's CLIPVisionTower (already loaded, shared)
        """
        super().__init__()
        self.config = config

        # ── Shared Encoder (frozen, reuses GeoChat's CLIP or SSL4EO ResNet-50) ───
        if getattr(config, "encoder_type", "eva_clip") == "ssl4eo_resnet50":
            from .encoders.ssl4eo_resnet50 import SSL4EOResNet50Encoder
            if isinstance(vision_tower, SSL4EOResNet50Encoder):
                self.encoder = vision_tower
            else:
                self.encoder = SSL4EOResNet50Encoder(vision_tower)
        else:
            self.encoder = SharedChangeEncoder(
                vision_tower,
                use_lora=getattr(config, "use_lora_backbone", False),
            )
        encoder_dim = self.encoder.hidden_size  # 1024
        spatial_size = self.encoder.spatial_size  # 36

        # ── Temporal Fusion ──────────────────────────────────────────
        self.temporal_fusion = TemporalFusionModule(
            encoder_dim=encoder_dim,
            hidden_dim=config.fusion_hidden_dim,
            num_layers=config.fusion_num_layers,
            dropout=config.fusion_dropout,
            fusion_type=config.fusion_type,
        )

        # ── Change Decoder ───────────────────────────────────────────
        self.change_decoder = ChangeDecoder(
            input_dim=config.fusion_hidden_dim,
            feature_dim=config.change_feature_dim,
            num_layers=config.decoder_num_layers,
        )

        # ── Semantic Heads (optional, Stage 2+) ─────────────────────
        self.semantic_head = None
        if config.enable_semantic_heads:
            self.semantic_head = SemanticChangeHead(
                feature_dim=config.change_feature_dim,
                num_landcover_classes=config.num_landcover_classes,
                enable_transition=config.enable_transition_head,
            )

        # ── Region Extractor ─────────────────────────────────────────
        self.region_extractor = RegionExtractor(
            feature_dim=config.change_feature_dim,
            max_regions=config.max_change_regions,
            min_region_area=config.min_region_area,
            confidence_threshold=config.confidence_threshold,
        )

        # ── Change Projector → GeoChat LLM (Stage 3+: 64 Continuous Spatial Tokens) ──
        self.change_projector = ChangeProjector(
            input_dim=config.change_feature_dim,
            hidden_dim=config.projector_hidden_dim,
            output_dim=config.projector_output_dim,
            pool_tokens=getattr(config, "pool_tokens", 64),
            use_weighted_pooling=getattr(config, "use_weighted_pooling", True),
            use_positional_embedding=getattr(config, "use_positional_embedding", True),
            use_aux_binary_loss=getattr(config, "use_aux_binary_loss", True),
        )

        # ── Cloud Mask Handler ───────────────────────────────────────
        self.cloud_handler = CloudMaskHandler(
            source=config.cloud_mask_source,
            spatial_size=spatial_size,
        )

        # ── Losses ───────────────────────────────────────────────────
        self.change_loss_fn = ChangeLoss(
            loss_type=config.loss_type,
            focal_alpha=config.focal_alpha,
            focal_gamma=config.focal_gamma,
        )
        if config.enable_semantic_heads:
            tr_weights = None
            if getattr(config, "use_transition_weights", False):
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                weights_path = os.path.join(project_root, "data", "second_prepared", "transition_weights.pt")
                if os.path.exists(weights_path):
                    tr_weights = torch.load(weights_path, map_location="cpu")
                    cap = getattr(config, "transition_weight_cap", 20.0)
                    tr_weights = torch.clamp(tr_weights, max=cap)
                    print(f"Loaded 49-class transition weights from {weights_path} (cap={cap}x)", file=sys.stderr)

            self.semantic_loss_fn = SemanticChangeLoss(
                lambda_change=config.lambda_change,
                lambda_t1=config.lambda_t1_seg,
                lambda_t2=config.lambda_t2_seg,
                lambda_transition=config.lambda_transition,
                transition_weights=tr_weights,
                focal_alpha=config.focal_alpha,
                focal_gamma=config.focal_gamma,
                loss_type=config.loss_type,
            )

    def forward(
        self,
        image_t1: torch.Tensor,
        image_t2: torch.Tensor,
        cloud_mask_t1: Optional[torch.Tensor] = None,
        cloud_mask_t2: Optional[torch.Tensor] = None,
        change_targets: Optional[torch.Tensor] = None,
        semantic_targets: Optional[Dict[str, torch.Tensor]] = None,
        extract_regions: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass through the change detection pipeline.

        Args:
            image_t1: [B, 3, H, W] preprocessed T1 image
            image_t2: [B, 3, H, W] preprocessed T2 image
            cloud_mask_t1: [B, H, W] optional validity mask for T1
            cloud_mask_t2: [B, H, W] optional validity mask for T2
            change_targets: [B, N, 1] optional ground truth change mask
                           (N = num_patches, at patch resolution)
            semantic_targets: optional dict with "semantic_t1", "semantic_t2",
                             "transition" ground truth tensors
            extract_regions: optional bool to force or skip region extraction.
                             Default: True only for Stage 3+ or when explicitly requested.

        Returns:
            dict with:
                --- Predictions ---
                "change_logits": [B, N, 1]
                "change_probs": [B, N, 1]
                "change_features": [B, N, D]
                "region_features": [B, R, D] (if extract_regions)
                "region_mask": [B, R] (if extract_regions)
                "region_bboxes": [B, R, 4] (if extract_regions)
                "region_confidences": [B, R] (if extract_regions)
                "num_regions": [B] (if extract_regions)
                --- GeoChat integration ---
                "change_tokens": [B, T, 4096] (if extract_regions)
                "change_token_mask": [B, T] (if extract_regions)
                --- Losses (if targets provided) ---
                "loss_change": scalar
                "loss_total": scalar
                --- Semantic (Stage 2+, if enabled) ---
                "t1_logits", "t2_logits", "transition_logits": if semantic head
        """
        if extract_regions is None:
            # During Stage 1 & 2, region extraction is unused and wastes significant CPU time
            # with flood-fill loops and CUDA device syncs. Only enable in Stage 3+ (for LLM tokens).
            extract_regions = (self.config.training_stage >= 3)

        # 1. Cloud / validity masking
        validity_mask = self.cloud_handler(
            cloud_mask_t1, cloud_mask_t2
        )

        # 2. Encode both images through shared CLIP
        f1, f2 = self.encoder(image_t1, image_t2)
        # f1, f2: [B, N, 1024]

        # 3. Temporal fusion
        fused = self.temporal_fusion(f1, f2, validity_mask)
        # fused: [B, N, 512]

        # 4. Change decoding
        decoder_out = self.change_decoder(fused, validity_mask)
        # decoder_out: change_logits [B,N,1], change_probs [B,N,1],
        #              change_features [B,N,256]

        outputs = {**decoder_out}

        # 5. Semantic heads (Stage 2+)
        if self.semantic_head is not None:
            sem_out = self.semantic_head(
                decoder_out["change_features"], f1, f2
            )
            outputs.update(sem_out)

        # 6. Change Projector (Stage 3+: project 64 continuous tokens into GeoChat LLM)
        if self.config.training_stage >= 3 or extract_regions:
            proj_out = self.change_projector(
                change_features=decoder_out["change_features"],
                change_prob=decoder_out["change_probs"],
                return_aux=True,
            )
            if isinstance(proj_out, dict):
                outputs["change_tokens"] = proj_out["change_tokens"]
                outputs["aux_logits"] = proj_out.get("aux_logits")
                outputs["pooled_features"] = proj_out.get("pooled_features")
            else:
                outputs["change_tokens"] = proj_out
            outputs["change_token_mask"] = torch.ones(
                decoder_out["change_features"].shape[0],
                outputs["change_tokens"].shape[1],
                dtype=torch.bool,
                device=decoder_out["change_features"].device,
            )

        # 8. Compute losses if targets provided
        if change_targets is not None:
            if self.semantic_head is not None and semantic_targets is not None:
                targets = {"change_mask": change_targets, **semantic_targets}
                loss_dict = self.semantic_loss_fn(outputs, targets, validity_mask)
                outputs.update(loss_dict)
            else:
                loss = self.change_loss_fn(
                    decoder_out["change_logits"],
                    change_targets,
                    validity_mask,
                )
                outputs["loss_change"] = loss
                outputs["loss_total"] = loss

        return outputs

    def get_change_tokens(
        self,
        image_t1: torch.Tensor,
        image_t2: torch.Tensor,
        cloud_mask_t1: Optional[torch.Tensor] = None,
        cloud_mask_t2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convenience method: run the full pipeline and return only
        the change tokens ready for GeoChat LLM injection.

        Returns:
            change_tokens: [B, T, 4096]
            change_token_mask: [B, T]
        """
        with torch.no_grad():
            outputs = self.forward(
                image_t1, image_t2,
                cloud_mask_t1, cloud_mask_t2,
                extract_regions=True,
            )
        return outputs["change_tokens"], outputs["change_token_mask"]
