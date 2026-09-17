"""
Configuration for the Bitemporal Change Detection module.

All hyperparameters, dimensions, and training settings are centralized here.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict


@dataclass
class ChangeDetectionConfig:
    """Configuration for the bitemporal change detection module."""

    # ── Encoder ──────────────────────────────────────────────────────────
    # Default: "eva_clip" (ViT-L/14). Alternative: "ssl4eo_resnet50" (exploratory RS experiment)
    encoder_type: str = "eva_clip"  # "eva_clip" | "ssl4eo_resnet50"
    ssl4eo_checkpoint_path: Optional[str] = None  # path to SSL4EO ResNet-50 .pth weights
    encoder_feature_dim: int = 1024
    encoder_select_layer: int = -2  # match GeoChat default

    # ── Temporal Fusion ──────────────────────────────────────────────────
    # Input: concat(F1, F2, |F1-F2|) → 3 * encoder_feature_dim
    fusion_type: str = "concat_conv"  # "concat_conv" or "concat_transformer"
    fusion_hidden_dim: int = 512
    fusion_num_layers: int = 2
    fusion_dropout: float = 0.1

    # ── Change Decoder ───────────────────────────────────────────────────
    change_feature_dim: int = 256
    decoder_num_layers: int = 3
    num_change_classes: int = 2  # binary: unchanged / changed

    # ── Semantic Heads (optional, Stage 2+) ──────────────────────────────
    enable_semantic_heads: bool = False
    num_landcover_classes: int = 7  # SECOND dataset: 6 classes + background
    # Transition: num_landcover_classes * num_landcover_classes possible transitions
    enable_transition_head: bool = False

    # ── Region Extraction ────────────────────────────────────────────────
    region_method: str = "threshold_connected"  # or "topk_confidence"
    max_change_regions: int = 16
    min_region_area: int = 32  # minimum pixels to count as a region
    confidence_threshold: float = 0.5
    region_feature_dim: int = 256  # per-region feature vector dim

    # ── Change Projector → GeoChat embedding space ───────────────────────
    # Projects region change features into LLM embedding dim (4096 for Vicuna)
    projector_input_dim: int = 256  # = region_feature_dim
    projector_hidden_dim: int = 1024
    projector_output_dim: int = 4096  # must match LLM hidden_size
    num_change_tokens: int = 16  # max change tokens injected into LLM
    # Includes: per-region tokens + 1 global change summary token
    pool_tokens: int = 64  # spatial pooling token budget for Stage 3 LLM context
    use_weighted_pooling: bool = True  # weight 8x8 pooling by binary change probabilities
    use_positional_embedding: bool = True  # add learned 2D positional embeddings before projection
    use_boundary_tokens: bool = True  # wrap change tokens with <change_start> and <change_end>
    use_aux_binary_loss: bool = True  # auxiliary 8x8 binary change loss during Stage 3 training
    aux_binary_loss_weight: float = 0.1  # weight for auxiliary binary change loss (default: 0.1)

    # ── Cloud / Validity Masking ─────────────────────────────────────────
    enable_cloud_masking: bool = True
    cloud_mask_source: str = "external"  # "external", "qa_band", "none"
    # When external: cloud masks provided as binary arrays in dataset
    # UNKNOWN pixels are excluded from both loss and evaluation

    # ── Registration / Preprocessing ─────────────────────────────────────
    verify_spatial_dims: bool = True
    check_crs: bool = False  # only if geospatial metadata available
    # No built-in registration algorithm; flag mismatches and proceed

    # ── Training Strategy ────────────────────────────────────────────────
    training_stage: int = 1
    # Stage 1: binary change detection only
    # Stage 2: + semantic segmentation + transition
    # Stage 3: + change token alignment with frozen GeoChat
    # Stage 4: + LoRA fine-tuning of GeoChat

    freeze_geochat: bool = True  # Stages 1-3: True. Stage 4: selective unfreeze
    freeze_encoder: bool = True  # CLIP encoder always frozen unless use_lora_backbone=True
    use_lora: bool = False  # Stage 4 LLM LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )

    # ── LoRA Backbone Adaptation (Stage 2/Ablation) ─────────────────────
    use_lora_backbone: bool = False  # Enable LoRA on EVA-02-CLIP's last 4 blocks
    lora_backbone_rank: int = 16
    lora_backbone_alpha: int = 32
    lora_backbone_dropout: float = 0.05
    lora_backbone_layers: List[int] = field(
        default_factory=lambda: [20, 21, 22, 23]
    )
    backbone_lr: float = 1e-5  # Low learning rate for backbone LoRA

    # ── Plateau Detection ────────────────────────────────────────────────
    plateau_threshold: float = 0.015  # < 1.5% relative improvement over patience evaluations
    plateau_patience: int = 3
    early_stop_on_plateau: bool = False

    # ── Loss Weights ─────────────────────────────────────────────────────
    loss_type: str = "focal_dice"  # "focal", "bce", "dice", "focal_dice"
    focal_alpha: float = 0.60
    focal_gamma: float = 2.0
    lambda_change: float = 2.0
    lambda_t1_seg: float = 0.2
    lambda_t2_seg: float = 0.2
    lambda_transition: float = 0.2
    use_transition_weights: bool = True
    transition_weight_cap: float = 20.0
    lambda_lm: float = 1.0  # language modeling loss (Stage 3+)

    # ── Dataset ──────────────────────────────────────────────────────────
    image_size: int = 504  # match GeoChat's CLIP input
    # Dataset fields are all optional — support partial labels
    # Required: image_t1, image_t2
    # Optional: change_mask, semantic_t1, semantic_t2, cloud_mask_t1,
    #           cloud_mask_t2, metadata, text_instruction, text_answer

    # ── Evaluation ───────────────────────────────────────────────────────
    eval_binary_metrics: bool = True  # IoU, precision, recall, F1
    eval_semantic_metrics: bool = False  # mIoU (Stage 2+)
    eval_vqa_metrics: bool = False  # exact match, text gen (Stage 3+)
    eval_grounding_metrics: bool = False  # region IoU (if GT available)

    def __post_init__(self):
        """Validate and derive dependent dimensions."""
        self.projector_input_dim = self.region_feature_dim
        if self.enable_semantic_heads:
            assert self.num_landcover_classes > 1
        if self.training_stage >= 2:
            self.enable_semantic_heads = True
            self.enable_transition_head = True
            self.eval_semantic_metrics = True
        if self.training_stage >= 3:
            self.eval_vqa_metrics = True
        if self.training_stage >= 4:
            self.use_lora = True
            self.freeze_geochat = False
