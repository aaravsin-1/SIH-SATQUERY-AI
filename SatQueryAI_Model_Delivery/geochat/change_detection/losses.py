"""
Loss functions for bitemporal change detection training.

Handles the severe class imbalance in change detection:
most pixels are unchanged, so naive BCE would learn to predict "no change"
everywhere and still get high accuracy.

Stage 1: Binary change detection
    - Focal loss (default): down-weights easy examples, focuses on hard ones
    - Dice loss: directly optimizes spatial overlap
    - Combined focal + dice

Stage 2: Semantic change detection
    - T1 segmentation loss (CE)
    - T2 segmentation loss (CE)
    - Transition loss (CE over N×N classes)

All losses support validity masking — invalid (cloud-obscured) pixels
are excluded from loss computation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class FocalLoss(nn.Module):
    """
    Focal loss for binary classification.
    FL(p) = -alpha * (1-p)^gamma * log(p)

    Handles class imbalance by down-weighting easy negatives.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            logits: [B, N, 1] raw logits
            targets: [B, N, 1] binary targets (0 or 1)
            mask: [B, N] validity mask (True = include in loss)

        Returns:
            scalar loss
        """
        probs = torch.sigmoid(logits)
        # Binary cross entropy per element
        bce = F.binary_cross_entropy_with_logits(
            logits, targets.float(), reduction="none"
        )

        # Focal modulation
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        # Alpha weighting
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        loss = alpha_t * focal_weight * bce  # [B, N, 1]

        if mask is not None:
            mask = mask.unsqueeze(-1).float()  # [B, N, 1]
            loss = loss * mask
            return loss.sum() / mask.sum().clamp(min=1.0)
        return loss.mean()


class DiceLoss(nn.Module):
    """
    Dice loss for binary segmentation.
    Directly optimizes the Dice coefficient (F1 score).
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits).squeeze(-1)  # [B, N]
        targets = targets.squeeze(-1).float()  # [B, N]

        if mask is not None:
            probs = probs * mask.float()
            targets = targets * mask.float()

        intersection = (probs * targets).sum(dim=-1)
        union = probs.sum(dim=-1) + targets.sum(dim=-1)
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class ChangeLoss(nn.Module):
    """
    Combined loss for binary change detection (Stage 1).
    """

    def __init__(
        self,
        loss_type: str = "focal",
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.loss_type = loss_type

        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.dice = DiceLoss()

    def forward(
        self,
        change_logits: torch.Tensor,
        change_targets: torch.Tensor,
        validity_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            change_logits: [B, N, 1] from ChangeDecoder
            change_targets: [B, N, 1] ground truth (0/1)
            validity_mask: [B, N] True = valid (not cloud-obscured)
        """
        if self.loss_type == "focal":
            return self.focal(change_logits, change_targets, validity_mask)
        elif self.loss_type == "dice":
            return self.dice(change_logits, change_targets, validity_mask)
        elif self.loss_type == "focal_dice":
            return (
                self.focal(change_logits, change_targets, validity_mask)
                + self.dice(change_logits, change_targets, validity_mask)
            )
        elif self.loss_type == "bce":
            loss = F.binary_cross_entropy_with_logits(
                change_logits, change_targets.float(), reduction="none"
            )
            if validity_mask is not None:
                mask = validity_mask.unsqueeze(-1).float()
                loss = loss * mask
                return loss.sum() / mask.sum().clamp(min=1.0)
            return loss.mean()
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")


class SemanticChangeLoss(nn.Module):
    """
    Combined loss for semantic change detection (Stage 2).

    L = λ_change * L_change
      + λ_t1 * L_t1_seg
      + λ_t2 * L_t2_seg
      + λ_transition * L_transition

    All lambdas are configurable.
    Not all datasets have all labels — missing labels are simply skipped.
    """

    def __init__(
        self,
        lambda_change: float = 2.0,
        lambda_t1: float = 0.2,
        lambda_t2: float = 0.2,
        lambda_transition: float = 0.2,
        transition_weights: Optional[torch.Tensor] = None,
        focal_alpha: float = 0.60,
        focal_gamma: float = 2.0,
        loss_type: str = "focal_dice",
    ):
        super().__init__()
        self.lambda_change = lambda_change
        self.lambda_t1 = lambda_t1
        self.lambda_t2 = lambda_t2
        self.lambda_transition = lambda_transition

        self.change_loss = ChangeLoss(
            loss_type=loss_type,
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
        )
        self.seg_loss = nn.CrossEntropyLoss(ignore_index=-1, reduction="mean")
        if transition_weights is not None:
            self.register_buffer("transition_weights", transition_weights.float())
            self.transition_loss = nn.CrossEntropyLoss(
                weight=self.transition_weights, ignore_index=-1, reduction="mean"
            )
        else:
            self.transition_loss = self.seg_loss

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        validity_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs: model predictions dict
            targets: ground truth dict with optional keys:
                "change_mask": [B, N, 1]
                "semantic_t1": [B, N] class indices
                "semantic_t2": [B, N] class indices
                "transition": [B, N] transition class indices
            validity_mask: [B, N]

        Returns:
            dict with individual losses, weighted components, and total
        """
        losses = {}
        total = torch.tensor(0.0, device=next(iter(outputs.values())).device)

        # Binary change loss (always computed if target available)
        if "change_mask" in targets:
            l_change = self.change_loss(
                outputs["change_logits"], targets["change_mask"], validity_mask
            )
            w_change = self.lambda_change * l_change
            losses["loss_change"] = l_change
            losses["w_loss_change"] = w_change
            total = total + w_change

        # T1 segmentation
        if "semantic_t1" in targets and "t1_logits" in outputs:
            t1_logits = outputs["t1_logits"]  # [B, N, C]
            t1_targets = targets["semantic_t1"]  # [B, N]
            if validity_mask is not None:
                t1_targets = t1_targets.clone()
                t1_targets[~validity_mask] = -1  # ignore index
            l_t1 = self.seg_loss(
                t1_logits.reshape(-1, t1_logits.shape[-1]),
                t1_targets.reshape(-1),
            )
            w_t1 = self.lambda_t1 * l_t1
            losses["loss_t1_seg"] = l_t1
            losses["w_loss_t1"] = w_t1
            total = total + w_t1

        # T2 segmentation
        if "semantic_t2" in targets and "t2_logits" in outputs:
            t2_logits = outputs["t2_logits"]
            t2_targets = targets["semantic_t2"]
            if validity_mask is not None:
                t2_targets = t2_targets.clone()
                t2_targets[~validity_mask] = -1
            l_t2 = self.seg_loss(
                t2_logits.reshape(-1, t2_logits.shape[-1]),
                t2_targets.reshape(-1),
            )
            w_t2 = self.lambda_t2 * l_t2
            losses["loss_t2_seg"] = l_t2
            losses["w_loss_t2"] = w_t2
            total = total + w_t2

        # Transition (with per-class inverse-frequency weights if configured)
        if "transition" in targets and "transition_logits" in outputs:
            tr_logits = outputs["transition_logits"]
            tr_targets = targets["transition"]
            if validity_mask is not None:
                tr_targets = tr_targets.clone()
                tr_targets[~validity_mask] = -1
            l_tr = self.transition_loss(
                tr_logits.reshape(-1, tr_logits.shape[-1]),
                tr_targets.reshape(-1),
            )
            w_tr = self.lambda_transition * l_tr
            losses["loss_transition"] = l_tr
            losses["w_loss_transition"] = w_tr
            total = total + w_tr

        losses["loss_total"] = total
        return losses
