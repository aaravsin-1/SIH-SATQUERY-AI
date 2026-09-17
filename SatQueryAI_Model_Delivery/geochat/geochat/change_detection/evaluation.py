"""
Evaluation metrics for bitemporal change detection.

Supports:
    1. Binary change detection: IoU, Precision, Recall, F1, Dice
    2. Semantic segmentation: mIoU (Stage 2+)
    3. Semantic change: transition accuracy (Stage 2+)
    4. VQA: exact match, text similarity (Stage 3+)
    5. Grounding: region IoU (if GT regions available)

Evaluation distinguishes:
    - unchanged
    - changed
    - unknown/cloud-obscured (excluded from metrics)

Cloud-obscured areas are NOT counted as negatives.
"""

import torch
import numpy as np
from typing import Dict, Optional, List


class BinaryChangeMetrics:
    """
    Computes binary change detection metrics.

    Handles validity masking — cloud-obscured pixels are excluded.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.tp = 0  # true positive
        self.fp = 0  # false positive
        self.tn = 0  # true negative
        self.fn = 0  # false negative

    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        validity_mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            predictions: [B, N] or [B, N, 1] binary predictions (0/1)
            targets: [B, N] or [B, N, 1] ground truth (0/1)
            validity_mask: [B, N] True = valid pixel
        """
        preds = predictions.reshape(-1).float()
        tgts = targets.reshape(-1).float()

        if validity_mask is not None:
            mask = validity_mask.reshape(-1).bool()
            preds = preds[mask]
            tgts = tgts[mask]

        self.tp += ((preds == 1) & (tgts == 1)).sum().item()
        self.fp += ((preds == 1) & (tgts == 0)).sum().item()
        self.tn += ((preds == 0) & (tgts == 0)).sum().item()
        self.fn += ((preds == 0) & (tgts == 1)).sum().item()

    def compute(self) -> Dict[str, float]:
        eps = 1e-7
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        dice = 2 * self.tp / (2 * self.tp + self.fp + self.fn + eps)
        accuracy = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "dice": dice,
            "accuracy": accuracy,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
        }


class SemanticSegmentationMetrics:
    """Computes mean IoU for semantic segmentation (Stage 2+)."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.confusion = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )

    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        validity_mask: Optional[torch.Tensor] = None,
    ):
        preds = predictions.reshape(-1).cpu().numpy()
        tgts = targets.reshape(-1).cpu().numpy()

        if validity_mask is not None:
            mask = validity_mask.reshape(-1).cpu().numpy().astype(bool)
            preds = preds[mask]
            tgts = tgts[mask]

        # Filter valid class indices
        valid = (tgts >= 0) & (tgts < self.num_classes)
        preds = preds[valid]
        tgts = tgts[valid]

        for p, t in zip(preds, tgts):
            self.confusion[int(t), int(p)] += 1

    def compute(self) -> Dict[str, float]:
        ious = []
        for c in range(self.num_classes):
            tp = self.confusion[c, c]
            fp = self.confusion[:, c].sum() - tp
            fn = self.confusion[c, :].sum() - tp
            iou = tp / (tp + fp + fn + 1e-7)
            ious.append(iou)

        return {
            "miou": np.mean(ious),
            "per_class_iou": ious,
        }


def evaluate_change_detection(
    model,
    dataloader,
    device: str = "cuda",
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Run full evaluation on a dataset.

    Args:
        model: BiTemporalChangeModule
        dataloader: DataLoader yielding batches with targets
        device: compute device
        threshold: probability threshold for binary prediction

    Returns:
        dict of metric results
    """
    model.eval()
    metrics = BinaryChangeMetrics()

    with torch.no_grad():
        for batch in dataloader:
            image_t1 = batch["image_t1"].to(device)
            image_t2 = batch["image_t2"].to(device)
            cloud_t1 = batch.get("cloud_mask_t1")
            cloud_t2 = batch.get("cloud_mask_t2")
            if cloud_t1 is not None:
                cloud_t1 = cloud_t1.to(device)
            if cloud_t2 is not None:
                cloud_t2 = cloud_t2.to(device)

            outputs = model(
                image_t1, image_t2,
                cloud_mask_t1=cloud_t1,
                cloud_mask_t2=cloud_t2,
            )

            change_probs = outputs["change_probs"]  # [B, N, 1]
            binary_preds = (change_probs > threshold).float()

            if "change_targets" in batch:
                targets = batch["change_targets"].to(device)
                validity = model.cloud_handler(cloud_t1, cloud_t2)
                metrics.update(binary_preds, targets, validity)

    return metrics.compute()
