"""
Region Extractor — identifies high-confidence change regions and pools features.

Takes the spatial change map and feature map from the ChangeDecoder,
identifies distinct changed regions, and extracts per-region feature vectors.

Each region retains:
    - Spatial location (bbox in normalized coordinates)
    - Change confidence (mean probability within region)
    - Pooled change feature vector
    - Pooled T1 feature (for direction: what was there before)
    - Pooled T2 feature (for direction: what is there now)

These region features are what get projected into GeoChat's embedding space.

IMPORTANT: Semantic labels (e.g. "agriculture → building") are NOT hard-coded.
They come from the SemanticChangeHead if trained, or from GeoChat's language
generation given the change tokens.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import math


class RegionExtractor(nn.Module):
    """
    Extracts region-level change features from spatial change predictions.

    Strategy:
        1. Threshold the change probability map
        2. Find connected components (changed regions)
        3. For each region, pool features via masked average
        4. Return up to max_regions feature vectors + metadata

    Since we operate on the patch grid (36×36), not full pixel resolution,
    "connected components" uses a simple grid-based approach.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        max_regions: int = 16,
        min_region_area: int = 2,  # min patches (not pixels)
        confidence_threshold: float = 0.5,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_regions = max_regions
        self.min_region_area = min_region_area
        self.confidence_threshold = confidence_threshold

        # Learnable global change summary token
        # This single token summarizes the overall change status
        self.global_change_token = nn.Parameter(
            torch.randn(1, 1, feature_dim) * 0.02
        )

    def _find_connected_components(
        self, binary_map: torch.Tensor
    ) -> torch.Tensor:
        """
        Simple connected components on a 2D binary grid.
        Uses iterative flood fill with deque for O(1) pops and immediate marking.

        Args:
            binary_map: [H, W] boolean tensor

        Returns:
            labels: [H, W] integer tensor, 0 = background, 1..N = components
        """
        from collections import deque
        h, w = binary_map.shape
        binary_np = binary_map.cpu().numpy()
        labels = torch.zeros(h, w, dtype=torch.long)
        labels_np = labels.numpy()
        current_label = 0

        for i in range(h):
            for j in range(w):
                if binary_np[i, j] and labels_np[i, j] == 0:
                    current_label += 1
                    labels_np[i, j] = current_label
                    queue = deque([(i, j)])
                    while queue:
                        ci, cj = queue.popleft()
                        for ni, nj in ((ci - 1, cj), (ci + 1, cj), (ci, cj - 1), (ci, cj + 1)):
                            if (
                                0 <= ni < h
                                and 0 <= nj < w
                                and binary_np[ni, nj]
                                and labels_np[ni, nj] == 0
                            ):
                                labels_np[ni, nj] = current_label
                                queue.append((ni, nj))

        return torch.from_numpy(labels_np).to(binary_map.device)

    def forward(
        self,
        change_probs: torch.Tensor,
        change_features: torch.Tensor,
        f1: Optional[torch.Tensor] = None,
        f2: Optional[torch.Tensor] = None,
        spatial_size: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Extract region-level features from spatial change predictions.

        Args:
            change_probs: [B, N, 1] — change probability per patch
            change_features: [B, N, D] — change feature per patch
            f1: [B, N, C] — T1 encoder features (optional, for direction)
            f2: [B, N, C] — T2 encoder features (optional, for direction)
            spatial_size: int — side length of patch grid (e.g. 36)

        Returns:
            dict with:
                "region_features": [B, max_regions, D] — padded region features
                "region_mask": [B, max_regions] — True where region exists
                "region_bboxes": [B, max_regions, 4] — normalized bboxes [x1,y1,x2,y2]
                "region_confidences": [B, max_regions] — mean change prob per region
                "global_feature": [B, 1, D] — global change summary
                "num_regions": [B] — actual number of regions per sample
        """
        B, N, D = change_features.shape
        if spatial_size is None:
            spatial_size = int(math.sqrt(N))
        assert spatial_size * spatial_size == N, (
            f"N={N} is not a perfect square, spatial_size={spatial_size}"
        )

        device = change_features.device

        # Initialize outputs
        region_features = torch.zeros(B, self.max_regions, D, device=device)
        region_mask = torch.zeros(B, self.max_regions, dtype=torch.bool, device=device)
        region_bboxes = torch.zeros(B, self.max_regions, 4, device=device)
        region_confidences = torch.zeros(B, self.max_regions, device=device)
        num_regions = torch.zeros(B, dtype=torch.long, device=device)

        # Global change summary: attention-weighted pool over all patches
        # Weight by change probability
        weights = change_probs.squeeze(-1)  # [B, N]
        weights_sum = weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        weights_norm = weights / weights_sum  # [B, N]
        global_feature = torch.bmm(
            weights_norm.unsqueeze(1), change_features
        )  # [B, 1, D]
        # Add learnable global token
        global_feature = global_feature + self.global_change_token.expand(B, -1, -1)

        # Per-sample region extraction
        for b in range(B):
            probs_2d = change_probs[b, :, 0].reshape(spatial_size, spatial_size)
            feats_2d = change_features[b].reshape(spatial_size, spatial_size, D)

            # Threshold
            binary = probs_2d > self.confidence_threshold

            if not binary.any():
                continue

            # Connected components
            labels = self._find_connected_components(binary)
            unique_labels = labels.unique()
            unique_labels = unique_labels[unique_labels > 0]  # skip background

            # Sort regions by area (largest first)
            region_areas = []
            for lbl in unique_labels:
                area = (labels == lbl).sum().item()
                if area >= self.min_region_area:
                    region_areas.append((lbl.item(), area))
            region_areas.sort(key=lambda x: -x[1])

            # Extract features for top-k regions
            n_regions = min(len(region_areas), self.max_regions)
            num_regions[b] = n_regions

            for r_idx, (lbl, area) in enumerate(region_areas[:n_regions]):
                mask_2d = (labels == lbl)  # [H, W]
                mask_1d = mask_2d.reshape(-1)  # [N]

                # Masked average pooling of change features
                masked_feats = change_features[b][mask_1d]  # [K, D]
                region_features[b, r_idx] = masked_feats.mean(dim=0)

                # Confidence: mean change probability in region
                region_confidences[b, r_idx] = change_probs[b, mask_1d, 0].mean()

                # Bounding box (normalized to [0, 1])
                rows = mask_2d.any(dim=1).nonzero(as_tuple=True)[0]
                cols = mask_2d.any(dim=0).nonzero(as_tuple=True)[0]
                y1 = rows.min().float() / spatial_size
                y2 = (rows.max().float() + 1) / spatial_size
                x1 = cols.min().float() / spatial_size
                x2 = (cols.max().float() + 1) / spatial_size
                region_bboxes[b, r_idx] = torch.tensor(
                    [x1, y1, x2, y2], device=device
                )

                region_mask[b, r_idx] = True

        return {
            "region_features": region_features,
            "region_mask": region_mask,
            "region_bboxes": region_bboxes,
            "region_confidences": region_confidences,
            "global_feature": global_feature,
            "num_regions": num_regions,
        }
