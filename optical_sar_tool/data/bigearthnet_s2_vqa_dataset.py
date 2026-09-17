"""
Dataset for S2-only GeoChat training on BigEarthNet.txt VQA data.
Loads only S2 (optical) patches — no SAR. Uses DeCUR S2 tower only,
passes zeros for S1 through FusionAdapter.
"""
from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom as scipy_zoom
from torch.utils.data import Dataset

from data.preprocessing import preprocess_optical, load_geotiff

logger = logging.getLogger(__name__)

S2_BAND_ORDER = [
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B11", "B12",
]
TARGET_H, TARGET_W = 120, 120


class BigEarthNetS2VQADataset(Dataset):
    """
    Each sample returns:
        optical   : (13, 120, 120) float32 tensor (preprocessed S2)
        question  : str  (the input/question text)
        answer    : str  (the expected output/answer)
        task_type : str  (binary / mcq / bounding box / captioning)
    """

    def __init__(
        self,
        index_parquet: str,
        s2_root: str = "real_data/BigEarthNet-S2",
    ):
        self.df = pd.read_parquet(index_parquet)
        self.s2_root = Path(s2_root)
        logger.info(
            "BigEarthNetS2VQA: %d samples, S2 root=%s",
            len(self.df), self.s2_root,
        )

    def __len__(self):
        return len(self.df)

    def _load_s2(self, patch_id: str) -> np.ndarray:
        s2_dir = self.s2_root / patch_id
        bands = []
        for band in S2_BAND_ORDER:
            f = s2_dir / f"{patch_id}_{band}.tif"
            b = load_geotiff(f)
            h, w = b.shape[1], b.shape[2]
            if h != TARGET_H or w != TARGET_W:
                b = scipy_zoom(b, (1, TARGET_H / h, TARGET_W / w), order=1)
            bands.append(b)
        # B01..B12 → 12 bands, but preprocess_optical expects 13 (with B10)
        # BigEarthNet v2 has 12 bands (no B10). We insert a zero band at index 9
        # to match the 13-band layout: B01..B09, B10(zero), B11, B12
        raw = np.concatenate(bands, axis=0)  # (12, H, W)
        # Insert zero band for B10 at position 9
        b10 = np.zeros((1, TARGET_H, TARGET_W), dtype=raw.dtype)
        raw = np.concatenate([raw[:9], b10, raw[9:]], axis=0)  # (13, H, W)
        return raw

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        patch_id = row["patch_id"]

        # Load and preprocess S2
        s2_raw = self._load_s2(patch_id)
        optical = preprocess_optical(s2_raw)  # (13, 120, 120) tensor

        question = row["input"]
        answer = row["output"]
        task_type = row["type"]

        return {
            "optical": optical,
            "question": question,
            "answer": answer,
            "task_type": task_type,
        }
