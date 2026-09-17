"""
Joins BigEarthNet.txt (text-only, from Hugging Face:
BIFOLD-BigEarthNetv2-0/BigEarthNet.txt) against locally-downloaded
BigEarthNet-MM S1+S2 pixel patches, and formats each row as a GeoChat/LLaVA
instruction-tuning example: "USER: <image>\n{question} ASSISTANT: {answer}".

BigEarthNet.txt does NOT ship pixel data (confirmed against the dataset card
and its paper, arXiv:2603.29630) — it references patches via `patch_id`
(Sentinel-2) and `s1_name` (Sentinel-1). You need the actual imagery
downloaded separately (official BigEarthNet-MM v2.0 archives from Zenodo,
https://zenodo.org/records/10891137) and only rows whose referenced patch is
present on disk are usable — everything else is filtered out. This is by
design: it lets you train on whatever subset you've actually downloaded
without needing the full ~110GB.

ASSUMED on-disk layout (standard official BigEarthNet-MM v2.0 extraction) —
verify against what you actually get after extracting the .tar.zst archives,
and adjust `_s2_band_paths` / `_s1_band_paths` below if your extraction tool
laid files out differently:

    s2_dir/<patch_id>/<patch_id>_B02.tif  (... one file per band)
    s1_dir/<s1_name>/<s1_name>_VV.tif
    s1_dir/<s1_name>/<s1_name>_VH.tif

Each S2 patch folder must contain the 12 standard bands
(B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12) as separate single-band
GeoTIFFs — this matches how the official archives ship. If your copy instead
ships one multi-band GeoTIFF per patch, swap `_s2_band_paths`'s per-band
`rasterio.open` loop for a single `load_geotiff` call and drop the band-order
re-stacking (make sure the resulting order still matches
preprocessing.py's assumed order).
"""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from data.preprocessing import preprocess_optical, preprocess_sar, load_geotiff

logger = logging.getLogger(__name__)

S2_BAND_ORDER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]

# Diverse question templates to prevent overfitting to a single phrasing.
# All ask the same thing — land cover classification — so the answer format
# stays consistent while the model learns to generalize across prompt styles.
DIVERSE_QUESTIONS = [
    "What types of land cover are present in this satellite image? List only the classes you are confident about.",
    "Identify the land cover classes visible in this scene. Be precise and do not guess.",
    "Describe the land use types shown in this satellite observation. Only list classes clearly present.",
    "What terrain and vegetation types can you see in this image? List only confirmed classes.",
    "List the exact land cover categories found in this satellite patch. Do not include uncertain classes.",
    "Analyze this satellite image and report only the land cover types you can confirm.",
    "What land cover classes does this remote sensing image contain? Be specific, no guessing.",
    "Classify the land cover types present in this Earth observation. Only include classes with clear evidence.",
]


def _s2_band_paths(s2_dir: Path, patch_id: str) -> Optional[list[Path]]:
    patch_folder = s2_dir / patch_id
    paths = [patch_folder / f"{patch_id}_{b}.tif" for b in S2_BAND_ORDER]
    if not all(p.exists() for p in paths):
        return None
    return paths


def _load_s2_stack(paths: list[Path], target_size: int = 120) -> np.ndarray:
    """Load 12 S2 bands and resize to a common spatial size.
    BigEarthNet S2 bands have different resolutions:
      10m (B02,B03,B04,B08): 120×120
      20m (B05,B06,B07,B8A,B11,B12): 60×60
      60m (B01,B09): 20×20
    All are bilinearly interpolated to target_size×target_size.
    """
    from scipy.ndimage import zoom

    bands = []
    for p in paths:
        band = load_geotiff(p)[0]  # [H, W]
        if band.shape[0] != target_size or band.shape[1] != target_size:
            scale = target_size / band.shape[0]
            band = zoom(band, scale, order=1).astype(band.dtype)
        bands.append(band)
    return np.stack(bands, axis=0)  # [12, H, W]


def _s1_band_paths(s1_dir: Path, s1_name: str) -> Optional[tuple[Path, Path]]:
    folder = s1_dir / s1_name
    vv, vh = folder / f"{s1_name}_VV.tif", folder / f"{s1_name}_VH.tif"
    if not (vv.exists() and vh.exists()):
        return None
    return vv, vh


def _load_s1_stack(vv_path: Path, vh_path: Path) -> np.ndarray:
    vv = load_geotiff(vv_path)[0]
    vh = load_geotiff(vh_path)[0]
    return np.stack([vv, vh], axis=0)  # [2, H, W]


class BigEarthNetTxtDataset(Dataset):
    """
    hf_dataset: a `datasets.Dataset` already loaded from
        BIFOLD-BigEarthNetv2-0/BigEarthNet.txt (see
        scripts/build_local_index.py for how to filter it down to rows whose
        patch is present on disk BEFORE constructing this class — filtering
        9.6M rows with a per-item os.path.exists() call in __getitem__ would
        be extremely slow; do it once up front instead).
    """

    def __init__(
        self,
        hf_dataset,
        s1_dir: str | Path,
        s2_dir: str | Path,
        norm_stats_path: str | Path,
        sar_already_db: bool = False,
        prompt_template: str = "USER: <image>\n{question} ASSISTANT: {answer}",
        diverse_questions: bool = False,
    ):
        self.ds = hf_dataset
        self.s1_dir = Path(s1_dir)
        self.s2_dir = Path(s2_dir)
        self.norm_stats_path = norm_stats_path
        self.sar_already_db = sar_already_db
        self.prompt_template = prompt_template
        self.diverse_questions = diverse_questions

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict:
        row = self.ds[idx]
        patch_id = row["patch_id"]
        s1_name = row["s1_name"]

        s2_paths = _s2_band_paths(self.s2_dir, patch_id)
        s1_paths = _s1_band_paths(self.s1_dir, s1_name)
        if s2_paths is None or s1_paths is None:
            raise FileNotFoundError(
                f"idx={idx} patch_id={patch_id} s1_name={s1_name}: local files "
                f"missing. This row should have been filtered out by "
                f"scripts/build_local_index.py — re-run it, or check "
                f"s1_dir/s2_dir paths."
            )

        s2_raw = _load_s2_stack(s2_paths)          # [12, H, W]
        s1_raw = _load_s1_stack(*s1_paths)          # [2, H, W]
        optical = preprocess_optical(s2_raw)        # [13, H, W] tensor in [0,1]
        sar = preprocess_sar(s1_raw, self.norm_stats_path, already_db=self.sar_already_db)

        # During training, randomly pick a diverse question template to
        # prevent the model from overfitting to a single phrasing.
        question = row["input"]
        if self.diverse_questions:
            question = random.choice(DIVERSE_QUESTIONS)

        text = self.prompt_template.format(question=question, answer=row["output"])

        return {
            "optical": optical,
            "sar": sar,
            "text": text,
            "question": question,
            "answer": row["output"],
            "patch_id": patch_id,
            "type": row.get("type"),
            "category": row.get("category"),
        }


def collate_fn(batch: list[dict]) -> dict:
    return {
        "optical": torch.stack([b["optical"] for b in batch]),
        "sar": torch.stack([b["sar"] for b in batch]),
        "text": [b["text"] for b in batch],
        "question": [b["question"] for b in batch],
        "answer": [b["answer"] for b in batch],
        "patch_id": [b["patch_id"] for b in batch],
    }
