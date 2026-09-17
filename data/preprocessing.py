"""
Optical (S2) and SAR (S1) preprocessing matched to what the SSL4EO-S12/DeCUR
checkpoint expects.

Optical: SSL4EO-S12's official README documents S2 preprocessing as
"clipped to [0,1] by dividing 10000" (raw L1C reflectance / 10000, clipped).
We additionally zero-pad the B10 (cirrus) band, since BigEarthNet's S2
patches ship only 12 bands (B10 excluded) but the pretrained conv1 expects
13 — this mirrors DeCUR's own BigEarthNet transfer script exactly (first 10
bands, one zero band, final 2 bands), so we stay consistent with how the
checkpoint's own published benchmarks were run.

SAR: converted to dB, clipped (VV: [-25, 0], VH: [-30, -5] per the original
spec), then standardized with dataset-computed mean/std — NOT hardcoded
literature constants, since those vary by product/processing level and we'd
rather be correct for *your* actual downloaded patches than plausible-looking
but unverified. Run `scripts/compute_norm_stats.py` once against a sample of
your training data to populate configs/norm_stats.yaml before training; this
module raises loudly if that file is missing rather than silently using a
guessed default.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
import torch
import yaml

# BigEarthNet S2 band order (12 bands, B10 excluded): B02,B03,B04,B08,B05,B06,B07,B8A,B11,B12,B01,B09
# NOTE: BigEarthNet-v2.0 patch band order can differ across mirrors/tools.
# ALWAYS verify against the actual file/metadata you download — see
# scripts/verify_band_order.py — rather than trusting this comment blindly.
# The order assumed here is the "standard L1C 13-band order minus B10":
#   [B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12]  (12 bands)
# which zero-pads to 13 as:
#   [B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, <zero:B10>, B11, B12]
S2_BIGEARTHNET_12BAND_TO_L1C13_INSERT_INDEX = 10  # zero band goes at this index

SAR_DB_EPS = 1e-6
VV_CLIP = (-25.0, 0.0)
VH_CLIP = (-30.0, -5.0)


def load_geotiff(path: str | Path) -> np.ndarray:
    """Returns array of shape [bands, H, W], float32."""
    with rasterio.open(str(path)) as src:
        arr = src.read().astype(np.float32)
    return arr


def s2_bands_12_to_13_with_b10_zero(bands_12: np.ndarray) -> np.ndarray:
    """[12, H, W] (B10 excluded) -> [13, H, W] with a zero B10 band inserted."""
    if bands_12.shape[0] != 12:
        raise ValueError(f"expected 12 S2 bands, got {bands_12.shape[0]}")
    c, h, w = bands_12.shape
    idx = S2_BIGEARTHNET_12BAND_TO_L1C13_INSERT_INDEX
    zero_band = np.zeros((1, h, w), dtype=bands_12.dtype)
    return np.concatenate([bands_12[:idx], zero_band, bands_12[idx:]], axis=0)


def preprocess_optical(bands_12_or_13: np.ndarray) -> torch.Tensor:
    """Raw S2 reflectance (12-band BigEarthNet or already-13-band L1C) -> [13,H,W] tensor in [0,1]."""
    if bands_12_or_13.shape[0] == 12:
        bands13 = s2_bands_12_to_13_with_b10_zero(bands_12_or_13)
    elif bands_12_or_13.shape[0] == 13:
        bands13 = bands_12_or_13
    else:
        raise ValueError(f"expected 12 or 13 S2 bands, got {bands_12_or_13.shape[0]}")
    x = np.clip(bands13 / 10000.0, 0.0, 1.0)
    return torch.from_numpy(x.astype(np.float32))


def _to_db(power_linear: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.clip(power_linear, SAR_DB_EPS, None))


def _load_norm_stats(norm_stats_path: str | Path) -> dict:
    p = Path(norm_stats_path)
    if not p.exists():
        raise FileNotFoundError(
            f"SAR normalization stats not found at {p}. Run "
            f"`python scripts/compute_norm_stats.py` against your downloaded "
            f"BigEarthNet-MM S1 sample first — see data/preprocessing.py "
            f"module docstring for why this isn't hardcoded."
        )
    with open(p) as f:
        stats = yaml.safe_load(f)
    for k in ("vv_mean", "vv_std", "vh_mean", "vh_std"):
        if k not in stats:
            raise KeyError(f"{p} is missing required key '{k}'")
    return stats


def preprocess_sar(
    vv_vh_linear: np.ndarray,
    norm_stats_path: str | Path,
    already_db: bool = False,
) -> torch.Tensor:
    """
    vv_vh_linear: [2, H, W] with channel order (VV, VH). Assumed to be linear
    backscatter power unless `already_db=True` (some BigEarthNet S1 mirrors
    ship pre-converted dB values — check your actual files, see
    scripts/verify_band_order.py).
    Returns standardized [2, H, W] tensor, channel order (VV, VH).
    """
    if vv_vh_linear.shape[0] != 2:
        raise ValueError(f"expected 2 SAR channels (VV, VH), got {vv_vh_linear.shape[0]}")
    vv, vh = vv_vh_linear[0], vv_vh_linear[1]
    vv_db = vv if already_db else _to_db(vv)
    vh_db = vh if already_db else _to_db(vh)
    vv_db = np.clip(vv_db, *VV_CLIP)
    vh_db = np.clip(vh_db, *VH_CLIP)

    stats = _load_norm_stats(norm_stats_path)
    vv_norm = (vv_db - stats["vv_mean"]) / stats["vv_std"]
    vh_norm = (vh_db - stats["vh_mean"]) / stats["vh_std"]
    out = np.stack([vv_norm, vh_norm], axis=0).astype(np.float32)
    return torch.from_numpy(out)


def load_and_preprocess_pair(
    optical_path: str | Path,
    sar_path: str | Path,
    norm_stats_path: str | Path,
    sar_already_db: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convenience entry point used by the tool wrapper. Returns (optical[13,H,W], sar[2,H,W])."""
    optical_raw = load_geotiff(optical_path)
    sar_raw = load_geotiff(sar_path)
    optical = preprocess_optical(optical_raw)
    sar = preprocess_sar(sar_raw, norm_stats_path, already_db=sar_already_db)
    return optical, sar
