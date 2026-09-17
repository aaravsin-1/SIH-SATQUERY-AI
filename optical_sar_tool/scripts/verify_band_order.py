"""
Sanity-check script — run this against ONE real S1 and ONE real S2 patch
from your actual download before trusting anything in data/preprocessing.py.

It does not assert correctness (band order/units vary across BigEarthNet
mirrors and download tools); it prints enough for you to eyeball it:

- band count and per-band value range/mean for the S2 file, to confirm it's
  12 bands of raw-ish reflectance (roughly 0-10000+ range, not already
  scaled to [0,1] or dB)
- band count and per-band value range/mean for the S1 file, to confirm
  whether it looks like linear power (small positive values, often << 1)
  or already-converted dB (roughly -30 to 0 range) — this determines the
  --already_db flag you should pass to compute_norm_stats.py and the
  sar_already_db argument downstream.

Usage:
    python scripts/verify_band_order.py --s2 /path/to/one_s2_patch.tif \
        --s1 /path/to/one_s1_patch.tif
"""
from __future__ import annotations

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.preprocessing import load_geotiff  # noqa: E402


def describe(path: str, label: str):
    arr = load_geotiff(path)
    print(f"\n{label}: {path}")
    print(f"  shape (bands,H,W): {arr.shape}, dtype: {arr.dtype}")
    for i in range(arr.shape[0]):
        b = arr[i]
        print(f"  band[{i}]  min={b.min():.4f}  max={b.max():.4f}  mean={b.mean():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", required=True)
    ap.add_argument("--s1", required=True)
    args = ap.parse_args()

    describe(args.s2, "S2 (optical)")
    print(
        "  -> expect 12 bands, values roughly in the hundreds-to-thousands "
        "range (raw reflectance *10000) if this is standard BigEarthNet S2. "
        "If it's already in [0,1] or a very different range, adjust "
        "preprocess_optical() accordingly before running anything else."
    )

    describe(args.s1, "S1 (SAR)")
    print(
        "  -> expect 2 bands (VV, VH). If values are small positive numbers "
        "(e.g. 0-1 range, mostly << 1) it's linear power -> use default "
        "(already_db=False). If values are already roughly -30..0, it's "
        "pre-converted dB -> pass --already_db / sar_already_db=True "
        "everywhere downstream instead of double-converting."
    )


if __name__ == "__main__":
    main()
