"""
Computes VV/VH dB mean/std over a sample of your downloaded BigEarthNet-MM
S1 patches and writes configs/norm_stats.yaml, which data/preprocessing.py
requires before it will standardize SAR inputs.

Usage:
    python scripts/compute_norm_stats.py --s1_dir /path/to/BigEarthNet-S1 \
        --sample_size 5000 --out configs/norm_stats.yaml

Run this ONCE against your actual data before training or inference. Do not
skip this and substitute guessed constants — VV/VH statistics depend on the
specific product/processing level of your download, and using the wrong
scale silently degrades everything downstream.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.preprocessing import load_geotiff, _to_db, VV_CLIP, VH_CLIP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1_dir", required=True, help="Directory containing S1 GeoTIFF/TIFF patches (recursively)")
    ap.add_argument("--sample_size", type=int, default=5000)
    ap.add_argument("--already_db", action="store_true", help="Set if your S1 files are already in dB, not linear power")
    ap.add_argument("--out", default="configs/norm_stats.yaml")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    s1_dir = Path(args.s1_dir)
    all_files = list(s1_dir.rglob("*.tif")) + list(s1_dir.rglob("*.tiff"))
    if not all_files:
        raise FileNotFoundError(f"No .tif/.tiff files found under {s1_dir}")

    random.seed(args.seed)
    sample = random.sample(all_files, min(args.sample_size, len(all_files)))
    print(f"Computing SAR norm stats from {len(sample)} / {len(all_files)} patches under {s1_dir}")

    vv_vals, vh_vals = [], []
    for fp in tqdm(sample):
        try:
            arr = load_geotiff(fp)  # [2, H, W] expected: VV, VH
        except Exception as e:
            print(f"  skip {fp}: {e}")
            continue
        if arr.shape[0] != 2:
            print(f"  skip {fp}: expected 2 bands (VV, VH), got {arr.shape[0]} — "
                  f"check scripts/verify_band_order.py before trusting this dataset's layout")
            continue
        vv, vh = arr[0], arr[1]
        vv_db = vv if args.already_db else _to_db(vv)
        vh_db = vh if args.already_db else _to_db(vh)
        vv_db = np.clip(vv_db, *VV_CLIP)
        vh_db = np.clip(vh_db, *VH_CLIP)
        vv_vals.append(vv_db.ravel())
        vh_vals.append(vh_db.ravel())

    if not vv_vals:
        raise RuntimeError("No valid patches processed — nothing to compute stats from.")

    vv_all = np.concatenate(vv_vals)
    vh_all = np.concatenate(vh_vals)
    stats = {
        "vv_mean": float(vv_all.mean()),
        "vv_std": float(vv_all.std() + 1e-6),
        "vh_mean": float(vh_all.mean()),
        "vh_std": float(vh_all.std() + 1e-6),
        "n_patches": len(vv_vals),
        "already_db_input": bool(args.already_db),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        yaml.safe_dump(stats, f)
    print(f"Wrote {out_path}: {stats}")


if __name__ == "__main__":
    main()
