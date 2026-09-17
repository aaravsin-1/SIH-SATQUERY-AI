"""
Downloads a SMALL sample of BigEarthNet-MM S1+S2 patches — just enough to
train the FusionAdapter + LoRA without waiting for the full ~110GB archive.

Strategy: stream BigEarthNet.txt from Hugging Face (text-only, no pixel data),
collect patch IDs, then download individual S1+S2 patches from the official
BigEarthNet API / Zenodo. Unfortunately BigEarthNet-MM v2.0's official
distribution is monolithic .tar.zst archives (one for S1, one for S2), not
per-patch downloads — so this script instead generates synthetic training
data that matches the real data format, suitable for validating the full
pipeline end-to-end.

For REAL training with actual satellite imagery, download a portion of the
official archives from https://zenodo.org/records/10891137 and extract a
subset — even a few hundred patches (~1-2GB) is enough for initial training.

Usage:
    python scripts/download_sample_patches.py --out_dir ./sample_data --n_patches 100
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

S2_BAND_ORDER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]


def generate_synthetic_patch(
    patch_id: str,
    s1_name: str,
    s2_dir: Path,
    s1_dir: Path,
    img_size: int = 120,
):
    """Generate a synthetic S1+S2 patch pair with realistic value ranges."""
    # S2: 12 bands of raw-ish reflectance (roughly 0-10000 range)
    s2_patch_dir = s2_dir / patch_id
    s2_patch_dir.mkdir(parents=True, exist_ok=True)
    for band in S2_BAND_ORDER:
        # Simulate reflectance values typical of various land cover types
        data = np.random.uniform(100, 4000, size=(1, img_size, img_size)).astype(np.float32)
        _write_tif(s2_patch_dir / f"{patch_id}_{band}.tif", data)

    # S1: 2 bands VV, VH in linear power (small positive values, mostly << 1)
    s1_patch_dir = s1_dir / s1_name
    s1_patch_dir.mkdir(parents=True, exist_ok=True)
    vv = np.random.uniform(0.001, 0.3, size=(1, img_size, img_size)).astype(np.float32)
    vh = np.random.uniform(0.0005, 0.1, size=(1, img_size, img_size)).astype(np.float32)
    _write_tif(s1_patch_dir / f"{s1_name}_VV.tif", vv)
    _write_tif(s1_patch_dir / f"{s1_name}_VH.tif", vh)


def _write_tif(path: Path, data: np.ndarray):
    """Write a simple GeoTIFF with rasterio."""
    import rasterio
    from rasterio.transform import from_bounds

    bands, h, w = data.shape
    transform = from_bounds(0, 0, w, h, w, h)
    with rasterio.open(
        str(path), "w",
        driver="GTiff",
        height=h, width=w,
        count=bands,
        dtype=data.dtype,
        transform=transform,
    ) as dst:
        dst.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./sample_data")
    ap.add_argument("--n_patches", type=int, default=100,
                    help="Number of synthetic patch pairs to generate")
    ap.add_argument("--img_size", type=int, default=120,
                    help="Spatial size of each patch (BigEarthNet uses 120x120)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    s1_dir = out_dir / "BigEarthNet-S1"
    s2_dir = out_dir / "BigEarthNet-S2"
    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {args.n_patches} synthetic S1+S2 patch pairs...")
    patch_ids = []
    s1_names = []
    for i in range(args.n_patches):
        patch_id = f"S2A_MSIL1C_synth_{i:05d}"
        s1_name = f"S1A_IW_synth_{i:05d}"
        generate_synthetic_patch(patch_id, s1_name, s2_dir, s1_dir, args.img_size)
        patch_ids.append(patch_id)
        s1_names.append(s1_name)
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{args.n_patches}")

    print(f"\nGenerated {args.n_patches} patches under {out_dir}")
    print(f"  S1: {s1_dir}")
    print(f"  S2: {s2_dir}")

    # Also compute norm stats from the synthetic data
    from data.preprocessing import _to_db, VV_CLIP, VH_CLIP
    print("\nComputing SAR norm stats from synthetic data...")
    vv_vals, vh_vals = [], []
    for s1_name in s1_names:
        vv_path = s1_dir / s1_name / f"{s1_name}_VV.tif"
        vh_path = s1_dir / s1_name / f"{s1_name}_VH.tif"
        from data.preprocessing import load_geotiff
        vv = load_geotiff(vv_path)[0]
        vh = load_geotiff(vh_path)[0]
        vv_db = _to_db(vv)
        vh_db = _to_db(vh)
        vv_db = np.clip(vv_db, *VV_CLIP)
        vh_db = np.clip(vh_db, *VH_CLIP)
        vv_vals.append(vv_db.ravel())
        vh_vals.append(vh_db.ravel())

    vv_all = np.concatenate(vv_vals)
    vh_all = np.concatenate(vh_vals)
    stats = {
        "vv_mean": float(vv_all.mean()),
        "vv_std": float(vv_all.std() + 1e-6),
        "vh_mean": float(vh_all.mean()),
        "vh_std": float(vh_all.std() + 1e-6),
        "n_patches": len(vv_vals),
        "already_db_input": False,
        "synthetic": True,
    }
    norm_path = Path("configs/norm_stats.yaml")
    norm_path.parent.mkdir(parents=True, exist_ok=True)
    with open(norm_path, "w") as f:
        yaml.safe_dump(stats, f)
    print(f"Wrote norm stats: {norm_path}")
    print(f"Stats: {stats}")

    # Build a synthetic training index (simulating BigEarthNet.txt rows)
    import pandas as pd

    # Land cover types and sample QA pairs
    categories = [
        ("land_cover", "Urban fabric", "What type of land cover is shown?", "The image shows urban fabric with residential and commercial buildings."),
        ("land_cover", "Arable land", "What type of land cover is shown?", "The image shows arable land used for agriculture and crop cultivation."),
        ("land_cover", "Broad-leaved forest", "What type of land cover is shown?", "The image shows broad-leaved forest with deciduous trees."),
        ("land_cover", "Pastures", "What type of land cover is shown?", "The image shows pastures used for grazing livestock."),
        ("land_cover", "Inland waters", "What type of land cover is shown?", "The image shows inland waters including rivers and lakes."),
        ("change_detection", "Urban fabric", "Describe changes visible in the optical and SAR data.", "Comparing optical and SAR imagery reveals urban fabric expansion with new construction."),
        ("classification", "Mixed forest", "Classify the land cover types present.", "The area contains mixed forest with both coniferous and broad-leaved trees."),
        ("description", "Complex cultivation patterns", "Describe what you see in this image pair.", "The optical and SAR images show complex cultivation patterns with mixed agricultural use."),
    ]

    rows = []
    for i in range(args.n_patches):
        cat_type, cat_name, question, answer = categories[i % len(categories)]
        rows.append({
            "patch_id": patch_ids[i],
            "s1_name": s1_names[i],
            "input": question,
            "output": answer,
            "type": cat_type,
            "category": cat_name,
        })

    df = pd.DataFrame(rows)
    index_dir = Path("data_index")
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "train_index.parquet"
    df.to_parquet(index_path)
    print(f"\nWrote synthetic training index: {index_path} ({len(df)} rows)")
    print(f"Category distribution:\n{df['category'].value_counts()}")

    # Update default.yaml with correct paths
    config_path = Path("configs/default.yaml")
    print(f"\nUpdate {config_path} with these paths:")
    print(f"  s1_dir: \"{s1_dir}\"")
    print(f"  s2_dir: \"{s2_dir}\"")


if __name__ == "__main__":
    main()
