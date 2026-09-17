"""
Downloads ~10K paired S1+S2 BigEarthNet patches from HuggingFace streaming.

Strategy:
  1. Stream S1 patches, save the first 10K
  2. Look up S2 pairs from metadata
  3. Stream only S2 tar files, selectively download matched patches
  4. Build train/val index with correct pairing
  5. Recompute SAR normalization stats

Usage:
    python scripts/download_10k_patches.py [--n_patches 10000]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(line_buffering=True)

S2_BAND_ORDER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]


def save_band_tif(path: Path, data: np.ndarray):
    import rasterio
    from rasterio.transform import from_bounds
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = data.shape
    transform = from_bounds(0, 0, w, h, w, h)
    with rasterio.open(
        str(path), "w", driver="GTiff",
        height=h, width=w, count=1, dtype=data.dtype, transform=transform,
    ) as dst:
        dst.write(data[np.newaxis])


def download_s1(out_dir: Path, n_patches: int):
    """Download S1 patches via HF streaming.

    Streams the full dataset (no data_files filter for S1 — the .tar.gz
    extension isn't in HF datasets' supported list) and filters by key
    prefix, matching what download_real_patches.py does.
    """
    from datasets import load_dataset

    s1_dir = out_dir / "BigEarthNet-S1"
    s1_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in s1_dir.iterdir() if p.is_dir()}
    need = n_patches - len(existing)

    if need <= 0:
        print(f"  Already have {len(existing)} S1 patches (need {n_patches})")
        return

    print(f"\n[1/5] Downloading S1 patches ({len(existing)} exist, need {need} more)...")
    # Stream the full dataset — S1 and S2 are interleaved in the tar stream.
    # We only save S1 patches here and skip everything else.
    ds = load_dataset("torchgeo/bigearthnet", split="train", streaming=True)

    collected = 0
    bands_buf = defaultdict(dict)
    scanned = 0

    for sample in ds:
        key = sample["__key__"]
        scanned += 1

        # Only process S1 entries
        if "BigEarthNet-S1/" not in key:
            if scanned % 100000 == 0:
                print(f"  Scanned {scanned}, S1 collected: {collected + len(existing)}/{n_patches}")
            continue

        parts = key.split("/")
        band_part = parts[-1]
        patch_name = parts[-2]

        if patch_name in existing:
            continue

        img = np.array(sample["tif"])
        band_name = band_part.split("_")[-1]
        if band_name in ("VV", "VH"):
            bands_buf[patch_name][band_name] = img

        if len(bands_buf[patch_name]) == 2:
            p_dir = s1_dir / patch_name
            for bn in ("VV", "VH"):
                save_band_tif(p_dir / f"{patch_name}_{bn}.tif", bands_buf[patch_name][bn])
            collected += 1
            del bands_buf[patch_name]
            if collected % 500 == 0:
                print(f"  S1: {collected + len(existing)}/{n_patches} (scanned {scanned})")

        if collected >= need:
            break

    print(f"  S1 download complete: {collected + len(existing)} total patches")


def download_s2_pairs(out_dir: Path):
    """Download S2 patches paired with existing S1 patches."""
    from huggingface_hub import hf_hub_download
    from datasets import load_dataset

    s1_dir = out_dir / "BigEarthNet-S1"
    s2_dir = out_dir / "BigEarthNet-S2"

    s1_names = {p.name for p in s1_dir.iterdir() if p.is_dir()}
    print(f"\n[2/5] Finding S2 pairs for {len(s1_names)} S1 patches...")

    meta_path = hf_hub_download("torchgeo/bigearthnet", "V2/metadata.parquet", repo_type="dataset")
    meta = pd.read_parquet(meta_path)
    matched = meta[meta["s1_name"].isin(s1_names)].copy()
    s2_targets = set(matched["patch_id"].tolist())
    print(f"  S2 targets: {len(s2_targets)}")

    existing_s2 = {p.name for p in s2_dir.iterdir() if p.is_dir()} if s2_dir.exists() else set()
    remaining = s2_targets - existing_s2
    print(f"  Already have: {len(existing_s2)}  Need: {len(remaining)}")

    if len(remaining) == 0:
        print("  All S2 patches already downloaded!")
        return matched

    print(f"\n[3/5] Streaming S2 patches ({len(remaining)} needed)...")
    ds = load_dataset(
        "torchgeo/bigearthnet", split="train", streaming=True,
        data_files=["V2/BigEarthNet-S2.tar.gzaa", "V2/BigEarthNet-S2.tar.gzab"],
    )

    s2_collected = set()
    s2_bands_buf = defaultdict(dict)
    items_scanned = 0

    for sample in ds:
        key = sample["__key__"]
        items_scanned += 1
        parts = key.split("/")
        band_part = parts[-1]
        patch_name = parts[-2]

        if patch_name not in remaining or patch_name in s2_collected:
            if items_scanned % 100000 == 0:
                print(f"  Scanned {items_scanned} S2 bands, collected {len(s2_collected)}/{len(remaining)}")
            continue

        img = np.array(sample["tif"])
        band_name = band_part.split("_")[-1]
        if band_name in S2_BAND_ORDER:
            s2_bands_buf[patch_name][band_name] = img

        if len(s2_bands_buf[patch_name]) == 12:
            p_dir = s2_dir / patch_name
            for bn in S2_BAND_ORDER:
                save_band_tif(p_dir / f"{patch_name}_{bn}.tif", s2_bands_buf[patch_name][bn])
            s2_collected.add(patch_name)
            del s2_bands_buf[patch_name]
            if len(s2_collected) % 500 == 0:
                print(f"  S2: {len(s2_collected)}/{len(remaining)} (scanned {items_scanned})")

        if len(s2_collected) >= len(remaining):
            break

    print(f"  S2 download complete: {len(s2_collected)} new patches (scanned {items_scanned})")
    return matched


def build_index(matched: pd.DataFrame, out_dir: Path):
    """Build train/val index with correct pairing."""
    from sklearn.model_selection import train_test_split

    s2_dir = out_dir / "BigEarthNet-S2"
    all_s2 = {p.name for p in s2_dir.iterdir() if p.is_dir()}
    paired = matched[matched["patch_id"].isin(all_s2)].copy()
    print(f"\n[4/5] Building index: {len(paired)} complete S1+S2 pairs")

    rows = []
    for _, r in paired.iterrows():
        labels_str = ", ".join(r["labels"])
        rows.append({
            "patch_id": r["patch_id"],
            "s1_name": r["s1_name"],
            "input": "What types of land cover are present in this satellite image?",
            "output": f"The land cover types visible in this image are: {labels_str}.",
            "type": "land_cover",
            "category": r["labels"][0] if len(r["labels"]) > 0 else "Unknown",
        })
    full_df = pd.DataFrame(rows)
    train_df, val_df = train_test_split(full_df, test_size=0.2, random_state=42)

    index_dir = Path("data_index")
    index_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(index_dir / "train_real.parquet", index=False)
    val_df.to_parquet(index_dir / "val_real.parquet", index=False)
    print(f"  Train: {len(train_df)}  Val: {len(val_df)}")
    return train_df


def compute_norm_stats(out_dir: Path, n_sample: int = 1000):
    """Compute SAR normalization stats from downloaded patches."""
    from data.preprocessing import load_geotiff, _to_db, VV_CLIP, VH_CLIP

    s1_dir = out_dir / "BigEarthNet-S1"
    s1_names = [p.name for p in s1_dir.iterdir() if p.is_dir()][:n_sample]

    print(f"\n[5/5] Computing SAR normalization stats from {len(s1_names)} patches...")
    vv_vals, vh_vals = [], []
    for s1_name in s1_names:
        vv_path = s1_dir / s1_name / f"{s1_name}_VV.tif"
        vh_path = s1_dir / s1_name / f"{s1_name}_VH.tif"
        if vv_path.exists() and vh_path.exists():
            vv = load_geotiff(vv_path)[0]
            vh = load_geotiff(vh_path)[0]
            vv_db = np.clip(_to_db(vv), *VV_CLIP)
            vh_db = np.clip(_to_db(vh), *VH_CLIP)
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
        "synthetic": False,
    }
    norm_path = Path("configs/norm_stats_real.yaml")
    with open(norm_path, "w") as f:
        yaml.safe_dump(stats, f)
    print(f"  Stats: vv_mean={stats['vv_mean']:.2f} vv_std={stats['vv_std']:.2f} "
          f"vh_mean={stats['vh_mean']:.2f} vh_std={stats['vh_std']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_patches", type=int, default=10000,
                    help="Number of S1 patches to download (S2 pairs auto-matched)")
    args = ap.parse_args()

    out_dir = Path("real_data")

    print(f"{'='*60}")
    print(f"Downloading {args.n_patches} BigEarthNet S1+S2 paired patches")
    print(f"{'='*60}")

    # Step 1: Download S1
    download_s1(out_dir, args.n_patches)

    # Step 2-3: Find and download S2 pairs
    matched = download_s2_pairs(out_dir)

    # Step 4: Build train/val index
    build_index(matched, out_dir)

    # Step 5: Compute normalization stats
    compute_norm_stats(out_dir)

    s1_dir = out_dir / "BigEarthNet-S1"
    s2_dir = out_dir / "BigEarthNet-S2"
    n_s1 = sum(1 for p in s1_dir.iterdir() if p.is_dir())
    n_s2 = sum(1 for p in s2_dir.iterdir() if p.is_dir())

    print(f"\n{'='*60}")
    print(f"DONE!")
    print(f"  S1 patches: {n_s1}")
    print(f"  S2 patches: {n_s2}")
    print(f"\nTo train with v2 improvements:")
    print(f"  python train_adapter_lora.py --config configs/real_10k_v2.yaml")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
