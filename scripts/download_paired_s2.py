"""
Downloads the S2 patches that are paired with already-downloaded S1 patches.
Streams from the HF dataset, selectively saving only target patches.

Usage:
    python scripts/download_paired_s2.py
"""
from __future__ import annotations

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


def main():
    from huggingface_hub import hf_hub_download
    from datasets import load_dataset

    out_dir = Path("real_data")
    s1_dir = out_dir / "BigEarthNet-S1"
    s2_dir = out_dir / "BigEarthNet-S2"

    # 1. Find S2 names paired with our S1 patches
    print("[1/4] Loading metadata and finding S2 pairs...")
    s1_names = {p.name for p in s1_dir.iterdir() if p.is_dir()}
    print(f"  S1 patches on disk: {len(s1_names)}")

    meta_path = hf_hub_download("torchgeo/bigearthnet", "V2/metadata.parquet", repo_type="dataset")
    meta = pd.read_parquet(meta_path)
    matched = meta[meta["s1_name"].isin(s1_names)].copy()
    s2_targets = set(matched["patch_id"].tolist())
    print(f"  S2 targets to download: {len(s2_targets)}")

    # Check what's already downloaded
    existing_s2 = {p.name for p in s2_dir.iterdir() if p.is_dir()} if s2_dir.exists() else set()
    remaining = s2_targets - existing_s2
    print(f"  Already have: {len(existing_s2)}  Need: {len(remaining)}")

    if len(remaining) == 0:
        print("  All S2 patches already downloaded!")
    else:
        # 2. Stream ONLY S2 from HF (skip S1 tar entirely)
        print(f"\n[2/4] Streaming S2 patches (need {len(remaining)} from ~480K)...")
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

            # Only save target patches
            if patch_name not in remaining or patch_name in s2_collected:
                if items_scanned % 50000 == 0:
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
                if len(s2_collected) % 100 == 0:
                    print(f"  S2: {len(s2_collected)}/{len(remaining)}  (scanned {items_scanned} bands)")

            # Done?
            if len(s2_collected) >= len(remaining):
                break

        print(f"  Done: {len(s2_collected)} S2 patches downloaded (scanned {items_scanned} bands)")

    # 3. Build train/val index with CORRECT pairing
    print("\n[3/4] Building paired train/val index...")
    all_s2 = {p.name for p in s2_dir.iterdir() if p.is_dir()}
    paired = matched[matched["patch_id"].isin(all_s2)].copy()
    print(f"  Complete S1+S2 pairs: {len(paired)}")

    from sklearn.model_selection import train_test_split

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

    # 4. Compute SAR normalization stats
    print("\n[4/4] Computing SAR normalization stats...")
    from data.preprocessing import load_geotiff, _to_db, VV_CLIP, VH_CLIP

    vv_vals, vh_vals = [], []
    for s1_name in list(s1_names)[:500]:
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

    # Write training config
    config = {
        "s1_dir": str(s1_dir),
        "s2_dir": str(s2_dir),
        "train_index_parquet": str(index_dir / "train_real.parquet"),
        "norm_stats_path": str(norm_path),
        "decur_checkpoint_path": "./checkpoints/rn50_ssl4eo-s12_joint_decur_ep100.pth",
        "geochat_repo": "MBZUAI/geochat-7B",
        "load_in_4bit": True,
        "sar_already_db": False,
        "batch_size": 1,
        "grad_accum_steps": 8,
        "num_workers": 0,
        "lr": 2e-4,
        "max_steps": 2000,
        "max_seq_len": 512,
        "save_every_steps": 500,
        "log_every_steps": 50,
        "lora_r": 64,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "modality_dropout_p": 0.15,
        "output_dir": "./runs/real_2k",
    }
    config_path = Path("configs/real_2k.yaml")
    with open(config_path, "w") as f:
        yaml.safe_dump(config, f)

    print(f"\n{'='*60}")
    print(f"DONE! {len(paired)} correctly-paired S1+S2 patches.")
    print(f"  Train: {len(train_df)} | Val: {len(val_df)}")
    print(f"\nTo train:")
    print(f"  python train_adapter_lora.py --config configs/real_2k.yaml")


if __name__ == "__main__":
    main()
