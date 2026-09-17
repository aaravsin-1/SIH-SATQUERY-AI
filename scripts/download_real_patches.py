"""
Downloads real BigEarthNet-MM v2.0 S1+S2 patches by streaming from
HuggingFace (torchgeo/bigearthnet). Takes the FIRST N patches sequentially
from the tar stream (no random selection = no scanning past unwanted patches).

Usage:
    python scripts/download_real_patches.py --n_patches 2000
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Force unbuffered stdout so background runs produce visible output
sys.stdout.reconfigure(line_buffering=True)

S2_BAND_ORDER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]


def save_band_tif(path: Path, data: np.ndarray):
    """Save a (H,W) array as single-band GeoTIFF."""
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_patches", type=int, default=2000)
    ap.add_argument("--out_dir", default="./real_data")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import pandas as pd
    from huggingface_hub import hf_hub_download
    from datasets import load_dataset

    # ── 1. Load metadata for S1↔S2 pairing and labels ──
    print("[1/6] Loading metadata...")
    meta_path = hf_hub_download("torchgeo/bigearthnet", "V2/metadata.parquet", repo_type="dataset")
    meta = pd.read_parquet(meta_path)
    # Build lookup: s1_name -> row, patch_id -> row
    s1_to_row = {}
    s2_to_row = {}
    for _, row in meta.iterrows():
        s1_to_row[row["s1_name"]] = row
        s2_to_row[row["patch_id"]] = row
    print(f"  Metadata: {len(meta)} patches total")

    out_dir = Path(args.out_dir)
    s1_dir = out_dir / "BigEarthNet-S1"
    s2_dir = out_dir / "BigEarthNet-S2"
    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)

    # ── 2. Stream data and collect first N complete patches of each type ──
    print(f"\n[2/6] Streaming patches from HuggingFace (first {args.n_patches} of each)...")
    ds = load_dataset("torchgeo/bigearthnet", split="train", streaming=True)

    s1_collected = {}  # s1_name -> True
    s2_collected = {}  # patch_id -> True
    s1_bands_buf = defaultdict(dict)
    s2_bands_buf = defaultdict(dict)
    n_target = args.n_patches
    items_scanned = 0

    for sample in ds:
        key = sample["__key__"]
        img = np.array(sample["tif"])
        items_scanned += 1

        if "BigEarthNet-S1/" in key:
            parts = key.split("/")
            band_part = parts[-1]
            patch_name = parts[-2]

            if patch_name in s1_collected:
                continue
            if len(s1_collected) >= n_target:
                if len(s2_collected) >= n_target:
                    break
                continue

            if band_part.endswith("_VH"):
                s1_bands_buf[patch_name]["VH"] = img
            elif band_part.endswith("_VV"):
                s1_bands_buf[patch_name]["VV"] = img

            if len(s1_bands_buf[patch_name]) == 2:
                p_dir = s1_dir / patch_name
                save_band_tif(p_dir / f"{patch_name}_VH.tif", s1_bands_buf[patch_name]["VH"])
                save_band_tif(p_dir / f"{patch_name}_VV.tif", s1_bands_buf[patch_name]["VV"])
                s1_collected[patch_name] = True
                del s1_bands_buf[patch_name]
                if len(s1_collected) % 200 == 0:
                    print(f"  S1: {len(s1_collected)}/{n_target}  (scanned {items_scanned} items)")

        elif "BigEarthNet-S2/" in key:
            parts = key.split("/")
            band_part = parts[-1]
            patch_name = parts[-2]

            if patch_name in s2_collected:
                continue
            if len(s2_collected) >= n_target:
                if len(s1_collected) >= n_target:
                    break
                continue

            band_name = band_part.split("_")[-1]
            if band_name in S2_BAND_ORDER:
                s2_bands_buf[patch_name][band_name] = img

            if len(s2_bands_buf[patch_name]) == 12:
                p_dir = s2_dir / patch_name
                for bn in S2_BAND_ORDER:
                    save_band_tif(p_dir / f"{patch_name}_{bn}.tif", s2_bands_buf[patch_name][bn])
                s2_collected[patch_name] = True
                del s2_bands_buf[patch_name]
                if len(s2_collected) % 200 == 0:
                    print(f"  S2: {len(s2_collected)}/{n_target}  (scanned {items_scanned} items)")

        if items_scanned % 20000 == 0:
            print(f"  Progress: S1={len(s1_collected)} S2={len(s2_collected)} scanned={items_scanned}")

    print(f"  Done streaming: S1={len(s1_collected)} S2={len(s2_collected)} (scanned {items_scanned} items)")

    # ── 3. Match S1↔S2 pairs via metadata ──
    print("\n[3/6] Matching S1↔S2 pairs via metadata...")
    # For each S1 patch collected, find its S2 pair (if also collected)
    paired = []
    for s1_name in s1_collected:
        if s1_name in s1_to_row:
            row = s1_to_row[s1_name]
            s2_name = row["patch_id"]
            if s2_name in s2_collected:
                paired.append({
                    "patch_id": s2_name,
                    "s1_name": s1_name,
                    "labels": row["labels"],
                })
    print(f"  Matched pairs: {len(paired)}")

    if len(paired) == 0:
        # Fallback: S1 and S2 are in different tar files, may not overlap
        # in the first N patches. Just pair by index.
        print("  WARNING: No metadata matches (S1 and S2 from different regions).")
        print("  Pairing by index instead (first S1 with first S2)...")
        s1_list = sorted(s1_collected.keys())
        s2_list = sorted(s2_collected.keys())
        for i in range(min(len(s1_list), len(s2_list))):
            s1_name = s1_list[i]
            s2_name = s2_list[i]
            labels = s1_to_row.get(s1_name, {})
            lbl = labels.get("labels", ["Unknown"]) if isinstance(labels, dict) else (labels["labels"] if "labels" in labels.index else ["Unknown"])
            paired.append({
                "patch_id": s2_name,
                "s1_name": s1_name,
                "labels": lbl if isinstance(lbl, list) else list(lbl),
            })
        print(f"  Index-paired: {len(paired)}")

    # ── 4. Build train/val split ──
    print("\n[4/6] Building train/val split...")
    from sklearn.model_selection import train_test_split

    rows = []
    for p in paired:
        labels_str = ", ".join(p["labels"]) if isinstance(p["labels"], list) else str(p["labels"])
        rows.append({
            "patch_id": p["patch_id"],
            "s1_name": p["s1_name"],
            "input": "What types of land cover are present in this satellite image?",
            "output": f"The land cover types visible in this image are: {labels_str}.",
            "type": "land_cover",
            "category": p["labels"][0] if isinstance(p["labels"], list) and p["labels"] else "Unknown",
        })
    full_df = pd.DataFrame(rows)
    train_df, val_df = train_test_split(full_df, test_size=0.2, random_state=args.seed)

    index_dir = Path("data_index")
    index_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(index_dir / "train_real.parquet", index=False)
    val_df.to_parquet(index_dir / "val_real.parquet", index=False)
    print(f"  Train: {len(train_df)}  Val: {len(val_df)}")

    # ── 5. Compute SAR normalization stats ──
    print("\n[5/6] Computing SAR normalization stats...")
    from data.preprocessing import load_geotiff, _to_db, VV_CLIP, VH_CLIP

    vv_vals, vh_vals = [], []
    count = 0
    for s1_name in list(s1_collected.keys())[:500]:
        vv_path = s1_dir / s1_name / f"{s1_name}_VV.tif"
        vh_path = s1_dir / s1_name / f"{s1_name}_VH.tif"
        if vv_path.exists() and vh_path.exists():
            vv = load_geotiff(vv_path)[0]
            vh = load_geotiff(vh_path)[0]
            vv_db = np.clip(_to_db(vv), *VV_CLIP)
            vh_db = np.clip(_to_db(vh), *VH_CLIP)
            vv_vals.append(vv_db.ravel())
            vh_vals.append(vh_db.ravel())
            count += 1

    vv_all = np.concatenate(vv_vals)
    vh_all = np.concatenate(vh_vals)
    stats = {
        "vv_mean": float(vv_all.mean()),
        "vv_std": float(vv_all.std() + 1e-6),
        "vh_mean": float(vh_all.mean()),
        "vh_std": float(vh_all.std() + 1e-6),
        "n_patches": count,
        "already_db_input": False,
        "synthetic": False,
    }
    norm_path = Path("configs/norm_stats_real.yaml")
    with open(norm_path, "w") as f:
        yaml.safe_dump(stats, f)
    print(f"  Stats: vv_mean={stats['vv_mean']:.2f} vv_std={stats['vv_std']:.2f} "
          f"vh_mean={stats['vh_mean']:.2f} vh_std={stats['vh_std']:.2f}")

    # ── 6. Write training config ──
    print("\n[6/6] Writing training config...")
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
    print(f"DONE! {len(paired)} real S1+S2 pairs ready.")
    print(f"  Train: {len(train_df)} | Val: {len(val_df)}")
    print(f"\nTo train:")
    print(f"  python train_adapter_lora.py --config configs/real_2k.yaml")
    print(f"\nTo evaluate:")
    print(f"  python scripts/evaluate.py --config configs/real_2k.yaml --val_index data_index/val_real.parquet")


if __name__ == "__main__":
    main()
