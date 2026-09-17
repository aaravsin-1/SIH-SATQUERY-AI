"""
SECOND dataset adapter.

Converts the SECOND semantic change detection dataset (Yang et al. 2020)
into the JSON format expected by BiTemporalChangeDataset.

SECOND dataset structure (4662 pairs, 512×512):
    SECOND/
    ├── im1/           # T1 images (pre-change)
    │   ├── 00001.png
    │   ├── 00002.png
    │   └── ...
    ├── im2/           # T2 images (post-change)
    │   ├── 00001.png
    │   ├── 00002.png
    │   └── ...
    ├── label1/        # T1 semantic labels (6 land-cover classes)
    │   ├── 00001.png
    │   └── ...
    └── label2/        # T2 semantic labels
        ├── 00001.png
        └── ...

Semantic classes (SECOND):
    0: unchanged / background
    1: non-vegetated surface
    2: tree
    3: low vegetation
    4: water
    5: building
    6: playground

The adapter auto-detects folder names (im1/im2, A/B, t1/t2, etc.)
and generates binary change masks by comparing label1 != label2.

Usage:
    python -m geochat.change_detection.datasets.second \
        --second_root /path/to/SECOND \
        --output_dir data/second_prepared \
        --val_ratio 0.1
"""

import os
import json
import random
from typing import Optional, Tuple, List, Dict
from pathlib import Path

import numpy as np
from PIL import Image


# SECOND land-cover class names
SECOND_CLASSES = [
    "unchanged",           # 0
    "non-vegetated surface",  # 1
    "tree",                # 2
    "low vegetation",      # 3
    "water",               # 4
    "building",            # 5
    "playground",          # 6
]
NUM_LANDCOVER_CLASSES = 7  # including background


def detect_folder_structure(root: str) -> Tuple[str, str, Optional[str], Optional[str]]:
    """
    Auto-detect SECOND folder naming convention.

    Tries common conventions:
        im1/im2, A/B, t1/t2, image1/image2, pre/post

    Returns:
        (t1_folder, t2_folder, label1_folder, label2_folder)
        label folders may be None if not found.
    """
    root = Path(root)
    candidates_t1_t2 = [
        ("im1", "im2"),
        ("A", "B"),
        ("t1", "t2"),
        ("image1", "image2"),
        ("pre", "post"),
        ("T1", "T2"),
        ("img1", "img2"),
    ]
    candidates_label = [
        ("label1", "label2"),
        ("labels1", "labels2"),
        ("mask1", "mask2"),
        ("label", "label"),  # some variants use a single label folder
        ("gt1", "gt2"),
    ]

    t1_dir = t2_dir = None
    for c1, c2 in candidates_t1_t2:
        if (root / c1).is_dir() and (root / c2).is_dir():
            t1_dir, t2_dir = c1, c2
            break

    if t1_dir is None:
        raise FileNotFoundError(
            f"Could not detect T1/T2 image folders in {root}. "
            f"Expected one of: {[f'{a}/{b}' for a, b in candidates_t1_t2]}"
        )

    label1_dir = label2_dir = None
    for l1, l2 in candidates_label:
        if (root / l1).is_dir() and (root / l2).is_dir():
            label1_dir, label2_dir = l1, l2
            break

    return t1_dir, t2_dir, label1_dir, label2_dir


def compute_binary_change_mask(
    label1_path: str, label2_path: str
) -> np.ndarray:
    """
    Generate binary change mask from semantic label pair.
    Changed pixel = any pixel where label1 != label2.

    Returns:
        Binary mask (H, W) with 1 = changed, 0 = unchanged.
    """
    l1 = np.array(Image.open(label1_path))
    l2 = np.array(Image.open(label2_path))
    if l1.ndim == 3:
        l1 = l1[:, :, 0]
    if l2.ndim == 3:
        l2 = l2[:, :, 0]
    return (l1 != l2).astype(np.uint8) * 255


def prepare_second_dataset(
    second_root: str,
    output_dir: str,
    val_ratio: float = 0.1,
    seed: int = 42,
    save_change_masks: bool = True,
) -> Dict[str, str]:
    """
    Convert SECOND folder structure into the JSON format for BiTemporalChangeDataset.

    Creates:
        output_dir/
        ├── train.json       # training split
        ├── val.json         # validation split
        ├── change_masks/    # generated binary change masks (optional)
        │   ├── 00001.png
        │   └── ...
        └── stats.json       # dataset statistics

    Args:
        second_root: Path to SECOND dataset root
        output_dir: Where to write the JSON + generated masks
        val_ratio: Fraction of pairs for validation
        seed: Random seed for split
        save_change_masks: Whether to compute and save binary change masks

    Returns:
        Dict with paths: {"train": ..., "val": ..., "stats": ...}
    """
    os.makedirs(output_dir, exist_ok=True)
    root = Path(second_root)

    # Detect structure
    t1_dir, t2_dir, label1_dir, label2_dir = detect_folder_structure(second_root)
    print(f"Detected folders: T1={t1_dir}, T2={t2_dir}, "
          f"Label1={label1_dir}, Label2={label2_dir}")

    has_labels = label1_dir is not None and label2_dir is not None

    # Find all image pairs (matching filenames)
    t1_files = set(os.listdir(root / t1_dir))
    t2_files = set(os.listdir(root / t2_dir))
    common = sorted(t1_files & t2_files)
    # Filter to actual image files
    img_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    common = [f for f in common if Path(f).suffix.lower() in img_exts]
    print(f"Found {len(common)} image pairs")

    if len(common) == 0:
        raise ValueError(f"No matching image pairs found in {second_root}")

    # Optionally generate binary change masks
    change_mask_dir = None
    if save_change_masks and has_labels:
        change_mask_dir = os.path.join(output_dir, "change_masks")
        os.makedirs(change_mask_dir, exist_ok=True)
        print("Generating binary change masks from semantic labels...")
        for fname in common:
            l1_path = str(root / label1_dir / fname)
            l2_path = str(root / label2_dir / fname)
            if os.path.exists(l1_path) and os.path.exists(l2_path):
                mask = compute_binary_change_mask(l1_path, l2_path)
                Image.fromarray(mask).save(os.path.join(change_mask_dir, fname))

    # Build dataset records
    records = []
    change_stats = {"total": 0, "with_change": 0, "change_ratios": []}
    for fname in common:
        record = {
            "image_t1": os.path.join(t1_dir, fname),
            "image_t2": os.path.join(t2_dir, fname),
        }

        if has_labels:
            record["semantic_t1"] = os.path.join(label1_dir, fname)
            record["semantic_t2"] = os.path.join(label2_dir, fname)

        if change_mask_dir and os.path.exists(os.path.join(change_mask_dir, fname)):
            # Use relative path from second_root
            record["change_mask"] = os.path.join("change_masks", fname)
            # Compute change ratio for stats
            mask = np.array(Image.open(os.path.join(change_mask_dir, fname)))
            ratio = (mask > 127).sum() / mask.size
            change_stats["change_ratios"].append(float(ratio))
            if ratio > 0.01:
                change_stats["with_change"] += 1

        change_stats["total"] += 1
        records.append(record)

    # Split
    random.seed(seed)
    indices = list(range(len(records)))
    random.shuffle(indices)
    val_count = max(1, int(len(records) * val_ratio))
    val_indices = set(indices[:val_count])
    train_records = [records[i] for i in range(len(records)) if i not in val_indices]
    val_records = [records[i] for i in range(len(records)) if i in val_indices]

    # Save
    train_path = os.path.join(output_dir, "train.json")
    val_path = os.path.join(output_dir, "val.json")
    with open(train_path, "w") as f:
        json.dump(train_records, f, indent=2)
    with open(val_path, "w") as f:
        json.dump(val_records, f, indent=2)

    # Stats
    stats = {
        "total_pairs": len(records),
        "train_pairs": len(train_records),
        "val_pairs": len(val_records),
        "has_semantic_labels": has_labels,
        "has_change_masks": change_mask_dir is not None,
        "t1_folder": t1_dir,
        "t2_folder": t2_dir,
        "label1_folder": label1_dir,
        "label2_folder": label2_dir,
    }
    if change_stats["change_ratios"]:
        ratios = change_stats["change_ratios"]
        stats["change_ratio_mean"] = float(np.mean(ratios))
        stats["change_ratio_median"] = float(np.median(ratios))
        stats["pairs_with_change"] = change_stats["with_change"]
    stats_path = os.path.join(output_dir, "stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nSaved: {train_path} ({len(train_records)} pairs)")
    print(f"       {val_path} ({len(val_records)} pairs)")
    print(f"       {stats_path}")
    return {"train": train_path, "val": val_path, "stats": stats_path}


class SECONDDataset:
    """
    Lightweight wrapper that loads SECOND dataset metadata.
    Use prepare_second_dataset() first to generate the JSON files,
    then pass them to BiTemporalChangeDataset for actual training.
    """

    CLASSES = SECOND_CLASSES
    NUM_CLASSES = NUM_LANDCOVER_CLASSES

    def __init__(self, second_root: str):
        self.root = Path(second_root)
        self.t1_dir, self.t2_dir, self.label1_dir, self.label2_dir = \
            detect_folder_structure(second_root)

        t1_files = set(os.listdir(self.root / self.t1_dir))
        t2_files = set(os.listdir(self.root / self.t2_dir))
        img_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        self.filenames = sorted(
            f for f in (t1_files & t2_files)
            if Path(f).suffix.lower() in img_exts
        )
        self.has_labels = self.label1_dir is not None

    def __len__(self):
        return len(self.filenames)

    def get_paths(self, idx: int) -> Dict[str, str]:
        fname = self.filenames[idx]
        paths = {
            "image_t1": str(self.root / self.t1_dir / fname),
            "image_t2": str(self.root / self.t2_dir / fname),
        }
        if self.has_labels:
            paths["label_t1"] = str(self.root / self.label1_dir / fname)
            paths["label_t2"] = str(self.root / self.label2_dir / fname)
        return paths


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare SECOND dataset")
    parser.add_argument("--second_root", type=str, required=True,
                        help="Path to SECOND dataset root folder")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Where to write JSON + change masks")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_change_masks", action="store_true",
                        help="Skip binary change mask generation")
    args = parser.parse_args()

    prepare_second_dataset(
        second_root=args.second_root,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        save_change_masks=not args.no_change_masks,
    )
