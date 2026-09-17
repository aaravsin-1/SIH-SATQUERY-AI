"""
Build a class-balanced subset of the BigEarthNet training index.

BigEarthNet is multi-label (each patch has 1-5 classes). To balance:
  1. Assign each patch a "primary class" = its rarest label (least frequent
     in the full dataset), breaking ties randomly.
  2. Sample equally from each primary class to fill the target size.

This ensures every class is well-represented — rare classes like
"Coastal wetlands" or "Agro-forestry areas" get fair share.

Usage:
    python scripts/build_balanced_subset.py \
        --input data_index/train_real.parquet \
        --output data_index/train_10k_balanced.parquet \
        --size 10000
"""
from __future__ import annotations

import argparse
import logging
import random
from collections import Counter, defaultdict

import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BIGEARTHNET_19_CLASSES = [
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
]


def extract_labels(answer: str) -> list[str]:
    """Extract BigEarthNet class names from answer text."""
    lower = answer.lower()
    return [c for c in BIGEARTHNET_19_CLASSES if c.lower() in lower]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Full train parquet")
    ap.add_argument("--output", required=True, help="Output balanced parquet")
    ap.add_argument("--size", type=int, default=10000, help="Target subset size")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    df = pd.read_parquet(args.input)
    logger.info("Loaded %d samples from %s", len(df), args.input)

    # Extract labels for each sample
    labels_per_sample = []
    for _, row in df.iterrows():
        labels = extract_labels(row["answer"])
        labels_per_sample.append(labels)

    # Count global class frequencies
    global_counts = Counter()
    for labels in labels_per_sample:
        global_counts.update(labels)

    logger.info("Class distribution in full dataset:")
    for cls in sorted(global_counts, key=global_counts.get, reverse=True):
        logger.info("  %s: %d", cls, global_counts[cls])

    # Assign primary class = rarest label for each sample
    # Group samples by primary class
    class_to_indices = defaultdict(list)
    no_label_count = 0
    for i, labels in enumerate(labels_per_sample):
        if not labels:
            no_label_count += 1
            continue
        # Pick the rarest class as primary
        primary = min(labels, key=lambda c: global_counts[c])
        class_to_indices[primary].append(i)

    if no_label_count > 0:
        logger.warning("%d samples had no recognized labels, skipped", no_label_count)

    n_classes = len(class_to_indices)
    per_class = args.size // n_classes
    remainder = args.size - per_class * n_classes

    logger.info("\nBalancing: %d classes, %d per class (+%d remainder)",
                n_classes, per_class, remainder)

    selected_indices = []
    class_stats = {}

    for cls in BIGEARTHNET_19_CLASSES:
        pool = class_to_indices.get(cls, [])
        target = per_class + (1 if remainder > 0 else 0)
        if remainder > 0:
            remainder -= 1

        if len(pool) >= target:
            chosen = random.sample(pool, target)
        else:
            # Oversample if class has fewer samples than needed
            chosen = pool * (target // max(len(pool), 1) + 1)
            chosen = chosen[:target]
            logger.warning("  %s: only %d unique samples, oversampled to %d",
                           cls, len(pool), target)

        selected_indices.extend(chosen)
        class_stats[cls] = {"pool": len(pool), "selected": len(chosen)}

    # Shuffle and save
    random.shuffle(selected_indices)
    balanced_df = df.iloc[selected_indices].copy().reset_index(drop=True)

    # Add primary_class column for weighted sampling in training
    primary_classes = []
    for _, row in balanced_df.iterrows():
        labels = extract_labels(row["answer"])
        primary = min(labels, key=lambda c: global_counts[c]) if labels else "Unknown"
        primary_classes.append(primary)
    balanced_df["category"] = primary_classes

    balanced_df.to_parquet(args.output, index=False)

    logger.info("\nFinal subset: %d samples saved to %s", len(balanced_df), args.output)
    logger.info("\nPer-class breakdown:")
    logger.info("  %-70s %6s %6s", "Class", "Pool", "Used")
    logger.info("  " + "-" * 84)
    for cls in BIGEARTHNET_19_CLASSES:
        s = class_stats.get(cls, {"pool": 0, "selected": 0})
        logger.info("  %-70s %6d %6d", cls, s["pool"], s["selected"])


if __name__ == "__main__":
    main()
