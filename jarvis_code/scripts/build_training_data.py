"""
Build clean, balanced classification training data from BigEarthNet.txt.

Uses binary questions to determine which classes each patch has,
then creates classification Q&A pairs in a consistent format:
  Q: "What types of land cover are present in this satellite image?"
  A: "The land cover types visible in this image are: Class1, Class2."

Balances across classes with enough data (min_patches threshold).
Classes with too few unique patches are dropped to avoid memorization.

Usage:
    python scripts/build_training_data.py \
        --input data_index/train_real.parquet \
        --output data_index/train_balanced.parquet \
        --target_per_class 500 \
        --min_patches 50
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

QUESTIONS = [
    "What types of land cover are present in this satellite image?",
    "Identify the land cover classes visible in this scene.",
    "Describe the land use types shown in this satellite observation.",
    "What terrain and vegetation types can you see in this image?",
    "List the exact land cover categories found in this satellite patch.",
    "Analyze this satellite image and report the land cover types present.",
    "What land cover classes does this remote sensing image contain?",
    "Classify the land cover types present in this Earth observation.",
]


def make_answer(classes: set[str]) -> str:
    """Format classes into a consistent answer string."""
    sorted_classes = sorted(classes)
    return "The land cover types visible in this image are: " + ", ".join(sorted_classes) + "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Full parquet (all question types)")
    ap.add_argument("--output", required=True, help="Output balanced parquet")
    ap.add_argument("--target_per_class", type=int, default=500,
                    help="Target samples per primary class")
    ap.add_argument("--min_patches", type=int, default=50,
                    help="Minimum unique patches required to include a class")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    df = pd.read_parquet(args.input)
    logger.info("Loaded %d rows", len(df))

    # ── Step 1: Determine classes per patch ─────────────────────────────────
    patch_classes = defaultdict(set)
    patch_s1 = {}

    has_types = 'type' in df.columns

    if has_types:
        logger.info("Data has 'type' column — extracting from binary questions")
        binary_df = df[df['type'] == 'binary']
        for _, row in binary_df.iterrows():
            if str(row['output']).strip().lower() == 'yes':
                inp = str(row['input']).lower()
                for cls in BIGEARTHNET_19_CLASSES:
                    if cls.lower() in inp:
                        patch_classes[row['patch_id']].add(cls)
                        patch_s1[row['patch_id']] = row['s1_name']

        for type_name in ['captioning', 'land_cover']:
            type_df = df[df['type'] == type_name]
            for _, row in type_df.iterrows():
                out = str(row['output']).lower()
                for cls in BIGEARTHNET_19_CLASSES:
                    if cls.lower() in out:
                        patch_classes[row['patch_id']].add(cls)
                        patch_s1[row['patch_id']] = row['s1_name']
    else:
        logger.info("Data has no 'type' column — extracting from output text")
        for _, row in df.iterrows():
            out = str(row.get('output', row.get('answer', ''))).lower()
            for cls in BIGEARTHNET_19_CLASSES:
                if cls.lower() in out:
                    patch_classes[row['patch_id']].add(cls)
                    patch_s1[row['patch_id']] = row['s1_name']

    logger.info("Found classes for %d patches", len(patch_classes))

    # ── Step 2: Count class frequencies ─────────────────────────────────────
    class_counts = Counter()
    for classes in patch_classes.values():
        class_counts.update(classes)

    logger.info("\nClass distribution across patches:")
    for cls in BIGEARTHNET_19_CLASSES:
        logger.info("  %5d  %s", class_counts.get(cls, 0), cls)

    # ── Step 3: Filter out classes with too few patches ─────────────────────
    # First do a preliminary primary assignment to count unique patches per primary class
    preliminary_primary = defaultdict(list)
    for patch_id, classes in patch_classes.items():
        primary = min(classes, key=lambda c: class_counts.get(c, 0))
        preliminary_primary[primary].append(patch_id)

    included_classes = []
    dropped_classes = []
    for cls in BIGEARTHNET_19_CLASSES:
        n_patches = len(preliminary_primary.get(cls, []))
        if n_patches >= args.min_patches:
            included_classes.append(cls)
        else:
            dropped_classes.append((cls, n_patches))

    if dropped_classes:
        logger.warning("\nDropped %d classes (< %d unique patches):",
                       len(dropped_classes), args.min_patches)
        for cls, n in dropped_classes:
            logger.warning("  %s: only %d patches", cls, n)

    logger.info("\nKeeping %d classes for training", len(included_classes))

    # ── Step 4: Remove dropped classes from patch labels ────────────────────
    dropped_set = {cls for cls, _ in dropped_classes}
    for patch_id in list(patch_classes.keys()):
        patch_classes[patch_id] -= dropped_set
        if not patch_classes[patch_id]:
            del patch_classes[patch_id]

    # ── Step 5: Reassign primary classes and balance ────────────────────────
    # Recount after filtering
    class_counts_filtered = Counter()
    for classes in patch_classes.values():
        class_counts_filtered.update(classes)

    primary_to_patches = defaultdict(list)
    for patch_id, classes in patch_classes.items():
        primary = min(classes, key=lambda c: class_counts_filtered.get(c, 0))
        if primary in included_classes:
            primary_to_patches[primary].append(patch_id)

    target = args.target_per_class
    rows = []

    for cls in included_classes:
        pool = primary_to_patches.get(cls, [])
        if not pool:
            continue

        if len(pool) >= target:
            chosen = random.sample(pool, target)
        else:
            chosen = []
            while len(chosen) < target:
                chosen.extend(pool)
            random.shuffle(chosen)
            chosen = chosen[:target]
            logger.info("  %s: %d patches oversampled to %d (%.1fx)",
                        cls, len(pool), target, target / len(pool))

        for patch_id in chosen:
            classes = patch_classes[patch_id]
            rows.append({
                'patch_id': patch_id,
                's1_name': patch_s1[patch_id],
                'input': random.choice(QUESTIONS),
                'output': make_answer(classes),
                'type': 'land_cover',
                'category': cls,
            })

        if len(pool) >= target:
            logger.info("  %s: %d samples (from %d patches)", cls, len(chosen), len(pool))

    random.shuffle(rows)
    result = pd.DataFrame(rows)

    result.to_parquet(args.output, index=False)
    logger.info("\nSaved %d balanced samples to %s", len(result), args.output)
    logger.info("Classes covered: %d / 19", len(included_classes))

    logger.info("\nFinal per-class breakdown:")
    for cls in included_classes:
        sub = result[result['category'] == cls]
        logger.info("  %-70s %4d rows, %5d unique patches",
                     cls, len(sub), sub['patch_id'].nunique())


if __name__ == "__main__":
    main()
