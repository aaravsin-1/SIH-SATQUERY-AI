"""
Shared evaluation metrics for BigEarthNet classification.
No model-specific dependencies — used by both GeoChat and Qwen evaluation scripts.
"""
from __future__ import annotations

import numpy as np

# BigEarthNet 19-class nomenclature (reBEN v2.0)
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

# Fuzzy synonyms — only unambiguous ones that can't confuse classes
SYNONYMS = {
    "Arable land": ["farmland", "cropland", "cultivated land"],
    "Broad-leaved forest": ["deciduous forest", "broadleaf forest"],
    "Coniferous forest": ["evergreen forest", "pine forest"],
    "Mixed forest": ["mixed woodland"],
    "Permanent crops": ["orchards", "vineyards"],
    "Inland waters": ["water body", "water bodies"],
    "Beaches, dunes, sands": ["sand dune", "sandy area"],
    "Complex cultivation patterns": ["mixed farming"],
}


def extract_classes(text: str) -> set[str]:
    """Extract BigEarthNet classes mentioned in generated text."""
    lower = text.lower()
    found = {cls for cls in BIGEARTHNET_19_CLASSES if cls.lower() in lower}
    for cls, synonyms in SYNONYMS.items():
        if cls not in found:
            for syn in synonyms:
                if syn in lower:
                    found.add(cls)
                    break
    return found


def compute_metrics(
    all_preds: list[set[str]], all_golds: list[set[str]]
) -> dict:
    """Compute multi-label classification metrics."""
    classes = BIGEARTHNET_19_CLASSES
    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}

    for preds, golds in zip(all_preds, all_golds):
        for c in classes:
            if c in preds and c in golds:
                tp[c] += 1
            elif c in preds and c not in golds:
                fp[c] += 1
            elif c not in preds and c in golds:
                fn[c] += 1

    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    micro_p = total_tp / (total_tp + total_fp + 1e-8)
    micro_r = total_tp / (total_tp + total_fn + 1e-8)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-8)

    per_class = {}
    macro_p_vals, macro_r_vals, macro_f1_vals = [], [], []
    for c in classes:
        p = tp[c] / (tp[c] + fp[c] + 1e-8)
        r = tp[c] / (tp[c] + fn[c] + 1e-8)
        f1 = 2 * p * r / (p + r + 1e-8)
        per_class[c] = {"precision": round(p, 4), "recall": round(r, 4),
                        "f1": round(f1, 4), "support": tp[c] + fn[c]}
        if tp[c] + fn[c] > 0:
            macro_p_vals.append(p)
            macro_r_vals.append(r)
            macro_f1_vals.append(f1)

    macro_p = np.mean(macro_p_vals) if macro_p_vals else 0.0
    macro_r = np.mean(macro_r_vals) if macro_r_vals else 0.0
    macro_f1 = np.mean(macro_f1_vals) if macro_f1_vals else 0.0

    exact_matches = sum(1 for p, g in zip(all_preds, all_golds) if p == g)
    exact_match = exact_matches / len(all_preds) if all_preds else 0.0

    return {
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "exact_match": round(exact_match, 4),
        "n_samples": len(all_preds),
        "per_class": per_class,
    }
