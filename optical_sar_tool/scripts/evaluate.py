"""
Evaluates the trained Optical-SAR model on a held-out validation set.

Metrics:
  - Multi-label classification: micro/macro F1, precision, recall
    (by extracting predicted classes from generated text vs ground truth)
  - Generation quality: mean answer length, vocabulary diversity
  - Per-class precision/recall breakdown

Usage:
    python scripts/evaluate.py \
        --config configs/real_2k.yaml \
        --val_index data_index/val_real.parquet \
        --lora_dir ./runs/real_2k/final/lora_adapter \
        --fusion_ckpt ./runs/real_2k/final/fusion_adapter.pt
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.bigearthnet_txt_dataset import BigEarthNetTxtDataset, collate_fn
from models.geochat_wrapper import (
    load_finetuned_optical_sar_geochat,
    IMAGE_TOKEN_INDEX,
)
from models.multimodal_merge import merge_text_and_vision

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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


def extract_classes(text: str) -> set[str]:
    """Extract BigEarthNet classes mentioned in generated text.

    Uses exact matching first, then fuzzy synonyms for common
    rephrasings GeoChat might produce instead of the canonical name.
    """
    lower = text.lower()
    found = {cls for cls in BIGEARTHNET_19_CLASSES if cls.lower() in lower}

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

    # Per-class TP, FP, FN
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

    # Micro-averaged (global TP/FP/FN)
    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    micro_p = total_tp / (total_tp + total_fp + 1e-8)
    micro_r = total_tp / (total_tp + total_fn + 1e-8)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-8)

    # Macro-averaged (per-class, then mean)
    per_class = {}
    macro_p_vals, macro_r_vals, macro_f1_vals = [], [], []
    for c in classes:
        p = tp[c] / (tp[c] + fp[c] + 1e-8)
        r = tp[c] / (tp[c] + fn[c] + 1e-8)
        f1 = 2 * p * r / (p + r + 1e-8)
        per_class[c] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
                        "support": tp[c] + fn[c]}
        if tp[c] + fn[c] > 0:  # only classes with actual support
            macro_p_vals.append(p)
            macro_r_vals.append(r)
            macro_f1_vals.append(f1)

    macro_p = np.mean(macro_p_vals) if macro_p_vals else 0.0
    macro_r = np.mean(macro_r_vals) if macro_r_vals else 0.0
    macro_f1 = np.mean(macro_f1_vals) if macro_f1_vals else 0.0

    # Exact match ratio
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--val_index", required=True)
    ap.add_argument("--lora_dir", default=None, help="Override LoRA checkpoint dir")
    ap.add_argument("--fusion_ckpt", default=None, help="Override FusionAdapter checkpoint")
    ap.add_argument("--tower_layer4_ckpt", default=None, help="Override tower layer4 checkpoint")
    ap.add_argument("--max_samples", type=int, default=None, help="Limit eval samples")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--repetition_penalty", type=float, default=1.2)
    ap.add_argument("--output", default=None, help="Path to save JSON results")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    lora_dir = args.lora_dir or str(Path(cfg["output_dir"]) / "final" / "lora_adapter")
    fusion_ckpt = args.fusion_ckpt or str(Path(cfg["output_dir"]) / "final" / "fusion_adapter.pt")

    # v2: tower_layer4 checkpoint
    tower_layer4_ckpt = args.tower_layer4_ckpt
    if tower_layer4_ckpt is None and cfg.get("unfreeze_layer4", False):
        candidate = str(Path(lora_dir).parent / "tower_layer4.pt")
        if Path(candidate).exists():
            tower_layer4_ckpt = candidate

    # Load model
    logger.info("Loading trained model from %s ...", lora_dir)
    model, tokenizer, dual_tower, fusion_adapter = load_finetuned_optical_sar_geochat(
        lora_adapter_dir=lora_dir,
        fusion_adapter_ckpt=fusion_ckpt,
        decur_checkpoint_path=cfg["decur_checkpoint_path"],
        geochat_repo_or_path=cfg.get("geochat_repo", "MBZUAI/geochat-7B"),
        load_in_4bit=cfg.get("load_in_4bit", True),
        use_cross_attention=cfg.get("use_cross_attention", False),
        tower_layer4_ckpt=tower_layer4_ckpt,
    )
    device = next(model.parameters()).device

    # Load validation data
    logger.info("Loading validation set: %s", args.val_index)
    val_df = pd.read_parquet(args.val_index)
    if args.max_samples:
        val_df = val_df.head(args.max_samples)

    from datasets import Dataset as HFDataset
    hf_ds = HFDataset.from_pandas(val_df)
    val_dataset = BigEarthNetTxtDataset(
        hf_dataset=hf_ds,
        s1_dir=cfg["s1_dir"],
        s2_dir=cfg["s2_dir"],
        norm_stats_path=cfg["norm_stats_path"],
        sar_already_db=cfg.get("sar_already_db", False),
    )
    loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)

    # Generate predictions
    from geochat.mm_utils import tokenizer_image_token

    all_preds = []
    all_golds = []
    all_answers = []
    tower_dtype = next(dual_tower.parameters()).dtype

    logger.info("Running inference on %d samples...", len(val_dataset))
    for i, batch in enumerate(loader):
        s1 = batch["sar"].to(device, dtype=tower_dtype)
        s2 = batch["optical"].to(device, dtype=tower_dtype)
        question = batch["question"][0]
        gold_answer = batch["answer"][0]

        prompt = f"USER: <image>\n{question} ASSISTANT:"
        input_ids = tokenizer_image_token(
            prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            tower_out = dual_tower(s1=s1, s2=s2)
            vision_tokens = fusion_adapter(
                s1_tower_out=tower_out["s1"], s2_tower_out=tower_out["s2"]
            )
            merged = merge_text_and_vision(model, input_ids, vision_tokens, IMAGE_TOKEN_INDEX)
            attn_mask = torch.ones(merged["inputs_embeds"].shape[:2], dtype=torch.long, device=device)

            gen_out = model.generate(
                inputs_embeds=merged["inputs_embeds"],
                attention_mask=attn_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=args.repetition_penalty,
            )

        generated = tokenizer.decode(gen_out[0], skip_special_tokens=True).strip()
        pred_classes = extract_classes(generated)
        gold_classes = extract_classes(gold_answer)

        all_preds.append(pred_classes)
        all_golds.append(gold_classes)
        all_answers.append({
            "patch_id": batch["patch_id"][0],
            "question": question,
            "gold": gold_answer,
            "predicted": generated,
            "gold_classes": sorted(gold_classes),
            "pred_classes": sorted(pred_classes),
        })

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(val_dataset)}] last pred: {generated[:80]}...")

    # Compute metrics
    metrics = compute_metrics(all_preds, all_golds)

    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nSamples evaluated: {metrics['n_samples']}")
    print(f"\nOverall Metrics:")
    print(f"  Micro F1:       {metrics['micro_f1']:.4f}")
    print(f"  Micro Precision:{metrics['micro_precision']:.4f}")
    print(f"  Micro Recall:   {metrics['micro_recall']:.4f}")
    print(f"  Macro F1:       {metrics['macro_f1']:.4f}")
    print(f"  Macro Precision:{metrics['macro_precision']:.4f}")
    print(f"  Macro Recall:   {metrics['macro_recall']:.4f}")
    print(f"  Exact Match:    {metrics['exact_match']:.4f}")

    print(f"\nPer-Class Breakdown (classes with support > 0):")
    print(f"  {'Class':<65} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Sup':>5}")
    print(f"  {'-'*88}")
    for cls, m in sorted(metrics["per_class"].items(), key=lambda x: -x[1]["support"]):
        if m["support"] > 0:
            print(f"  {cls:<65} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {m['support']:>5}")

    # Sample predictions
    print(f"\nSample Predictions (first 5):")
    for a in all_answers[:5]:
        print(f"\n  Patch: {a['patch_id']}")
        print(f"  Gold:  {a['gold'][:120]}")
        print(f"  Pred:  {a['predicted'][:120]}")
        print(f"  Gold classes: {a['gold_classes']}")
        print(f"  Pred classes: {a['pred_classes']}")

    # Save results
    out_path = args.output or str(Path(cfg["output_dir"]) / "eval_results.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"metrics": metrics, "predictions": all_answers}, f, indent=2, default=list)
    logger.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
