"""
Evaluates the Qwen2.5-7B trained model on the validation set.
Same metrics as evaluate.py (GeoChat version), different model backend.

Usage:
    python scripts/evaluate_qwen.py \
        --config configs/qwen_10k_v1.yaml \
        --val_index data_index/val_real.parquet \
        --checkpoint runs/qwen_v1/final

    # Or specific checkpoint:
    python scripts/evaluate_qwen.py \
        --config configs/qwen_10k_v1.yaml \
        --val_index data_index/val_real.parquet \
        --checkpoint runs/qwen_v1/epoch1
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
from models.qwen_wrapper import (
    load_finetuned_qwen,
    IMAGE_TOKEN_INDEX,
    tokenizer_image_token,
    format_inference_prompt,
)
from models.multimodal_merge import merge_text_and_vision

# Shared metrics — no geochat dependency
from scripts.metrics import BIGEARTHNET_19_CLASSES, extract_classes, compute_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--val_index", required=True)
    ap.add_argument("--checkpoint", required=True, help="Checkpoint dir (e.g. runs/qwen_v1/epoch1)")
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--repetition_penalty", type=float, default=1.1,
                    help="Lower than GeoChat (1.2) since Qwen repeats less")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ckpt = Path(args.checkpoint)
    lora_dir = str(ckpt / "lora_adapter")
    fusion_ckpt = str(ckpt / "fusion_adapter.pt")
    tower_ckpt = str(ckpt / "tower_layer4.pt") if (ckpt / "tower_layer4.pt").exists() else None

    # Load model
    logger.info("Loading Qwen model from %s ...", ckpt)
    model, tokenizer, dual_tower, fusion_adapter = load_finetuned_qwen(
        lora_adapter_dir=lora_dir,
        fusion_adapter_ckpt=fusion_ckpt,
        decur_checkpoint_path=cfg["decur_checkpoint_path"],
        qwen_model=cfg.get("qwen_model", "Qwen/Qwen2.5-7B-Instruct"),
        load_in_4bit=cfg.get("load_in_4bit", True),
        use_cross_attention=cfg.get("use_cross_attention", False),
        tower_layer4_ckpt=tower_ckpt,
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
    loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                        num_workers=0, collate_fn=collate_fn)

    # Generate predictions
    all_preds = []
    all_golds = []
    all_answers = []
    tower_dtype = next(dual_tower.parameters()).dtype

    # Qwen stop tokens
    stop_token_ids = [
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.eos_token_id,
    ]
    # Filter None values
    stop_token_ids = [t for t in stop_token_ids if t is not None]

    logger.info("Running inference on %d samples...", len(val_dataset))
    for i, batch in enumerate(loader):
        s1 = batch["sar"].to(device, dtype=tower_dtype)
        s2 = batch["optical"].to(device, dtype=tower_dtype)
        question = batch["question"][0]
        gold_answer = batch["answer"][0]

        # Build prompt
        prompt = format_inference_prompt(question)
        input_ids = tokenizer_image_token(
            prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            tower_out = dual_tower(s1=s1, s2=s2)
            vision_tokens = fusion_adapter(
                s1_tower_out=tower_out["s1"], s2_tower_out=tower_out["s2"],
            )
            merged = merge_text_and_vision(
                model, input_ids, vision_tokens, IMAGE_TOKEN_INDEX,
            )
            attn_mask = torch.ones(
                merged["inputs_embeds"].shape[:2], dtype=torch.long, device=device,
            )

            gen_out = model.generate(
                inputs_embeds=merged["inputs_embeds"],
                attention_mask=attn_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=args.repetition_penalty,
                eos_token_id=stop_token_ids,
            )

        generated = tokenizer.decode(gen_out[0], skip_special_tokens=True).strip()
        # Clean up any leftover chat template tokens
        for tag in ["<|im_start|>", "<|im_end|>", "assistant", "system", "user"]:
            generated = generated.replace(tag, "")
        generated = generated.strip()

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
    print("EVALUATION RESULTS — Qwen2.5-7B")
    print(f"Checkpoint: {ckpt}")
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

    print(f"\n  ** Baseline (GeoChat v2): F1=0.546, P=0.445, R=0.706 **")
    diff = metrics['micro_f1'] - 0.546
    print(f"  ** Delta F1: {diff:+.4f} {'✅ BETTER' if diff > 0 else '❌ WORSE'} **")

    print(f"\nPer-Class Breakdown:")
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
    out_path = args.output or str(ckpt / "eval_results.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"metrics": metrics, "predictions": all_answers}, f, indent=2, default=list)
    logger.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
