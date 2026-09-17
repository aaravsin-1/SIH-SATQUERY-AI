"""
Demo: run GeoChat grounding through our trained Optical-SAR pipeline.
Shows bounding boxes for detected land cover classes.

Usage:
    python scripts/demo_grounding.py --checkpoint runs/real_v2_stable/final
"""
from __future__ import annotations
import argparse
import sys
import json
from pathlib import Path

import torch
import yaml
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.geochat_wrapper import load_finetuned_optical_sar_geochat, IMAGE_TOKEN_INDEX
from models.multimodal_merge import merge_text_and_vision
from data.preprocessing import preprocess_sar, preprocess_optical, load_geotiff


def run_grounding(model, tokenizer, dual_tower, fusion_adapter, s1, s2, question, device, mode="grounding"):
    """Run inference with grounding or refer prefix."""
    from geochat.mm_utils import tokenizer_image_token

    if mode == "grounding":
        prompt = f"USER: <image>\n[grounding] {question} ASSISTANT:"
    elif mode == "refer":
        prompt = f"USER: <image>\n[refer] Give me the location of <p> {question} </p> ASSISTANT:"
    else:  # standard
        prompt = f"USER: <image>\n{question} ASSISTANT:"

    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(device)

    tower_dtype = next(dual_tower.parameters()).dtype

    with torch.no_grad():
        tower_out = dual_tower(
            s1=s1.to(device, dtype=tower_dtype),
            s2=s2.to(device, dtype=tower_dtype),
        )
        vision_tokens = fusion_adapter(
            s1_tower_out=tower_out["s1"], s2_tower_out=tower_out["s2"]
        )
        merged = merge_text_and_vision(model, input_ids, vision_tokens, IMAGE_TOKEN_INDEX)
        attn_mask = torch.ones(merged["inputs_embeds"].shape[:2], dtype=torch.long, device=device)

        gen_out = model.generate(
            inputs_embeds=merged["inputs_embeds"],
            attention_mask=attn_mask,
            max_new_tokens=256,
            do_sample=False,
            repetition_penalty=1.3,
        )

    return tokenizer.decode(gen_out[0], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real_10k_v2_stable.yaml")
    ap.add_argument("--checkpoint", default="runs/real_v2_stable/final")
    ap.add_argument("--patch_id", default=None, help="Specific S2 patch ID to use")
    ap.add_argument("--n_samples", type=int, default=5)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ckpt = Path(args.checkpoint)
    lora_dir = str(ckpt / "lora_adapter")
    fusion_ckpt = str(ckpt / "fusion_adapter.pt")
    tower_ckpt = str(ckpt / "tower_layer4.pt") if (ckpt / "tower_layer4.pt").exists() else None

    print("Loading model...")
    model, tokenizer, dual_tower, fusion_adapter = load_finetuned_optical_sar_geochat(
        lora_adapter_dir=lora_dir,
        fusion_adapter_ckpt=fusion_ckpt,
        decur_checkpoint_path=cfg["decur_checkpoint_path"],
        geochat_repo_or_path=cfg.get("geochat_repo", "MBZUAI/geochat-7B"),
        load_in_4bit=cfg.get("load_in_4bit", True),
        use_cross_attention=cfg.get("use_cross_attention", False),
        tower_layer4_ckpt=tower_ckpt,
    )
    device = next(model.parameters()).device

    # Find sample patches
    import pandas as pd
    val_df = pd.read_parquet("data_index/val_real.parquet")

    if args.patch_id:
        samples = val_df[val_df["patch_id"] == args.patch_id]
    else:
        samples = val_df.head(args.n_samples)

    s1_dir = Path(cfg["s1_dir"])
    s2_dir = Path(cfg["s2_dir"])
    norm_path = cfg["norm_stats_path"]
    with open(norm_path) as f:
        norm = yaml.safe_load(f)

    from data.bigearthnet_txt_dataset import _s2_band_paths, _load_s2_stack, S2_BAND_ORDER

    print(f"\n{'='*60}")
    print("GROUNDING DEMO — Optical+SAR → GeoChat with [grounding]")
    print(f"{'='*60}\n")

    for _, row in samples.iterrows():
        patch_id = row["patch_id"]
        s1_name = row["s1_name"]
        gold = row["output"]

        # Load SAR — load_geotiff returns [bands, H, W], stack VV+VH into [2, H, W]
        vv = load_geotiff(s1_dir / s1_name / f"{s1_name}_VV.tif")[0]  # [H, W]
        vh = load_geotiff(s1_dir / s1_name / f"{s1_name}_VH.tif")[0]  # [H, W]
        vv_vh = np.stack([vv, vh], axis=0)  # [2, H, W]
        sar = preprocess_sar(vv_vh, norm_path).unsqueeze(0)

        # Load optical
        s2_paths = _s2_band_paths(s2_dir, patch_id)
        if s2_paths is None:
            print(f"  Skipping {patch_id} — missing S2 bands")
            continue
        opt_stack = _load_s2_stack(s2_paths)
        opt = preprocess_optical(opt_stack).unsqueeze(0)

        # Run standard (no grounding)
        standard = run_grounding(model, tokenizer, dual_tower, fusion_adapter, sar, opt,
                                  "What types of land cover are present in this satellite image?",
                                  device, mode="standard")

        # Run with [grounding]
        grounded = run_grounding(model, tokenizer, dual_tower, fusion_adapter, sar, opt,
                                  "What types of land cover are present in this satellite image?",
                                  device, mode="grounding")

        # Run with [refer] for a specific class
        gold_classes = [c.strip().rstrip('.') for c in gold.split(':')[-1].split(',')]
        first_class = gold_classes[0] if gold_classes else "Urban fabric"
        referred = run_grounding(model, tokenizer, dual_tower, fusion_adapter, sar, opt,
                                  first_class, device, mode="refer")

        print(f"Patch: {patch_id}")
        print(f"  Gold: {gold[:120]}")
        print(f"  Standard:  {standard[:150]}")
        print(f"  Grounded:  {grounded[:150]}")
        print(f"  Refer({first_class}): {referred[:150]}")
        print()


if __name__ == "__main__":
    main()
