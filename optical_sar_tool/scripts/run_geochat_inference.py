"""
Run inference on a single S1+S2 patch using GeoChat (already cached locally).
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import yaml
from scipy.ndimage import zoom as scipy_zoom

from data.preprocessing import preprocess_optical, preprocess_sar, load_geotiff
from models.geochat_wrapper import load_finetuned_optical_sar_geochat, IMAGE_TOKEN_INDEX
from models.multimodal_merge import merge_text_and_vision
from geochat.mm_utils import tokenizer_image_token

S2_BAND_ORDER = ["B01","B02","B03","B04","B05","B06","B07","B08","B8A","B09","B11","B12"]
TARGET_H, TARGET_W = 120, 120


def load_s2_patch(s2_dir):
    bands = []
    for band in S2_BAND_ORDER:
        f = s2_dir / f"{s2_dir.name}_{band}.tif"
        b = load_geotiff(f)
        h, w = b.shape[1], b.shape[2]
        if h != TARGET_H or w != TARGET_W:
            b = scipy_zoom(b, (1, TARGET_H / h, TARGET_W / w), order=1)
        bands.append(b)
    return np.concatenate(bands, axis=0)


def load_s1_patch(s1_dir):
    channels = []
    for pol in ["VV", "VH"]:
        f = s1_dir / f"{s1_dir.name}_{pol}.tif"
        b = load_geotiff(f)
        h, w = b.shape[1], b.shape[2]
        if h != TARGET_H or w != TARGET_W:
            b = scipy_zoom(b, (1, TARGET_H / h, TARGET_W / w), order=1)
        channels.append(b)
    return np.concatenate(channels, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2_patch", required=True)
    ap.add_argument("--s1_patch", required=True)
    ap.add_argument("--checkpoint", default="runs/real_v2_stable/final")
    ap.add_argument("--config", default="configs/real_10k_v2_stable.yaml")
    ap.add_argument("--question", default="What types of land cover are present in this satellite image?")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    s2_dir = Path(args.s2_patch)
    s1_dir = Path(args.s1_patch)
    ckpt = Path(args.checkpoint)

    print(f"S2 patch: {s2_dir.name}")
    print(f"S1 patch: {s1_dir.name}")

    # Load images
    print("\nLoading images...")
    s2_raw = load_s2_patch(s2_dir)
    optical = preprocess_optical(s2_raw)
    s1_raw = load_s1_patch(s1_dir)
    sar = preprocess_sar(s1_raw, cfg["norm_stats_path"],
                         already_db=cfg.get("sar_already_db", False))
    print(f"  Optical: {optical.shape}, SAR: {sar.shape}")

    # Load model
    print("\nLoading GeoChat model...")
    lora_dir = str(ckpt / "lora_adapter")
    fusion_ckpt = str(ckpt / "fusion_adapter.pt")
    tower_ckpt = str(ckpt / "tower_layer4.pt") if (ckpt / "tower_layer4.pt").exists() else None

    model, tokenizer, dual_tower, fusion_adapter = load_finetuned_optical_sar_geochat(
        lora_adapter_dir=lora_dir,
        fusion_adapter_ckpt=fusion_ckpt,
        decur_checkpoint_path=cfg["decur_checkpoint_path"],
        geochat_repo_or_path=cfg.get("geochat_repo", "MBZUAI/geochat-7B"),
        load_in_4bit=True,  # force 4-bit for 8GB GPU
        use_cross_attention=cfg.get("use_cross_attention", False),
        tower_layer4_ckpt=tower_ckpt,
    )
    device = next(model.parameters()).device
    tower_dtype = next(dual_tower.parameters()).dtype
    print(f"  Model on {device}")

    # Run inference
    print(f"\nQuestion: {args.question}")
    print("Generating...")

    prompt = f"USER: <image>\n{args.question} ASSISTANT:"
    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        s1_t = sar.unsqueeze(0).to(device, dtype=tower_dtype)
        s2_t = optical.unsqueeze(0).to(device, dtype=tower_dtype)
        tower_out = dual_tower(s1=s1_t, s2=s2_t)
        vision_tokens = fusion_adapter(
            s1_tower_out=tower_out["s1"], s2_tower_out=tower_out["s2"],
        )
        print(f"  tower_out s1 pooled: {tower_out['s1'].pooled.shape}, s2 pooled: {tower_out['s2'].pooled.shape}")
        print(f"  vision_tokens: {vision_tokens.shape}")
        print(f"  input_ids: {input_ids.shape}")
        merged = merge_text_and_vision(
            model, input_ids, vision_tokens, IMAGE_TOKEN_INDEX,
        )
        attn_mask = torch.ones(
            merged["inputs_embeds"].shape[:2], dtype=torch.long, device=device,
        )
        gen_out = model.generate(
            inputs_embeds=merged["inputs_embeds"],
            attention_mask=attn_mask,
            max_new_tokens=128,
            do_sample=False,
            repetition_penalty=1.2,
        )

    response = tokenizer.decode(gen_out[0], skip_special_tokens=True).strip()
    print(f"\n{'='*60}")
    print(f"  PREDICTION: {response}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
