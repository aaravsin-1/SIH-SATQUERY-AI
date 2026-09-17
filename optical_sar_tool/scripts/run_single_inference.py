"""
Run inference on a single S1+S2 patch pair.

Usage:
    python scripts/run_single_inference.py \
        --s2_patch real_data/BigEarthNet-S2/PATCH_NAME \
        --s1_patch real_data/BigEarthNet-S1/S1_NAME \
        --checkpoint runs/qwen_v1/epoch3 \
        --config configs/qwen_10k_v1.yaml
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
from models.qwen_wrapper import (
    load_finetuned_qwen,
    IMAGE_TOKEN_INDEX,
    tokenizer_image_token,
    format_inference_prompt,
)
from models.multimodal_merge import merge_text_and_vision


S2_BAND_ORDER = ["B01","B02","B03","B04","B05","B06","B07","B08","B8A","B09","B11","B12"]
TARGET_H, TARGET_W = 120, 120


def load_s2_patch(s2_dir: Path) -> np.ndarray:
    """Load all 12 S2 bands and resize to 120x120. Returns [12, 120, 120]."""
    bands = []
    for band in S2_BAND_ORDER:
        f = s2_dir / f"{s2_dir.name}_{band}.tif"
        b = load_geotiff(f)  # [1, H, W]
        h, w = b.shape[1], b.shape[2]
        if h != TARGET_H or w != TARGET_W:
            b = scipy_zoom(b, (1, TARGET_H / h, TARGET_W / w), order=1)
        bands.append(b)
    return np.concatenate(bands, axis=0)  # [12, 120, 120]


def load_s1_patch(s1_dir: Path) -> np.ndarray:
    """Load VV+VH and resize to 120x120. Returns [2, 120, 120]."""
    channels = []
    for pol in ["VV", "VH"]:
        f = s1_dir / f"{s1_dir.name}_{pol}.tif"
        b = load_geotiff(f)
        h, w = b.shape[1], b.shape[2]
        if h != TARGET_H or w != TARGET_W:
            b = scipy_zoom(b, (1, TARGET_H / h, TARGET_W / w), order=1)
        channels.append(b)
    return np.concatenate(channels, axis=0)  # [2, 120, 120]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2_patch", required=True)
    ap.add_argument("--s1_patch", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--question", default="What types of land cover are present in this satellite image?")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    s2_dir = Path(args.s2_patch)
    s1_dir = Path(args.s1_patch)
    ckpt = Path(args.checkpoint)

    print(f"S2 patch: {s2_dir.name}")
    print(f"S1 patch: {s1_dir.name}")

    # ── Load images ────────────────────────────────────────────────────
    print("\nLoading images...")
    s2_raw = load_s2_patch(s2_dir)
    optical = preprocess_optical(s2_raw)
    print(f"  Optical: {optical.shape}")

    s1_raw = load_s1_patch(s1_dir)
    sar = preprocess_sar(s1_raw, cfg["norm_stats_path"],
                         already_db=cfg.get("sar_already_db", False))
    print(f"  SAR: {sar.shape}")

    # ── Load model ─────────────────────────────────────────────────────
    print("\nLoading model (first run downloads Qwen2.5-7B ~14.5GB)...")
    lora_dir = str(ckpt / "lora_adapter")
    fusion_ckpt = str(ckpt / "fusion_adapter.pt")
    tower_ckpt = str(ckpt / "tower_layer4.pt") if (ckpt / "tower_layer4.pt").exists() else None

    model, tokenizer, dual_tower, fusion_adapter = load_finetuned_qwen(
        lora_adapter_dir=lora_dir,
        fusion_adapter_ckpt=fusion_ckpt,
        decur_checkpoint_path=cfg["decur_checkpoint_path"],
        qwen_model=cfg.get("qwen_model", "Qwen/Qwen2.5-7B-Instruct"),
        load_in_4bit=True,  # always 4-bit for local inference
        use_cross_attention=cfg.get("use_cross_attention", False),
        tower_layer4_ckpt=tower_ckpt,
    )
    device = next(model.parameters()).device
    tower_dtype = next(dual_tower.parameters()).dtype
    print(f"  Model on {device}")

    # ── Run inference ──────────────────────────────────────────────────
    print(f"\nQuestion: {args.question}")
    print("Generating...")

    stop_token_ids = [
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.eos_token_id,
    ]
    stop_token_ids = [t for t in stop_token_ids if t is not None]

    prompt = format_inference_prompt(args.question)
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
            repetition_penalty=1.1,
            eos_token_id=stop_token_ids,
        )

    response = tokenizer.decode(gen_out[0], skip_special_tokens=True).strip()
    for tag in ["<|im_start|>", "<|im_end|>", "assistant", "system", "user"]:
        response = response.replace(tag, "")
    response = response.strip()

    print(f"\n{'='*60}")
    print(f"  PREDICTION: {response}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
