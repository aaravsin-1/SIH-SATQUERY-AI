"""
Demo: GeoChat grounding on optical-only images.
Uses base GeoChat (LoRA disabled) with its native CLIP vision encoder.

Usage:
    python scripts/demo_grounding_optical.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    import pandas as pd
    from geochat.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria
    from geochat.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from geochat.conversation import conv_templates
    from geochat.model.builder import load_pretrained_model

    print("Loading base GeoChat-7B (no LoRA, native vision)...")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        "MBZUAI/geochat-7B", None, "geochat-7B",
        load_4bit=True,
    )
    device = next(model.parameters()).device

    # Load val patches — we'll create RGB images from S2 bands
    val_df = pd.read_parquet("data_index/val_real.parquet")
    samples = val_df.head(3)
    s2_dir = Path("real_data/BigEarthNet-S2")

    from data.bigearthnet_txt_dataset import _s2_band_paths, S2_BAND_ORDER
    from data.preprocessing import load_geotiff

    print(f"\n{'='*60}")
    print("GROUNDING DEMO — Optical-only → Base GeoChat")
    print(f"{'='*60}\n")

    for _, row in samples.iterrows():
        patch_id = row["patch_id"]
        gold = row["output"]

        # Load S2 RGB bands (B04=Red, B03=Green, B02=Blue) and make a PIL image
        s2_paths = _s2_band_paths(s2_dir, patch_id)
        if s2_paths is None:
            print(f"  Skipping {patch_id} — missing S2")
            continue

        # B02=index1, B03=index2, B04=index3 in S2_BAND_ORDER
        b04 = load_geotiff(s2_paths[3])[0]  # Red
        b03 = load_geotiff(s2_paths[2])[0]  # Green
        b02 = load_geotiff(s2_paths[1])[0]  # Blue

        # Normalize to 0-255 for PIL
        rgb = np.stack([b04, b03, b02], axis=-1)  # [H, W, 3]
        rgb = np.clip(rgb / 3000.0 * 255, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(rgb)

        # Use GeoChat's own image processing (504x504, pad to square)
        from geochat.mm_utils import process_images_demo
        image_tensor = process_images_demo([pil_img], image_processor)
        image_tensor = image_tensor.to(device=device, dtype=torch.float16)

        queries = [
            ("standard", "What types of land cover are present in this satellite image?"),
            ("grounding", "[grounding] Describe what you see in this satellite image."),
            ("refer", "[refer] Give me the location of <p> forest </p>"),
        ]

        print(f"Patch: {patch_id}")
        print(f"  Gold: {gold[:120]}")

        for mode, question in queries:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + question
            conv = conv_templates["llava_v1"].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            input_ids = tokenizer_image_token(
                prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
            ).unsqueeze(0).to(device)

            stop_str = conv.sep2
            stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

            with torch.no_grad():
                output = model.generate(
                    input_ids,
                    images=image_tensor,
                    do_sample=False,
                    max_new_tokens=128,
                    stopping_criteria=[stopping_criteria],
                )

            result = tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
            if result.endswith(stop_str):
                result = result[:-len(stop_str)].strip()
            print(f"  {mode:>10}: {result[:150]}")

        print()


if __name__ == "__main__":
    main()
