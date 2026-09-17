"""
Demo: GeoChat grounding on optical-only images — with visual output.
Draws bounding boxes on the satellite image and saves results.

Usage:
    python scripts/demo_grounding_visual.py
    python scripts/demo_grounding_visual.py --n_samples 5
"""
from __future__ import annotations
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# GeoChat image size
GEOCHAT_IMG_SIZE = 504

# Colors for bounding boxes
BBOX_COLORS = [
    (255, 0, 0),    # red
    (0, 255, 0),    # green
    (0, 100, 255),  # blue
    (255, 165, 0),  # orange
    (255, 0, 255),  # magenta
    (0, 255, 255),  # cyan
    (255, 255, 0),  # yellow
]


def parse_bboxes(text: str) -> list[dict]:
    """Parse GeoChat grounding output into bounding boxes.

    GeoChat format:
      <p>label</p> {<x1><y1><x2><y2>|<conf>}
    or just:
      {<x1><y1><x2><y2>|<conf>}

    Coordinates are 0-100 scale (percentage of image size).
    """
    boxes = []

    # Find all labeled boxes: <p>label</p> {<x1><y1><x2><y2>|<conf>}
    labeled = re.findall(
        r'<p>(.*?)</p>\s*\{<(\d+)><(\d+)><(\d+)><(\d+)>\|<(\d+)>\}',
        text
    )
    for label, x1, y1, x2, y2, conf in labeled:
        boxes.append({
            "label": label.strip(),
            "x1": int(x1), "y1": int(y1),
            "x2": int(x2), "y2": int(y2),
            "conf": int(conf),
        })

    # Find unlabeled boxes (refer mode): {<x1><y1><x2><y2>|<conf>}
    all_boxes = re.findall(
        r'\{<(\d+)><(\d+)><(\d+)><(\d+)>\|<(\d+)>\}',
        text
    )
    # Add any that weren't already captured as labeled
    labeled_coords = {(b["x1"], b["y1"], b["x2"], b["y2"]) for b in boxes}
    for x1, y1, x2, y2, conf in all_boxes:
        coords = (int(x1), int(y1), int(x2), int(y2))
        if coords not in labeled_coords:
            boxes.append({
                "label": "target",
                "x1": coords[0], "y1": coords[1],
                "x2": coords[2], "y2": coords[3],
                "conf": int(conf),
            })

    return boxes


def draw_boxes(pil_img: Image.Image, boxes: list[dict], title: str = "") -> Image.Image:
    """Draw bounding boxes on a PIL image. Returns a new image."""
    # Scale image up for better visibility
    display_size = 504
    img = pil_img.resize((display_size, display_size), Image.BILINEAR)
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    for i, box in enumerate(boxes):
        color = BBOX_COLORS[i % len(BBOX_COLORS)]

        # Convert 0-100 coordinates to pixel coordinates
        x1 = int(box["x1"] / 100 * display_size)
        y1 = int(box["y1"] / 100 * display_size)
        x2 = int(box["x2"] / 100 * display_size)
        y2 = int(box["y2"] / 100 * display_size)

        # Draw rectangle (3px thick)
        for t in range(3):
            draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)

        # Draw label background + text
        label = f"{box['label']} ({box['conf']}%)"
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        label_y = max(0, y1 - th - 6)
        draw.rectangle([x1, label_y, x1 + tw + 4, label_y + th + 4], fill=color)
        draw.text((x1 + 2, label_y + 2), label, fill=(255, 255, 255), font=font)

    # Draw title at top
    if title:
        draw.rectangle([0, 0, display_size, 20], fill=(0, 0, 0, 180))
        draw.text((4, 2), title, fill=(255, 255, 255), font=font)

    return img


def main():
    import argparse
    import pandas as pd
    from geochat.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria, process_images_demo
    from geochat.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from geochat.conversation import conv_templates
    from geochat.model.builder import load_pretrained_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--n_samples", type=int, default=3)
    ap.add_argument("--output_dir", default="runs/grounding_results")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading base GeoChat-7B (no LoRA, native vision)...")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        "MBZUAI/geochat-7B", None, "geochat-7B",
        load_4bit=True,
    )
    device = next(model.parameters()).device

    # Load val patches
    val_df = pd.read_parquet("data_index/val_real.parquet")
    samples = val_df.head(args.n_samples)
    s2_dir = Path("real_data/BigEarthNet-S2")

    from data.bigearthnet_txt_dataset import _s2_band_paths, S2_BAND_ORDER
    from data.preprocessing import load_geotiff

    print(f"\n{'='*60}")
    print("VISUAL GROUNDING DEMO — Optical-only → Base GeoChat")
    print(f"Output: {out_dir}")
    print(f"{'='*60}\n")

    for idx, (_, row) in enumerate(samples.iterrows()):
        patch_id = row["patch_id"]
        gold = row["output"]

        # Load S2 RGB bands
        s2_paths = _s2_band_paths(s2_dir, patch_id)
        if s2_paths is None:
            print(f"  Skipping {patch_id} — missing S2")
            continue

        b04 = load_geotiff(s2_paths[3])[0]  # Red
        b03 = load_geotiff(s2_paths[2])[0]  # Green
        b02 = load_geotiff(s2_paths[1])[0]  # Blue

        rgb = np.stack([b04, b03, b02], axis=-1)
        rgb = np.clip(rgb / 3000.0 * 255, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(rgb)

        # Process for GeoChat
        image_tensor = process_images_demo([pil_img], image_processor)
        image_tensor = image_tensor.to(device=device, dtype=torch.float16)

        queries = [
            ("grounding", "[grounding] Describe what you see in this satellite image."),
            ("refer", "[refer] Give me the location of <p> forest </p>"),
        ]

        print(f"Patch {idx+1}/{args.n_samples}: {patch_id}")
        print(f"  Gold: {gold[:100]}...")

        # Save original RGB
        orig_save = pil_img.resize((504, 504), Image.BILINEAR)
        orig_save.save(out_dir / f"{patch_id}_original.png")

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
                    max_new_tokens=256,
                    stopping_criteria=[stopping_criteria],
                )

            result = tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
            if result.endswith(stop_str):
                result = result[:-len(stop_str)].strip()

            print(f"  [{mode}]: {result[:150]}")

            # Parse and draw bounding boxes
            boxes = parse_bboxes(result)
            if boxes:
                img_with_boxes = draw_boxes(pil_img, boxes, title=f"{mode}: {patch_id}")
                save_path = out_dir / f"{patch_id}_{mode}.png"
                img_with_boxes.save(save_path)
                print(f"    → Saved {len(boxes)} box(es) to {save_path}")
            else:
                print(f"    → No bounding boxes found in output")

        print()

    print(f"Done! Results saved to {out_dir}/")


if __name__ == "__main__":
    main()
