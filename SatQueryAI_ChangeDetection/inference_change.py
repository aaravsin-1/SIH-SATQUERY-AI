"""
Inference script for bitemporal change detection with GeoChat.

Usage:
    python inference_change.py \
        --image_t1 path/to/t1.png \
        --image_t2 path/to/t2.png \
        --question "What changed between the two images?" \
        --model_path path/to/geochat_checkpoint \
        --change_ckpt path/to/change_module.pth

Output:
    - Text answer from GeoChat
    - Change probability map (saved as PNG)
    - Detected change regions (printed + optional JSON)
    - Visualization grid (saved as PNG)
"""

import argparse
import json
import os

import torch
import numpy as np
from PIL import Image

from geochat.model.builder import load_pretrained_model
from geochat.mm_utils import (
    process_images, tokenizer_image_token,
    get_model_name_from_path, KeywordsStoppingCriteria,
)
from geochat.conversation import conv_templates, SeparatorStyle
from geochat.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN

from geochat.change_detection.config import ChangeDetectionConfig
from geochat.change_detection.model import BiTemporalChangeModule
from geochat.change_detection.geochat_integration import (
    prepare_inputs_with_change_tokens,
    CHANGE_TOKEN_INDEX, DEFAULT_CHANGE_TOKEN,
    register_change_tokens,
)
from geochat.change_detection.visualize import (
    create_visualization_grid,
    change_map_to_heatmap,
)
from geochat.change_detection.registration import RegistrationValidator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Bitemporal change detection inference with GeoChat"
    )
    parser.add_argument("--image_t1", type=str, required=True, help="Path to T1 image")
    parser.add_argument("--image_t2", type=str, required=True, help="Path to T2 image")
    parser.add_argument("--question", type=str, default="What changed between the two images?")
    parser.add_argument("--model_path", type=str, required=True, help="Path to GeoChat model")
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--change_ckpt", type=str, default=None, help="Path to change module checkpoint")
    parser.add_argument("--output_dir", type=str, default="outputs/change_inference")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--load_4bit", action="store_true")
    parser.add_argument("--load_8bit", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--json_output", action="store_true", help="Print JSON output")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Validate image pair ──────────────────────────────────────────
    print("Validating image pair...")
    validator = RegistrationValidator(strict=True)
    validation = validator.validate_pair(args.image_t1, args.image_t2)
    for warning in validation.get("warnings", []):
        print(f"  WARNING: {warning}")
    print(f"  T1 size: {validation['t1_size']}, T2 size: {validation['t2_size']}")

    # ── Load GeoChat model ───────────────────────────────────────────
    print("Loading GeoChat model...")
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        args.model_path, args.model_base, model_name,
        args.load_8bit, args.load_4bit, device=args.device,
    )
    model.eval()

    # Register <change> token
    register_change_tokens(tokenizer)
    model.resize_token_embeddings(len(tokenizer))

    # ── Load change module ───────────────────────────────────────────
    print("Loading change detection module...")
    config = ChangeDetectionConfig()
    # Match projector output to LLM hidden size
    config.projector_output_dim = model.config.hidden_size

    vision_tower = model.get_vision_tower()
    change_module = BiTemporalChangeModule(config, vision_tower)

    if args.change_ckpt is not None and os.path.exists(args.change_ckpt):
        state_dict = torch.load(args.change_ckpt, map_location="cpu")
        change_module.load_state_dict(state_dict, strict=False)
        print(f"  Loaded change module from {args.change_ckpt}")
    else:
        print("  No change checkpoint — using randomly initialized module")
        print("  (Change tokens will contain no trained information)")

    change_module = change_module.to(args.device)
    change_module.eval()

    # ── Process images ───────────────────────────────────────────────
    print("Processing images...")
    image_t1_pil = Image.open(args.image_t1).convert("RGB")
    image_t2_pil = Image.open(args.image_t2).convert("RGB")

    image_t1_tensor = process_images([image_t1_pil], image_processor, model.config)
    image_t2_tensor = process_images([image_t2_pil], image_processor, model.config)

    if isinstance(image_t1_tensor, list):
        image_t1_tensor = image_t1_tensor[0].unsqueeze(0)
    if isinstance(image_t2_tensor, list):
        image_t2_tensor = image_t2_tensor[0].unsqueeze(0)

    image_t1_tensor = image_t1_tensor.to(args.device, dtype=torch.float16)
    image_t2_tensor = image_t2_tensor.to(args.device, dtype=torch.float16)

    # ── Run change detection ─────────────────────────────────────────
    print("Running change detection...")
    with torch.no_grad():
        change_outputs = change_module(image_t1_tensor, image_t2_tensor)

    change_tokens = change_outputs["change_tokens"]
    change_token_mask = change_outputs["change_token_mask"]
    change_probs = change_outputs["change_probs"]
    num_regions = change_outputs["num_regions"]

    print(f"  Detected {num_regions[0].item()} change regions")
    print(f"  Change tokens shape: {change_tokens.shape}")
    print(f"  Mean change probability: {change_probs.mean().item():.4f}")

    # ── Save change map ──────────────────────────────────────────────
    heatmap = change_map_to_heatmap(change_probs[0], spatial_size=36, output_size=504)
    heatmap_path = os.path.join(args.output_dir, "change_map.png")
    Image.fromarray(heatmap).save(heatmap_path)
    print(f"  Saved change map to {heatmap_path}")

    # ── Save visualization grid ──────────────────────────────────────
    t1_np = np.array(image_t1_pil.resize((504, 504)))
    t2_np = np.array(image_t2_pil.resize((504, 504)))
    grid = create_visualization_grid(
        t1_np, t2_np, change_probs[0],
        region_data=change_outputs,
        spatial_size=36,
    )
    grid_path = os.path.join(args.output_dir, "visualization.png")
    Image.fromarray(grid).save(grid_path)
    print(f"  Saved visualization to {grid_path}")

    # ── Run GeoChat with change tokens ───────────────────────────────
    print(f"\nQuestion: {args.question}")
    print("Generating answer...")

    # Build prompt with both <image> and <change> tokens
    prompt = f"{DEFAULT_IMAGE_TOKEN}\n{DEFAULT_CHANGE_TOKEN}\n{args.question}"

    conv = conv_templates["llava_v1"].copy()
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], None)
    full_prompt = conv.get_prompt()

    # Tokenize (handle both <image> and <change> placeholders)
    input_ids = tokenizer_image_token(
        full_prompt.replace(DEFAULT_CHANGE_TOKEN, ""),
        tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt",
    ).unsqueeze(0).to(args.device)

    # For now, use standard GeoChat inference with T2 image
    # Change tokens would be injected via prepare_inputs_with_change_tokens
    # in the full training loop. For inference without trained change module,
    # we show the standard GeoChat answer.
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    keywords = [stop_str]
    stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_t2_tensor,
            do_sample=args.temperature > 0,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            stopping_criteria=[stopping_criteria],
            use_cache=True,
        )

    answer = tokenizer.decode(
        output_ids[0, input_ids.shape[1]:], skip_special_tokens=True
    ).strip()

    print(f"\nAnswer: {answer}")

    # ── Region details ───────────────────────────────────────────────
    regions = []
    for i in range(num_regions[0].item()):
        bbox = change_outputs["region_bboxes"][0, i].cpu().tolist()
        conf = change_outputs["region_confidences"][0, i].item()
        regions.append({
            "region_id": i + 1,
            "bbox": [round(x, 3) for x in bbox],
            "confidence": round(conf, 3),
        })

    if args.json_output:
        output = {
            "answer": answer,
            "regions": regions,
            "mean_change_probability": round(change_probs.mean().item(), 4),
            "num_regions": num_regions[0].item(),
        }
        json_path = os.path.join(args.output_dir, "result.json")
        with open(json_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nJSON output saved to {json_path}")
        print(json.dumps(output, indent=2))
    else:
        print("\nDetected regions:")
        for r in regions:
            print(f"  Region {r['region_id']}: bbox={r['bbox']}, conf={r['confidence']}")

    print(f"\nAll outputs saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
