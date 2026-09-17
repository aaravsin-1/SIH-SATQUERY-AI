#!/usr/bin/env python3
"""
SatQueryAI — Production CLI & Pipeline Inference Interface
Supports both programmatic Python API and CLI execution for bi-temporal satellite change detection.

Example CLI:
    python infer_change.py \
        --t1 demo_samples/scene1_before.png \
        --t2 demo_samples/scene1_after.png \
        --prompt "What type of change is the largest in the post-change image?" \
        --save_heatmap heatmap.png

Example Python API:
    from infer_change import SatQueryAIPipeline
    pipeline = SatQueryAIPipeline()
    res = pipeline.predict(image_t1="t1.png", image_t2="t2.png", prompt="Have buildings changed?")
    print(res["answer"], res["peak_confidence"])
"""

import os
import sys
import gc
import json
import argparse
from typing import Dict, Any, Optional, Union
import torch
import numpy as np
from PIL import Image
import matplotlib

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Dynamic namespace handling for geochat
if "geochat" not in sys.modules:
    import types
    _geochat = types.ModuleType("geochat")
    _geochat.__path__ = [
        os.path.join(PROJECT_ROOT, "geochat"),
        os.path.join(PROJECT_ROOT, "GeoChat", "geochat"),
    ]
    sys.modules["geochat"] = _geochat

from geochat.change_detection.config import ChangeDetectionConfig
from geochat.change_detection.model import BiTemporalChangeModule
from geochat.change_detection.geochat_integration import (
    prepare_inputs_with_change_tokens,
    register_change_tokens,
    CHANGE_TOKEN_INDEX,
    DEFAULT_CHANGE_TOKEN,
)
from geochat.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from geochat.mm_utils import tokenizer_image_token, expand2square
from geochat.model.builder import load_pretrained_model
from geochat.conversation import conv_templates
from peft import PeftModel


def ensure_pil(img: Union[str, Image.Image, np.ndarray]) -> Image.Image:
    """Helper to convert filepath, ndarray, or PIL to RGB PIL Image."""
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, str):
        return Image.open(img).convert("RGB")
    if isinstance(img, np.ndarray):
        return Image.fromarray(img).convert("RGB")
    return Image.open(img).convert("RGB")


def tokenize_with_change(prompt: str, tokenizer) -> torch.Tensor:
    """Tokenize prompt while preserving special <change> tokens."""
    parts = prompt.split(DEFAULT_CHANGE_TOKEN)
    if len(parts) == 1:
        return tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
    all_ids = []
    for i, part in enumerate(parts):
        part_ids = tokenizer_image_token(part, tokenizer, return_tensors="pt")
        all_ids.append(part_ids)
        if i < len(parts) - 1:
            all_ids.append(torch.tensor([CHANGE_TOKEN_INDEX], dtype=torch.long))
    return torch.cat(all_ids)


class SatQueryAIPipeline:
    """
    Unified SatQueryAI Inference Pipeline for Bi-temporal Satellite Analysis.
    Combines BiTemporalChangeModule with LoRA-tuned GeoChat-7B.
    """

    def __init__(
        self,
        base_model_path: str = "./checkpoints/geochat-7B",
        lora_path: str = "./checkpoints/stage4/lora_best",
        change_ckpt_path: str = "./checkpoints/stage4/best.pth",
        device: Optional[str] = None,
        load_4bit: bool = True,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.load_4bit = load_4bit
        self.base_model_path = base_model_path
        self.lora_path = lora_path
        self.change_ckpt_path = change_ckpt_path

        self._load_models()

    def _load_models(self):
        print(f"[{self.__class__.__name__}] Loading GeoChat base from {self.base_model_path} (4bit={self.load_4bit})...")
        self.tokenizer, base_model, self.image_processor, _ = load_pretrained_model(
            model_path=self.base_model_path,
            model_base=None,
            model_name="geochat-7B",
            load_8bit=False,
            load_4bit=self.load_4bit,
            device=self.device,
        )
        register_change_tokens(self.tokenizer, model=base_model)

        if self.lora_path and os.path.exists(self.lora_path):
            print(f"[{self.__class__.__name__}] Loading Stage 4 LoRA adapters from {self.lora_path}...")
            self.model = PeftModel.from_pretrained(base_model, self.lora_path)
        else:
            print(f"[{self.__class__.__name__}] Using base GeoChat without LoRA adapter...")
            self.model = base_model
        self.model.eval()

        print(f"[{self.__class__.__name__}] Initializing BiTemporalChangeModule...")
        config = ChangeDetectionConfig(
            training_stage=4,
            use_weighted_pooling=True,
            use_positional_embedding=True,
            use_boundary_tokens=True,
        )
        vision_tower = base_model.get_vision_tower()
        self.change_module = BiTemporalChangeModule(config, vision_tower)

        if self.change_ckpt_path and os.path.exists(self.change_ckpt_path):
            ckpt = torch.load(self.change_ckpt_path, map_location="cpu")
            state_dict = ckpt.get("model_state_dict", ckpt.get("change_projector", ckpt))
            self.change_module.load_state_dict(state_dict, strict=False)
            print(f"[{self.__class__.__name__}] Loaded ChangeModule weights from {self.change_ckpt_path}")

        self.change_module = self.change_module.to(self.device)
        self.change_module.eval()
        print(f"[{self.__class__.__name__}] Model ready on {self.device}.")

    def _preprocess_image(self, pil_img: Image.Image) -> torch.Tensor:
        mean_tuple = tuple(int(x * 255) for x in self.image_processor.image_mean)
        img_sq = expand2square(pil_img, mean_tuple)
        tensor = self.image_processor.preprocess(
            img_sq,
            do_resize=True,
            crop_size={"height": 504, "width": 504},
            size={"shortest_edge": 504},
            return_tensors="pt"
        )["pixel_values"].to(self.device, dtype=torch.float32)
        return tensor

    def predict(
        self,
        image_t1: Union[str, Image.Image],
        image_t2: Union[str, Image.Image],
        prompt: Optional[str] = None,
        max_new_tokens: int = 24,
    ) -> Dict[str, Any]:
        """
        Execute change detection and optional VLM question answering.
        """
        img1 = ensure_pil(image_t1)
        img2 = ensure_pil(image_t2)

        t1_tensor = self._preprocess_image(img1)
        t2_tensor = self._preprocess_image(img2)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self.autocast_dtype):
            # 1. Forward change detection network
            change_out = self.change_module(t1_tensor, t2_tensor)

            # Compute change probability map
            if "change_probs" in change_out and change_out["change_probs"] is not None:
                raw_p = change_out["change_probs"][0].squeeze(-1).float().cpu().numpy()
                spatial = int(np.sqrt(raw_p.shape[0]))
                probs_2d = raw_p.reshape(spatial, spatial)
            elif "change_logits" in change_out and change_out["change_logits"] is not None:
                raw_l = torch.sigmoid(change_out["change_logits"][0]).squeeze(-1).float().cpu().numpy()
                spatial = int(np.sqrt(raw_l.shape[0]))
                probs_2d = raw_l.reshape(spatial, spatial)
            else:
                probs_2d = np.zeros((36, 36))

            orig_w, orig_h = img2.size
            prob_full = Image.fromarray((probs_2d * 255).astype(np.uint8)).resize(
                (orig_w, orig_h), Image.Resampling.BILINEAR
            )
            prob_arr = np.array(prob_full) / 255.0
            peak_conf = float(prob_arr.max())
            mean_conf = float(prob_arr.mean())

            # Generate visual heatmap overlay
            cmap = matplotlib.colormaps["jet"]
            heat_rgb = (cmap(prob_arr)[:, :, :3] * 255).astype(np.uint8)
            t2_rgb = np.array(img2)
            mask_3d = np.repeat(prob_arr[:, :, np.newaxis], 3, axis=2)
            blended = (t2_rgb * (1.0 - 0.55 * mask_3d) + heat_rgb * (0.55 * mask_3d)).astype(np.uint8)
            blended_img = Image.fromarray(blended)

            answer = None
            if prompt and prompt.strip():
                # 2. Forward VLM with Change Tokens
                change_tokens = change_out["change_tokens"]
                change_token_mask = change_out["change_token_mask"]

                conv = conv_templates["vicuna_v1"].copy()
                user_content = f"{DEFAULT_IMAGE_TOKEN}\n{DEFAULT_CHANGE_TOKEN}\n{prompt.strip()}"
                conv.append_message(conv.roles[0], user_content)
                conv.append_message(conv.roles[1], None)
                full_prompt = conv.get_prompt()

                input_ids = tokenize_with_change(full_prompt, self.tokenizer).unsqueeze(0).to(self.device)
                attention_mask = input_ids.ne(self.tokenizer.pad_token_id).long()

                (
                    _, new_attention_mask, _,
                    new_input_embeds, _
                ) = prepare_inputs_with_change_tokens(
                    self.model,
                    input_ids, attention_mask,
                    past_key_values=None,
                    labels=None,
                    images=t2_tensor,
                    change_tokens=change_tokens,
                    change_token_mask=change_token_mask,
                    use_boundary_tokens=True,
                    tokenizer=self.tokenizer,
                )

                base_geochat = self.model.base_model.model if hasattr(self.model, "base_model") else self.model
                llama_core = base_geochat.get_model() if hasattr(base_geochat, "get_model") else base_geochat.model
                embed_fn = llama_core.embed_tokens
                lm_head = base_geochat.lm_head

                curr_embeds = new_input_embeds
                curr_attn = new_attention_mask
                past_kv = None
                gen_ids = []

                for _ in range(max_new_tokens):
                    out = llama_core(
                        inputs_embeds=curr_embeds,
                        attention_mask=curr_attn,
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    past_kv = out.past_key_values
                    logits = lm_head(out[0][:, -1, :])
                    tok = logits.argmax(dim=-1).item()
                    if tok in [self.tokenizer.eos_token_id, 2]:
                        break
                    gen_ids.append(tok)
                    last_tok = torch.tensor([[tok]], device=self.device)
                    curr_embeds = embed_fn(last_tok)
                    curr_attn = torch.cat([curr_attn, torch.ones((1, 1), device=self.device, dtype=curr_attn.dtype)], dim=1)

                answer = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Clean memory
        del t1_tensor, t2_tensor, change_out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "prompt": prompt,
            "answer": answer,
            "peak_confidence": round(peak_conf, 4),
            "mean_confidence": round(mean_conf, 4),
            "change_detected": bool(peak_conf >= 0.5),
            "heatmap_blended": blended_img,
            "raw_probabilities": prob_arr,
        }


def main():
    parser = argparse.ArgumentParser(description="SatQueryAI Bi-temporal Change Detection & Reasoning CLI")
    parser.add_argument("--t1", type=str, required=True, help="Path to Pre-event (T1) satellite image")
    parser.add_argument("--t2", type=str, required=True, help="Path to Post-event (T2) satellite image")
    parser.add_argument("--prompt", type=str, default="What type of change is the largest in the post-change image?",
                        help="Question to ask the VLM about changes between T1 and T2")
    parser.add_argument("--save_heatmap", type=str, default="change_heatmap.png",
                        help="Output path to save the change overlay heatmap")
    parser.add_argument("--base_model", type=str, default="./checkpoints/geochat-7B",
                        help="Path to base GeoChat-7B directory")
    parser.add_argument("--lora_path", type=str, default="./checkpoints/stage4/lora_best",
                        help="Path to Stage 4 LoRA adapters")
    parser.add_argument("--change_ckpt", type=str, default="./checkpoints/stage4/best.pth",
                        help="Path to ChangeModule checkpoint")
    parser.add_argument("--device", type=str, default="cuda", help="Device ('cuda' or 'cpu')")
    parser.add_argument("--json_output", action="store_true", help="Print response strictly as JSON")
    args = parser.parse_args()

    pipeline = SatQueryAIPipeline(
        base_model_path=args.base_model,
        lora_path=args.lora_path,
        change_ckpt_path=args.change_ckpt,
        device=args.device,
        load_4bit=True,
    )

    result = pipeline.predict(
        image_t1=args.t1,
        image_t2=args.t2,
        prompt=args.prompt,
    )

    if args.save_heatmap:
        result["heatmap_blended"].save(args.save_heatmap)
        heatmap_path = os.path.abspath(args.save_heatmap)
    else:
        heatmap_path = None

    output_payload = {
        "status": "success",
        "t1_image": args.t1,
        "t2_image": args.t2,
        "prompt": args.prompt,
        "answer": result["answer"],
        "peak_confidence": result["peak_confidence"],
        "change_detected": result["change_detected"],
        "heatmap_file": heatmap_path,
    }

    if args.json_output:
        print(json.dumps(output_payload, indent=2))
    else:
        print("\n" + "=" * 50)
        print("          SatQueryAI Inference Result          ")
        print("=" * 50)
        print(f"  Prompt:          {args.prompt}")
        print(f"  Predicted Answer:{result['answer']}")
        print(f"  Peak Confidence: {result['peak_confidence']:.2%}")
        print(f"  Change Detected: {'YES' if result['change_detected'] else 'NO'}")
        if heatmap_path:
            print(f"  Heatmap Saved:   {heatmap_path}")
        print("=" * 50)


if __name__ == "__main__":
    main()
