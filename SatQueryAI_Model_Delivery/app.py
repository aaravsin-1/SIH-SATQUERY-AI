#!/usr/bin/env python3
"""
SatQueryAI — Interactive Bi-temporal Satellite Change Detection & VLM Demo
Web UI powered by Gradio, GeoChat-7B, Stage 4 LoRA, and BiTemporalChangeModule.
"""

import os
import sys
import gc
import json
import torch
import numpy as np
from PIL import Image
import matplotlib

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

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


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AUTOCAST_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
MODEL = None
TOKENIZER = None
IMAGE_PROCESSOR = None
CHANGE_MODULE = None


def load_models():
    global MODEL, TOKENIZER, IMAGE_PROCESSOR, CHANGE_MODULE
    if MODEL is not None:
        return

    model_path = "./checkpoints/geochat-7B"
    lora_path = None
    change_ckpt = None

    if os.path.exists("./checkpoints/stage4/lora_best"):
        lora_path = "./checkpoints/stage4/lora_best"
        change_ckpt = "./checkpoints/stage4/best.pth"
    elif os.path.exists("./checkpoints/stage4/lora_step_2000"):
        lora_path = "./checkpoints/stage4/lora_step_2000"
        change_ckpt = "./checkpoints/stage4/checkpoint_step_2000.pth"
    elif os.path.exists("./checkpoints/stage4/lora_step_1500"):
        lora_path = "./checkpoints/stage4/lora_step_1500"
        change_ckpt = "./checkpoints/stage4/checkpoint_step_1500.pth"
    else:
        change_ckpt = "./checkpoints/stage3/best.pth"

    print("Loading base GeoChat-7B in 4-bit...")
    TOKENIZER, base_model, IMAGE_PROCESSOR, _ = load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name="geochat-7B",
        load_8bit=False,
        load_4bit=True,
        device=DEVICE,
    )
    register_change_tokens(TOKENIZER, model=base_model)

    if lora_path and os.path.exists(lora_path):
        print(f"Loading Stage 4 LoRA adapters from {lora_path}...")
        MODEL = PeftModel.from_pretrained(base_model, lora_path)
    else:
        print("Using base GeoChat (Stage 3 mode)...")
        MODEL = base_model
    MODEL.eval()

    print("Loading ChangeModule...")
    config = ChangeDetectionConfig(
        training_stage=4 if lora_path else 3,
        use_weighted_pooling=True,
        use_positional_embedding=True,
        use_boundary_tokens=True,
    )
    vision_tower = base_model.get_vision_tower()
    CHANGE_MODULE = BiTemporalChangeModule(config, vision_tower)

    if change_ckpt and os.path.exists(change_ckpt):
        ckpt = torch.load(change_ckpt, map_location="cpu")
        state_dict = ckpt.get("model_state_dict", ckpt.get("change_projector", ckpt))
        CHANGE_MODULE.load_state_dict(state_dict, strict=False)
        print(f"Loaded ChangeModule weights from {change_ckpt}")

    CHANGE_MODULE = CHANGE_MODULE.to(DEVICE)
    CHANGE_MODULE.eval()
    print("All models successfully loaded into memory!")


def tokenize_with_change(prompt, tokenizer):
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


def ensure_pil(img):
    if img is None:
        return None
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, str):
        return Image.open(img).convert("RGB")
    if isinstance(img, np.ndarray):
        return Image.fromarray(img).convert("RGB")
    if isinstance(img, dict) and "path" in img:
        return Image.open(img["path"]).convert("RGB")
    try:
        return Image.open(img).convert("RGB")
    except Exception:
        return Image.fromarray(np.array(img)).convert("RGB")


def generate_heatmap(img_t1, img_t2):
    img_t1 = ensure_pil(img_t1)
    img_t2 = ensure_pil(img_t2)
    if img_t1 is None or img_t2 is None:
        return None, "Please upload both Pre-event (T1) and Post-event (T2) images."

    load_models()

    mean_tuple = tuple(int(x * 255) for x in IMAGE_PROCESSOR.image_mean)
    t1_sq = expand2square(img_t1, mean_tuple)
    t2_sq = expand2square(img_t2, mean_tuple)

    t1_tensor = IMAGE_PROCESSOR.preprocess(
        t1_sq, do_resize=True,
        crop_size={"height": 504, "width": 504},
        size={"shortest_edge": 504}, return_tensors="pt"
    )["pixel_values"].to(DEVICE, dtype=torch.float32)

    t2_tensor = IMAGE_PROCESSOR.preprocess(
        t2_sq, do_resize=True,
        crop_size={"height": 504, "width": 504},
        size={"shortest_edge": 504}, return_tensors="pt"
    )["pixel_values"].to(DEVICE, dtype=torch.float32)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=AUTOCAST_DTYPE):
        out = CHANGE_MODULE(t1_tensor, t2_tensor)
        if "change_probs" in out and out["change_probs"] is not None:
            raw_p = out["change_probs"][0].squeeze(-1).float().cpu().numpy()
            spatial = int(np.sqrt(raw_p.shape[0]))
            probs = raw_p.reshape(spatial, spatial)
        elif "change_logits" in out and out["change_logits"] is not None:
            raw_l = torch.sigmoid(out["change_logits"][0]).squeeze(-1).float().cpu().numpy()
            spatial = int(np.sqrt(raw_l.shape[0]))
            probs = raw_l.reshape(spatial, spatial)
        else:
            probs = np.zeros((36, 36))

    orig_w, orig_h = img_t2.size
    prob_img = Image.fromarray((probs * 255).astype(np.uint8)).resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    prob_arr = np.array(prob_img) / 255.0

    cmap = matplotlib.colormaps["jet"]
    colored_heatmap = cmap(prob_arr)[:, :, :3]
    colored_heatmap = (colored_heatmap * 255).astype(np.uint8)

    t2_arr = np.array(img_t2.convert("RGB"))
    mask_3d = np.repeat(prob_arr[:, :, np.newaxis], 3, axis=2)
    blended = (t2_arr * (1.0 - 0.55 * mask_3d) + colored_heatmap * (0.55 * mask_3d)).astype(np.uint8)

    del t1_tensor, t2_tensor, out
    gc.collect()
    torch.cuda.empty_cache()

    return Image.fromarray(blended), f"Change detection completed! Peak change confidence: {prob_arr.max():.2f}"


def chat_vlm(img_t1, img_t2, question: str, history):
    img_t1 = ensure_pil(img_t1)
    img_t2 = ensure_pil(img_t2)
    if img_t1 is None or img_t2 is None:
        history = history or []
        msg = "⚠️ Please upload both T1 (before) and T2 (after) satellite images first."
        if len(history) > 0 and isinstance(history[0], dict):
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": msg})
        else:
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": msg})
        return history, ""

    if not question.strip():
        return history, ""

    load_models()

    mean_tuple = tuple(int(x * 255) for x in IMAGE_PROCESSOR.image_mean)
    t1_sq = expand2square(img_t1.convert("RGB"), mean_tuple)
    t2_sq = expand2square(img_t2.convert("RGB"), mean_tuple)

    t1_tensor = IMAGE_PROCESSOR.preprocess(
        t1_sq, do_resize=True,
        crop_size={"height": 504, "width": 504},
        size={"shortest_edge": 504}, return_tensors="pt"
    )["pixel_values"].to(DEVICE, dtype=torch.float32)

    t2_tensor = IMAGE_PROCESSOR.preprocess(
        t2_sq, do_resize=True,
        crop_size={"height": 504, "width": 504},
        size={"shortest_edge": 504}, return_tensors="pt"
    )["pixel_values"].to(DEVICE, dtype=torch.float32)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=AUTOCAST_DTYPE):
        change_out = CHANGE_MODULE(t1_tensor, t2_tensor)
        change_tokens = change_out["change_tokens"]
        change_token_mask = change_out["change_token_mask"]

        conv = conv_templates["vicuna_v1"].copy()
        user_prompt = f"{DEFAULT_IMAGE_TOKEN}\n{DEFAULT_CHANGE_TOKEN}\n{question.strip()}"
        conv.append_message(conv.roles[0], user_prompt)
        conv.append_message(conv.roles[1], None)
        full_prompt = conv.get_prompt()

        input_ids = tokenize_with_change(full_prompt, TOKENIZER).unsqueeze(0).to(DEVICE)
        attention_mask = input_ids.ne(TOKENIZER.pad_token_id).long()

        (
            _, new_attention_mask, _,
            new_input_embeds, _
        ) = prepare_inputs_with_change_tokens(
            MODEL,
            input_ids, attention_mask,
            past_key_values=None,
            labels=None,
            images=t2_tensor,
            change_tokens=change_tokens,
            change_token_mask=change_token_mask,
            use_boundary_tokens=True,
            tokenizer=TOKENIZER,
        )

        base_geochat = MODEL.base_model.model if hasattr(MODEL, "base_model") else MODEL
        llama_core = base_geochat.get_model() if hasattr(base_geochat, "get_model") else base_geochat.model
        embed_fn = llama_core.embed_tokens
        lm_head = base_geochat.lm_head

        curr_embeds = new_input_embeds
        curr_attn = new_attention_mask
        past_kv = None
        gen_ids = []

        for _ in range(24):
            out = llama_core(
                inputs_embeds=curr_embeds,
                attention_mask=curr_attn,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out.past_key_values
            logits = lm_head(out[0][:, -1, :])
            tok = logits.argmax(dim=-1).item()
            if tok in [TOKENIZER.eos_token_id, 2]:
                break
            gen_ids.append(tok)
            last_tok = torch.tensor([[tok]], device=DEVICE)
            curr_embeds = embed_fn(last_tok)
            curr_attn = torch.cat([curr_attn, torch.ones((1, 1), device=DEVICE, dtype=curr_attn.dtype)], dim=1)

    predicted_answer = TOKENIZER.decode(gen_ids, skip_special_tokens=True).strip()

    del t1_tensor, t2_tensor, change_out, change_tokens, change_token_mask
    del new_input_embeds, new_attention_mask, curr_embeds, curr_attn, past_kv, out
    gc.collect()
    torch.cuda.empty_cache()

    history = history or []
    if len(history) > 0 and isinstance(history[0], dict):
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": predicted_answer})
    else:
        history.append({"role": "user", "content": question}); history.append({"role": "assistant", "content": predicted_answer})

    return history, ""


def build_ui():
    import gradio as gr

    with gr.Blocks(title="SatQueryAI — Satellite Change Detection & VLM") as demo:
        gr.Markdown(
            """
            # 🛰️ SatQueryAI: Bi-Temporal Satellite Change Detection & Multimodal VLM
            Upload **Pre-Event (T1)** and **Post-Event (T2)** satellite scenes to locate changed regions and ask natural language reasoning questions.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Satellite Image Inputs")
                with gr.Row():
                    img_t1 = gr.Image(type="pil", label="Pre-Event Scene (T1 / Before)")
                    img_t2 = gr.Image(type="pil", label="Post-Event Scene (T2 / After)")

                gr.Examples(
                    examples=[
                        ["demo_samples/test_sceneA_before.png", "demo_samples/test_sceneA_after.png"],
                        ["demo_samples/test_sceneB_before.png", "demo_samples/test_sceneB_after.png"],
                        ["demo_samples/test_sceneC_before.png", "demo_samples/test_sceneC_after.png"],
                        ["demo_samples/scene1_before.png", "demo_samples/scene1_after.png"],
                        ["demo_samples/scene2_before.png", "demo_samples/scene2_after.png"],
                    ],
                    inputs=[img_t1, img_t2],
                    label="Click to load a sample satellite pair:",
                )

                btn_detect = gr.Button("🔍 Run Change Detection & Heatmap", variant="primary")
                status_text = gr.Textbox(label="Detection Status", interactive=False)
                heatmap_output = gr.Image(type="pil", label="Detected Change Heatmap Overlay")

            with gr.Column(scale=1):
                gr.Markdown("### 2. Multimodal Change Reasoning (VLM Chat)")
                chatbot = gr.Chatbot(label="SatQueryAI Conversation", height=450)
                question_input = gr.Textbox(
                    label="Ask a question about the changes:",
                    placeholder="e.g., What type of change is largest? Have areas of water increased?",
                )
                with gr.Row():
                    btn_ask = gr.Button("💬 Ask Model", variant="primary")
                    btn_clear = gr.Button("🗑️ Clear Chat")

                gr.Examples(
                    examples=[
                        ["What type of change is the largest in the post-change image?"],
                        ["Have the areas of water increased?"],
                        ["Have the areas of trees changed?"],
                        ["What is the change percentage of non-vegetated ground surface in the second image?"],
                        ["What is the smallest change in the post-change image?"],
                    ],
                    inputs=[question_input],
                )

        btn_detect.click(
            fn=generate_heatmap,
            inputs=[img_t1, img_t2],
            outputs=[heatmap_output, status_text],
        )

        btn_ask.click(
            fn=chat_vlm,
            inputs=[img_t1, img_t2, question_input, chatbot],
            outputs=[chatbot, question_input],
        )
        question_input.submit(
            fn=chat_vlm,
            inputs=[img_t1, img_t2, question_input, chatbot],
            outputs=[chatbot, question_input],
        )

        btn_clear.click(lambda: [], outputs=[chatbot])

    return demo


if __name__ == "__main__":
    import gradio as gr
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, show_error=True)
