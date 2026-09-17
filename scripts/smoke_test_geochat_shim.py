"""
RUN THIS FIRST, before any real training. Validates the GeoChat integration
end-to-end with dummy data, so any mismatch between this codebase's
assumptions and GeoChat's real behavior shows up as one clear error here
instead of surfacing three hours into a training run.

Usage:
    python scripts/smoke_test_geochat_shim.py --decur_ckpt /path/to/rn50_ssl4eo-s12_joint_decur_ep100.pth

What it checks, in order:
  1. `geochat` package imports (GeoChatLlamaForCausalLM, tokenizer_image_token,
     IMAGE_TOKEN_INDEX) — confirmed against GeoChat's real source while
     building this, but your installed version/commit could still differ.
  2. Base model + LoRA + frozen SSL4EO towers + FusionAdapter construct
     without error.
  3. A dummy S1+S2 pair produces vision tokens of the expected shape
     [B, N, 4096].
  4. models.multimodal_merge.merge_text_and_vision correctly splices those
     tokens into a real prompt's text embeddings at the <image> placeholder,
     producing inputs_embeds of the expected merged length.
  5. A full forward pass via `model(inputs_embeds=...)` runs and produces
     logits of the expected shape — this is the step that would have caught
     the earlier vision_tower-monkeypatch design's crash (GeoChat's own
     prepare_inputs_labels_for_multimodal does shape/type checks on `images`
     before calling the vision tower; this script's approach bypasses that
     path entirely by never passing `images=` at all).

If step 1 fails: your `pip install -e .` likely wasn't run from inside the
cloned GeoChat directory (`cd GeoChat && pip install -e .`), or the geochat
package layout has changed upstream since this was built — check
`import geochat; print(geochat.__file__)` and the actual contents of
`geochat/model/__init__.py`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decur_ckpt", required=True)
    ap.add_argument("--geochat_repo", default="MBZUAI/geochat-7B")
    ap.add_argument("--load_in_4bit", action="store_true", default=True)
    ap.add_argument("--image_size", type=int, default=224)
    args = ap.parse_args()

    print("[1/5] Importing geochat package (GeoChatLlamaForCausalLM, mm_utils, constants)...")
    from geochat.model import GeoChatLlamaForCausalLM  # noqa: F401  (import-only check)
    from geochat.mm_utils import tokenizer_image_token
    from geochat.constants import IMAGE_TOKEN_INDEX as GEOCHAT_IMAGE_TOKEN_INDEX
    from models.geochat_wrapper import IMAGE_TOKEN_INDEX
    assert GEOCHAT_IMAGE_TOKEN_INDEX == IMAGE_TOKEN_INDEX, (
        f"geochat.constants.IMAGE_TOKEN_INDEX ({GEOCHAT_IMAGE_TOKEN_INDEX}) != "
        f"the value duplicated in models/geochat_wrapper.py ({IMAGE_TOKEN_INDEX}) "
        f"— update IMAGE_TOKEN_INDEX in geochat_wrapper.py to match."
    )
    print("    OK.")

    print("[2/5] Building base model + LoRA + frozen SSL4EO towers + FusionAdapter...")
    from models.geochat_wrapper import load_geochat_with_ssl4eo_vision

    model, tokenizer, dual_tower, fusion_adapter = load_geochat_with_ssl4eo_vision(
        decur_checkpoint_path=args.decur_ckpt,
        geochat_repo_or_path=args.geochat_repo,
        load_in_4bit=args.load_in_4bit,
    )
    device = next(model.parameters()).device
    dual_tower.to(device)
    fusion_adapter.to(device)
    print(f"    OK — model on {device}.")

    print("[3/5] Running dummy S1+S2 pair through frozen towers + fusion adapter...")
    # Use float32 to match the frozen tower weights (they are not quantized)
    tower_dtype = next(dual_tower.parameters()).dtype
    dummy_s1 = torch.randn(1, 2, args.image_size, args.image_size, device=device, dtype=tower_dtype)
    dummy_s2 = torch.rand(1, 13, args.image_size, args.image_size, device=device, dtype=tower_dtype)
    with torch.no_grad():
        tower_out = dual_tower(s1=dummy_s1, s2=dummy_s2)
        vision_tokens = fusion_adapter(s1_tower_out=tower_out["s1"], s2_tower_out=tower_out["s2"])
    expected_n = tower_out["s1"].spatial.shape[1] + tower_out["s2"].spatial.shape[1]
    assert vision_tokens.shape == (1, expected_n, 4096), (
        f"expected vision_tokens shape (1, {expected_n}, 4096), got {tuple(vision_tokens.shape)}"
    )
    print(f"    OK — vision_tokens shape {tuple(vision_tokens.shape)}.")

    print("[4/5] Splicing vision tokens into a real prompt via merge_text_and_vision...")
    from models.multimodal_merge import merge_text_and_vision

    prompt = "USER: <image>\nDescribe the land cover in this optical-SAR image pair. ASSISTANT:"
    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(device)
    n_placeholders = (input_ids[0] == IMAGE_TOKEN_INDEX).sum().item()
    assert n_placeholders == 1, (
        f"expected exactly 1 IMAGE_TOKEN_INDEX in the tokenized prompt, found "
        f"{n_placeholders} — tokenizer_image_token's behavior may differ from "
        f"assumed; inspect its output directly."
    )
    merged = merge_text_and_vision(model, input_ids, vision_tokens, IMAGE_TOKEN_INDEX)
    expected_len = input_ids.shape[1] - 1 + expected_n
    assert merged["inputs_embeds"].shape == (1, expected_len, 4096), (
        f"expected merged inputs_embeds shape (1, {expected_len}, 4096), got "
        f"{tuple(merged['inputs_embeds'].shape)}"
    )
    print(f"    OK — merged inputs_embeds shape {tuple(merged['inputs_embeds'].shape)}.")

    print("[5/5] Forward pass with inputs_embeds...")
    attn_mask = torch.ones(merged["inputs_embeds"].shape[:2], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(inputs_embeds=merged["inputs_embeds"], attention_mask=attn_mask)
    print(f"    OK — logits shape: {tuple(out.logits.shape)}")

    print("\nAll smoke checks passed. Safe to proceed to real training.")


if __name__ == "__main__":
    main()
