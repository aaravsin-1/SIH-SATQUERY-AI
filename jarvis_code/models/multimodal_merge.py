"""
Replaces the vision_tower/mm_projector monkeypatch approach entirely.

Confirmed against GeoChat's real source (geochat/model/geochat_arch.py,
function prepare_inputs_labels_for_multimodal) that it does shape/type
checks on `images` (e.g. `images.ndim == 5`, list handling) BEFORE ever
calling the vision tower — so passing a dict `{"s1": ..., "s2": ...}`
through GeoChat's own `images=` argument crashes before reaching our shim.
The earlier VisionTowerShim design in geochat_wrapper.py was built from
documentation, not source, and this is exactly the kind of mismatch
scripts/smoke_test_geochat_shim.py existed to catch — it would have.

Fix: don't fight GeoChat's own multimodal merge code at all. Compute our
fused SSL4EO tokens ourselves, splice them into the text embeddings
ourselves at the position tokenizer_image_token() marks with
IMAGE_TOKEN_INDEX, and call the model with `inputs_embeds=` instead of
`input_ids=` + `images=` — bypassing prepare_inputs_labels_for_multimodal
entirely. `inputs_embeds` is a standard transformers CausalLM argument
(GeoChatLlamaForCausalLM subclasses LlamaForCausalLM), so this is
well-trodden ground rather than another guess about GeoChat-specific code.

Assumes (true under this project's default config, batch_size=1, and
generally true whenever every row in a batch has the same number of vision
tokens — which it does here since modality dropout in FusionAdapter draws
ONE decision per forward call, shared across the whole batch, not per-row):
every row has exactly one IMAGE_TOKEN_INDEX placeholder, and all rows
contribute the same number of vision tokens N. If you increase batch_size
AND want per-row-independent modality dropout, this needs generalizing
(currently it will raise if row lengths after merge don't match, rather than
silently misaligning — see the assert in merge_text_and_vision).
"""
from __future__ import annotations

import torch


def merge_text_and_vision(
    model,
    input_ids: torch.Tensor,      # [B, L], contains exactly one IMAGE_TOKEN_INDEX per row
    vision_tokens: torch.Tensor,  # [B, N, D]
    image_token_index: int,
    attention_mask: torch.Tensor | None = None,   # [B, L]
    labels: torch.Tensor | None = None,            # [B, L]
) -> dict:
    """Returns {"inputs_embeds": [B, L-1+N, D], "attention_mask": [...], "labels": [...] (if given)}."""
    embed_layer = model.get_input_embeddings()
    B, L = input_ids.shape
    N = vision_tokens.shape[1]

    merged_embeds, merged_masks, merged_labels = [], [], []
    for b in range(B):
        row_ids = input_ids[b]
        img_pos = (row_ids == image_token_index).nonzero(as_tuple=True)[0]
        if img_pos.numel() != 1:
            raise ValueError(
                f"row {b}: expected exactly one IMAGE_TOKEN_INDEX ({image_token_index}) "
                f"placeholder, found {img_pos.numel()}. Check the prompt was built with "
                f"tokenizer_image_token() and contains exactly one '<image>' tag."
            )
        pos = img_pos.item()
        pre_embeds = embed_layer(row_ids[:pos])
        post_embeds = embed_layer(row_ids[pos + 1:])
        row_vision = vision_tokens[b].to(pre_embeds.dtype)
        merged_embeds.append(torch.cat([pre_embeds, row_vision, post_embeds], dim=0))

        if attention_mask is not None:
            pre_m, post_m = attention_mask[b, :pos], attention_mask[b, pos + 1:]
            vision_m = torch.ones(N, dtype=attention_mask.dtype, device=attention_mask.device)
            merged_masks.append(torch.cat([pre_m, vision_m, post_m], dim=0))

        if labels is not None:
            pre_l, post_l = labels[b, :pos], labels[b, pos + 1:]
            vision_l = torch.full((N,), -100, dtype=labels.dtype, device=labels.device)
            merged_labels.append(torch.cat([pre_l, vision_l, post_l], dim=0))

    lengths = {e.shape[0] for e in merged_embeds}
    if len(lengths) != 1:
        raise ValueError(
            f"Rows produced different merged lengths {lengths} — this breaks the "
            f"same-N-per-batch assumption documented in this module's docstring. "
            f"Likely cause: modality dropout gave different N to different rows "
            f"(shouldn't happen with the current shared-per-call dropout draw) or "
            f"input_ids weren't uniformly padded before calling this. Pad "
            f"input_ids/attention_mask/labels to a common length BEFORE calling "
            f"merge_text_and_vision, not after."
        )

    out = {"inputs_embeds": torch.stack(merged_embeds, dim=0)}
    if attention_mask is not None:
        out["attention_mask"] = torch.stack(merged_masks, dim=0)
    if labels is not None:
        out["labels"] = torch.stack(merged_labels, dim=0)
    return out
