"""
GeoChat Integration — inject change tokens into GeoChat's LLM.

This module extends GeoChat's prepare_inputs_labels_for_multimodal()
to support a second set of visual tokens: change tokens.

Token sequence layout (MODE B: bitemporal change understanding):

    [text_embeds] [image_tokens (1296)] [change_tokens (1-17)] [text_embeds]

The change tokens are placed AFTER the image tokens so the LLM sees:
    1. The T2 image (standard GeoChat visual understanding)
    2. The change context (what changed from T1 to T2)
    3. The text question

This preserves full backward compatibility:
    MODE A: no change tokens → standard GeoChat behavior (unchanged)
    MODE B: change tokens appended → bitemporal reasoning

IMPORTANT: We do NOT replace `<image>` handling. We ADD a new
`<change>` token placeholder that gets replaced with change tokens,
analogous to how `<image>` gets replaced with image tokens.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, List, Dict

from geochat.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX

# New special token index for change tokens
CHANGE_TOKEN_INDEX = -300
DEFAULT_CHANGE_TOKEN = "<change>"
DEFAULT_CHANGE_START_TOKEN = "<change_start>"
DEFAULT_CHANGE_END_TOKEN = "<change_end>"


def prepare_inputs_with_change_tokens(
    model,
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor,
    past_key_values,
    labels: Optional[torch.LongTensor],
    images: Optional[torch.FloatTensor],
    change_tokens: Optional[torch.FloatTensor] = None,
    change_token_mask: Optional[torch.Tensor] = None,
    use_boundary_tokens: bool = True,
    tokenizer=None,
):
    """
    Extended version of prepare_inputs_labels_for_multimodal that also
    handles change token injection.

    This function:
    1. Calls the original image token preparation
    2. Then injects change tokens at the <change> placeholder positions

    If change_tokens is None, behaves identically to original GeoChat (MODE A).

    Args:
        model: GeoChatLlamaForCausalLM instance
        input_ids: [B, L] token ids
        attention_mask: [B, L]
        past_key_values: cached KV (for generation)
        labels: [B, L] training labels
        images: [B, 3, H, W] or list of images
        change_tokens: [B, T, D] projected change tokens from BiTemporalChangeModule
        change_token_mask: [B, T] which change tokens are valid

    Returns:
        Same as prepare_inputs_labels_for_multimodal:
        (input_ids_or_None, attention_mask, past_key_values, inputs_embeds, labels)
    """
    if tokenizer is None:
        tokenizer = getattr(model, "tokenizer", None)

    # MODE A: No change tokens — fall through to standard GeoChat
    if change_tokens is None:
        return model.prepare_inputs_labels_for_multimodal(
            input_ids, attention_mask, past_key_values, labels, images
        )

    # MODE B: Has change tokens
    # First, handle image tokens with the standard method
    # We need to do this carefully — the standard method replaces IMAGE_TOKEN_INDEX
    # and returns inputs_embeds. We then need to insert change tokens.

    vision_tower = model.get_vision_tower()
    if vision_tower is None or images is None:
        return input_ids, attention_mask, past_key_values, None, labels

    # Encode images (standard GeoChat path)
    if type(images) is list or images.ndim == 5:
        concat_images = torch.cat([image for image in images], dim=0)
        image_features = model.encode_images(concat_images)
        split_sizes = [image.shape[0] for image in images]
        image_features = torch.split(image_features, split_sizes, dim=0)
        image_features = [x.flatten(0, 1) for x in image_features]
    else:
        image_features = model.encode_images(images)

    # Filter change tokens by mask (remove padding)
    B, T, D = change_tokens.shape
    valid_change_tokens = []
    for b in range(B):
        if change_token_mask is not None:
            valid = change_tokens[b][change_token_mask[b]]  # [T_valid, D]
        else:
            valid = change_tokens[b]
        valid_change_tokens.append(valid)

    # Now build the full embedding sequence
    new_input_embeds = []
    new_labels = [] if labels is not None else None
    cur_image_idx = 0

    for batch_idx, cur_input_ids in enumerate(input_ids):
        cur_change_tokens = valid_change_tokens[batch_idx]  # [T_b, D]

        # Check for IMAGE_TOKEN_INDEX and CHANGE_TOKEN_INDEX
        has_image = (cur_input_ids == IMAGE_TOKEN_INDEX).any()
        has_change = (cur_input_ids == CHANGE_TOKEN_INDEX).any()

        if not has_image and not has_change:
            # No multimodal tokens — plain text
            cur_input_embeds = model.get_model().embed_tokens(cur_input_ids)
            new_input_embeds.append(cur_input_embeds)
            if labels is not None:
                new_labels.append(labels[batch_idx])
            continue

        # Process token-by-token, replacing placeholders with embeddings
        cur_new_input_embeds = []
        cur_new_labels = []
        cur_labels = labels[batch_idx] if labels is not None else None

        # Split by special token positions
        remaining_ids = cur_input_ids
        remaining_labels = cur_labels

        while remaining_ids.numel() > 0:
            # Find next special token
            image_positions = (remaining_ids == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
            change_positions = (remaining_ids == CHANGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]

            next_image = image_positions[0].item() if len(image_positions) > 0 else float('inf')
            next_change = change_positions[0].item() if len(change_positions) > 0 else float('inf')

            if next_image == float('inf') and next_change == float('inf'):
                # No more special tokens — embed remaining text
                cur_new_input_embeds.append(
                    model.get_model().embed_tokens(remaining_ids)
                )
                if remaining_labels is not None:
                    cur_new_labels.append(remaining_labels)
                break

            if next_image <= next_change:
                # Image token comes first
                pos = next_image
                # Embed text before it
                if pos > 0:
                    cur_new_input_embeds.append(
                        model.get_model().embed_tokens(remaining_ids[:pos])
                    )
                    if remaining_labels is not None:
                        cur_new_labels.append(remaining_labels[:pos])

                # Insert image features
                cur_image_features = image_features[cur_image_idx]
                cur_new_input_embeds.append(cur_image_features)
                if remaining_labels is not None:
                    cur_new_labels.append(
                        torch.full(
                            (cur_image_features.shape[0],),
                            IGNORE_INDEX,
                            device=labels.device,
                            dtype=labels.dtype,
                        )
                    )
                cur_image_idx += 1

                remaining_ids = remaining_ids[pos + 1:]
                if remaining_labels is not None:
                    remaining_labels = remaining_labels[pos + 1:]

            else:
                # Change token comes first
                pos = next_change
                # Embed text before it
                if pos > 0:
                    cur_new_input_embeds.append(
                        model.get_model().embed_tokens(remaining_ids[:pos])
                    )
                    if remaining_labels is not None:
                        cur_new_labels.append(remaining_labels[:pos])

                # Insert change tokens (optionally framed by <change_start> and <change_end>)
                if use_boundary_tokens and tokenizer is not None:
                    start_id = tokenizer.convert_tokens_to_ids(DEFAULT_CHANGE_START_TOKEN)
                    end_id = tokenizer.convert_tokens_to_ids(DEFAULT_CHANGE_END_TOKEN)
                    unk_id = getattr(tokenizer, "unk_token_id", None)
                    if start_id is not None and end_id is not None and start_id != unk_id and end_id != unk_id:
                        get_model_fn = getattr(model, "get_model", lambda: model)
                        embed_fn = getattr(get_model_fn(), "embed_tokens")
                        start_embed = embed_fn(
                            torch.tensor([start_id], device=cur_change_tokens.device)
                        ).to(device=cur_change_tokens.device, dtype=cur_change_tokens.dtype)
                        end_embed = embed_fn(
                            torch.tensor([end_id], device=cur_change_tokens.device)
                        ).to(device=cur_change_tokens.device, dtype=cur_change_tokens.dtype)
                        cur_change_tokens = torch.cat([start_embed, cur_change_tokens, end_embed], dim=0)

                cur_new_input_embeds.append(cur_change_tokens)
                if remaining_labels is not None:
                    cur_new_labels.append(
                        torch.full(
                            (cur_change_tokens.shape[0],),
                            IGNORE_INDEX,
                            device=labels.device,
                            dtype=labels.dtype,
                        )
                    )

                remaining_ids = remaining_ids[pos + 1:]
                if remaining_labels is not None:
                    remaining_labels = remaining_labels[pos + 1:]

        cur_new_input_embeds = [x.to(device=model.device) for x in cur_new_input_embeds]
        cur_new_input_embeds = torch.cat(cur_new_input_embeds, dim=0)
        new_input_embeds.append(cur_new_input_embeds)

        if labels is not None:
            cur_new_labels = torch.cat(cur_new_labels, dim=0)
            new_labels.append(cur_new_labels)

    # Pad to same length
    if any(x.shape != new_input_embeds[0].shape for x in new_input_embeds):
        max_len = max(x.shape[0] for x in new_input_embeds)

        new_input_embeds_align = []
        for cur_new_embed in new_input_embeds:
            pad = torch.zeros(
                (max_len - cur_new_embed.shape[0], cur_new_embed.shape[1]),
                dtype=cur_new_embed.dtype,
                device=cur_new_embed.device,
            )
            cur_new_embed = torch.cat((cur_new_embed, pad), dim=0)
            new_input_embeds_align.append(cur_new_embed)
        new_input_embeds = torch.stack(new_input_embeds_align, dim=0)

        if labels is not None:
            new_labels_align = []
            _new_labels = new_labels
            for cur_new_label in new_labels:
                pad = torch.full(
                    (max_len - cur_new_label.shape[0],),
                    IGNORE_INDEX,
                    dtype=cur_new_label.dtype,
                    device=cur_new_label.device,
                )
                cur_new_label = torch.cat((cur_new_label, pad), dim=0)
                new_labels_align.append(cur_new_label)
            new_labels = torch.stack(new_labels_align, dim=0)

        if attention_mask is not None:
            new_attention_mask = []
            for cur_attention_mask, cur_new_labels_orig, cur_new_labels_aligned in zip(
                attention_mask, _new_labels, new_labels
            ):
                new_attn_mask_pad_left = torch.full(
                    (cur_new_labels_orig.shape[0] - labels.shape[1],),
                    True,
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                new_attn_mask_pad_right = torch.full(
                    (cur_new_labels_aligned.shape[0] - cur_new_labels_orig.shape[0],),
                    False,
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                cur_new_attention_mask = torch.cat(
                    (new_attn_mask_pad_left, cur_attention_mask, new_attn_mask_pad_right),
                    dim=0,
                )
                new_attention_mask.append(cur_new_attention_mask)
            attention_mask = torch.stack(new_attention_mask, dim=0)
    else:
        new_input_embeds = torch.stack(new_input_embeds, dim=0)
        if labels is not None:
            new_labels = torch.stack(new_labels, dim=0)

        if attention_mask is not None:
            new_attn_mask_pad_left = torch.full(
                (attention_mask.shape[0], new_input_embeds.shape[1] - input_ids.shape[1]),
                True,
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat((new_attn_mask_pad_left, attention_mask), dim=1)

    return None, attention_mask, past_key_values, new_input_embeds, new_labels


def register_change_tokens(tokenizer, model=None, use_boundary_tokens: bool = True):
    """
    Register <change> and optionally <change_start> and <change_end> special tokens in the tokenizer.

    If model is provided, resizes model embedding layer to match the new vocabulary size.

    Call once during model setup, analogous to how GeoChat registers
    <image>, <im_start>, <im_end>.
    """
    tokens_to_add = []
    if hasattr(tokenizer, "get_vocab"):
        vocab = tokenizer.get_vocab()
        if DEFAULT_CHANGE_TOKEN not in vocab:
            tokens_to_add.append(DEFAULT_CHANGE_TOKEN)
        if use_boundary_tokens:
            if DEFAULT_CHANGE_START_TOKEN not in vocab:
                tokens_to_add.append(DEFAULT_CHANGE_START_TOKEN)
            if DEFAULT_CHANGE_END_TOKEN not in vocab:
                tokens_to_add.append(DEFAULT_CHANGE_END_TOKEN)
    else:
        tokens_to_add = [DEFAULT_CHANGE_TOKEN]
        if use_boundary_tokens:
            tokens_to_add.extend([DEFAULT_CHANGE_START_TOKEN, DEFAULT_CHANGE_END_TOKEN])

    num_added = tokenizer.add_tokens(tokens_to_add, special_tokens=True) if tokens_to_add else 0
    if model is not None and num_added > 0:
        if hasattr(model, "resize_token_embeddings"):
            model.resize_token_embeddings(len(tokenizer))
            print(f"Added {num_added} change tokens to tokenizer; resized model embeddings to {len(tokenizer)}")
    return num_added
