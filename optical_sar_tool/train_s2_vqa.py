"""
Train S2-only GeoChat LoRA for captioning/VQA/spatial reasoning (Branch 2).
Uses only optical (S2) patches — SAR is zeroed out through FusionAdapter.

Usage:
    python train_s2_vqa.py --config configs/s2_vqa.yaml
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data.bigearthnet_s2_vqa_dataset import BigEarthNetS2VQADataset
from models.geochat_wrapper import load_geochat_with_ssl4eo_vision, IMAGE_TOKEN_INDEX
from models.multimodal_merge import merge_text_and_vision

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def collate_fn(samples):
    """Collate list of dicts into batch dict."""
    optical = torch.stack([s["optical"] for s in samples])
    questions = [s["question"] for s in samples]
    answers = [s["answer"] for s in samples]
    task_types = [s["task_type"] for s in samples]
    # Build full text for training
    texts = [
        f"USER: <image>\n{q} ASSISTANT: {a}"
        for q, a in zip(questions, answers)
    ]
    return {
        "optical": optical,
        "text": texts,
        "questions": questions,
        "answers": answers,
        "task_types": task_types,
    }


def build_labels(tokenizer, texts, prompts, max_len):
    from geochat.mm_utils import tokenizer_image_token
    input_ids_list, labels_list = [], []
    for text, prompt in zip(texts, prompts):
        ids = tokenizer_image_token(text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        ids = ids[:max_len]
        prompt_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        prompt_len = min(prompt_ids.shape[0], max_len)
        labels = ids.clone()
        labels[:prompt_len] = -100
        input_ids_list.append(ids)
        labels_list.append(labels)
    max_l = max(x.shape[0] for x in input_ids_list)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    padded_ids = torch.full((len(input_ids_list), max_l), pad_id, dtype=torch.long)
    padded_labels = torch.full((len(input_ids_list), max_l), -100, dtype=torch.long)
    attn_mask = torch.zeros((len(input_ids_list), max_l), dtype=torch.long)
    for i, (ids, labels) in enumerate(zip(input_ids_list, labels_list)):
        padded_ids[i, :ids.shape[0]] = ids
        padded_labels[i, :labels.shape[0]] = labels
        attn_mask[i, :ids.shape[0]] = 1
    return padded_ids, padded_labels, attn_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/s2_vqa.yaml")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ds = BigEarthNetS2VQADataset(
        index_parquet=cfg["train_index_parquet"],
        s2_root=cfg.get("s2_dir", "real_data/BigEarthNet-S2"),
    )
    loader = DataLoader(
        ds,
        batch_size=cfg.get("batch_size", 1),
        shuffle=True,
        num_workers=cfg.get("num_workers", 2),
        collate_fn=collate_fn,
        drop_last=True,
    )
    logger.info("Training examples: %d", len(ds))

    # Load model — same DeCUR towers + FusionAdapter + GeoChat
    # modality_dropout_p=1.0 means S1 is ALWAYS dropped → S2-only training
    model, tokenizer, dual_tower, fusion_adapter = load_geochat_with_ssl4eo_vision(
        decur_checkpoint_path=cfg["decur_checkpoint_path"],
        geochat_repo_or_path=cfg.get("geochat_repo", "MBZUAI/geochat-7B"),
        lora_r=cfg.get("lora_r", 64),
        lora_alpha=cfg.get("lora_alpha", 16),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        modality_dropout_p=0.0,  # We handle S1 zeroing ourselves
        load_in_4bit=cfg.get("load_in_4bit", True),
        unfreeze_layer4=cfg.get("unfreeze_layer4", False),
        use_cross_attention=cfg.get("use_cross_attention", False),
    )
    device = next(model.parameters()).device
    model.gradient_checkpointing_enable()
    logger.info("Gradient checkpointing ENABLED — will save ~40-50GB VRAM")
    model.train()
    dual_tower.to(device)
    fusion_adapter.to(device)
    fusion_adapter.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad] + list(
        fusion_adapter.parameters()
    )
    tower_trainable = [p for p in dual_tower.parameters() if p.requires_grad]
    if tower_trainable:
        param_groups = [
            {"params": trainable_params, "lr": cfg.get("lr", 2e-4)},
            {"params": tower_trainable, "lr": cfg.get("lr", 2e-4) * 0.1},
        ]
        optimizer = torch.optim.AdamW(param_groups)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=cfg.get("lr", 2e-4))
    all_trainable = trainable_params + tower_trainable

    max_epochs = cfg.get("max_epochs", 3)
    save_every = cfg.get("save_every_steps", 500)
    grad_accum = cfg.get("grad_accum_steps", 4)
    out_dir = Path(cfg.get("output_dir", "./runs/s2_vqa"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cosine LR
    total_steps = max_epochs * (len(ds) // cfg.get("batch_size", 1))
    from transformers import get_cosine_schedule_with_warmup
    warmup_steps = cfg.get("warmup_steps", 100)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps // grad_accum,
    )

    step = 0
    t0 = time.time()
    optimizer.zero_grad()

    for epoch in range(max_epochs):
        logger.info("=== Epoch %d/%d ===", epoch + 1, max_epochs)
        for batch in loader:
            prompts = [t.split("ASSISTANT:")[0] + "ASSISTANT:" for t in batch["text"]]
            input_ids, labels, attn_mask = build_labels(
                tokenizer, batch["text"], prompts, max_len=cfg.get("max_seq_len", 512)
            )
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attn_mask = attn_mask.to(device)

            tower_dtype = next(dual_tower.parameters()).dtype
            s2 = batch["optical"].to(device, dtype=tower_dtype)
            # S1 = zeros (S2-only mode)
            B = s2.shape[0]
            s1_zeros = torch.zeros(B, 2, 120, 120, device=device, dtype=tower_dtype)

            tower_out = dual_tower(s1=s1_zeros, s2=s2)
            vision_tokens = fusion_adapter(
                s1_tower_out=tower_out["s1"], s2_tower_out=tower_out["s2"]
            )

            merged = merge_text_and_vision(
                model, input_ids, vision_tokens, IMAGE_TOKEN_INDEX,
                attention_mask=attn_mask, labels=labels,
            )
            out = model(
                inputs_embeds=merged["inputs_embeds"],
                attention_mask=merged["attention_mask"],
                labels=merged["labels"],
            )
            loss = out.loss / grad_accum
            loss.backward()

            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % cfg.get("log_every_steps", 20) == 0:
                elapsed = time.time() - t0
                lr_now = optimizer.param_groups[0]["lr"]
                logger.info(
                    "epoch %d  step %d  loss=%.4f  lr=%.2e  elapsed=%.1fs",
                    epoch + 1, step, out.loss.item(), lr_now, elapsed
                )

            if step > 0 and step % save_every == 0:
                _save_checkpoint(model, fusion_adapter, dual_tower, optimizer,
                                 scheduler, out_dir, step)

            step += 1

    _save_checkpoint(model, fusion_adapter, dual_tower, optimizer,
                     scheduler, out_dir, step, final=True)
    logger.info("Training complete (%d steps). Checkpoints in %s", step, out_dir)


def _save_checkpoint(model, fusion_adapter, dual_tower, optimizer,
                     scheduler, out_dir, step, final=False):
    tag = "final" if final else f"step{step}"
    ckpt_dir = out_dir / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir / "lora_adapter")
    torch.save(fusion_adapter.state_dict(), ckpt_dir / "fusion_adapter.pt")
    tower_trainable = {n: p for n, p in dual_tower.named_parameters() if p.requires_grad}
    if tower_trainable:
        torch.save(tower_trainable, ckpt_dir / "tower_layer4.pt")
    torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    torch.save(scheduler.state_dict(), ckpt_dir / "scheduler.pt")
    logger.info("Saved checkpoint → %s", ckpt_dir)


if __name__ == "__main__":
    main()
