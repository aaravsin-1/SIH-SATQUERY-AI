"""
Trains the FusionAdapter + LoRA-on-Qwen2.5-7B on BigEarthNet.txt.
Parallel to train_adapter_lora.py (GeoChat version).

Key improvements over the GeoChat training script:
  - Epoch-based training (trains full epochs, not a fixed step count)
  - Better LLM backbone (Qwen2.5-7B vs Vicuna-7B)
  - Proper chat-template formatting with label masking
  - Per-epoch checkpoint saving

Usage:
    python train_qwen.py --config configs/qwen_10k_v1.yaml
    python train_qwen.py --config configs/qwen_10k_v1.yaml --resume_from runs/qwen_v1/epoch1
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import Dataset as HFDataset
from torch.utils.data import DataLoader, WeightedRandomSampler

from data.bigearthnet_txt_dataset import BigEarthNetTxtDataset, collate_fn
from models.qwen_wrapper import (
    load_qwen_with_ssl4eo_vision,
    IMAGE_TOKEN_INDEX,
    tokenizer_image_token,
    format_training_example,
)
from models.multimodal_merge import merge_text_and_vision

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_labels(tokenizer, questions, answers, max_len):
    """Tokenize Qwen2.5 chat-formatted examples with label masking.

    Only the assistant's response is used for loss computation.
    Everything else (system prompt, user question, special tokens) is masked with -100.
    """
    input_ids_list, labels_list = [], []
    for question, answer in zip(questions, answers):
        prompt_prefix, full_text = format_training_example(question, answer)

        full_ids = tokenizer_image_token(full_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        full_ids = full_ids[:max_len]

        prompt_ids = tokenizer_image_token(prompt_prefix, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        prompt_len = min(prompt_ids.shape[0], max_len)

        labels = full_ids.clone()
        labels[:prompt_len] = -100  # mask prompt, only train on answer

        input_ids_list.append(full_ids)
        labels_list.append(labels)

    # Pad to uniform length (required by multimodal_merge)
    max_l = max(x.shape[0] for x in input_ids_list)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    padded_ids = torch.full((len(input_ids_list), max_l), pad_id, dtype=torch.long)
    padded_labels = torch.full((len(input_ids_list), max_l), -100, dtype=torch.long)
    attn_mask = torch.zeros((len(input_ids_list), max_l), dtype=torch.long)
    for i, (ids, lab) in enumerate(zip(input_ids_list, labels_list)):
        padded_ids[i, :ids.shape[0]] = ids
        padded_labels[i, :lab.shape[0]] = lab
        attn_mask[i, :ids.shape[0]] = 1

    return padded_ids, padded_labels, attn_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume_from", default=None,
                    help="Path to checkpoint dir (e.g. runs/qwen_v1/epoch1) to resume from")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # ── Dataset ─────────────────────────────────────────────────────────────
    logger.info("Loading matched index: %s", cfg["train_index_parquet"])
    df = pd.read_parquet(cfg["train_index_parquet"])
    hf_ds = HFDataset.from_pandas(df)

    ds = BigEarthNetTxtDataset(
        hf_dataset=hf_ds,
        s1_dir=cfg["s1_dir"],
        s2_dir=cfg["s2_dir"],
        norm_stats_path=cfg["norm_stats_path"],
        sar_already_db=cfg.get("sar_already_db", False),
        diverse_questions=cfg.get("diverse_questions", True),
    )

    # Class-balanced sampling
    use_balanced = cfg.get("class_balanced_sampling", False)
    if use_balanced and "category" in df.columns:
        class_counts = df["category"].value_counts()
        sample_weights = 1.0 / class_counts[df["category"]].values
        sample_weights = sample_weights / sample_weights.sum()
        sampler = WeightedRandomSampler(
            weights=sample_weights.tolist(),
            num_samples=len(ds),
            replacement=True,
        )
        loader = DataLoader(
            ds, batch_size=cfg.get("batch_size", 1),
            sampler=sampler,
            num_workers=cfg.get("num_workers", 0),
            collate_fn=collate_fn, drop_last=True,
        )
        logger.info("Using class-balanced sampling (%d classes)", len(class_counts))
    else:
        loader = DataLoader(
            ds, batch_size=cfg.get("batch_size", 1),
            shuffle=True,
            num_workers=cfg.get("num_workers", 0),
            collate_fn=collate_fn, drop_last=True,
        )

    logger.info("Training examples: %d | Steps per epoch: %d", len(ds), len(loader))

    # ── Model ───────────────────────────────────────────────────────────────
    model, tokenizer, dual_tower, fusion_adapter = load_qwen_with_ssl4eo_vision(
        decur_checkpoint_path=cfg["decur_checkpoint_path"],
        qwen_model=cfg.get("qwen_model", "Qwen/Qwen2.5-7B-Instruct"),
        lora_r=cfg.get("lora_r", 64),
        lora_alpha=cfg.get("lora_alpha", 16),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        modality_dropout_p=cfg.get("modality_dropout_p", 0.15),
        load_in_4bit=cfg.get("load_in_4bit", True),
        unfreeze_layer4=cfg.get("unfreeze_layer4", False),
        use_cross_attention=cfg.get("use_cross_attention", False),
    )
    device = next(model.parameters()).device
    model.train()
    dual_tower.to(device)
    fusion_adapter.to(device)
    fusion_adapter.train()

    # ── Optimizer ───────────────────────────────────────────────────────────
    lora_and_fusion = (
        [p for p in model.parameters() if p.requires_grad]
        + list(fusion_adapter.parameters())
    )
    tower_trainable = [p for p in dual_tower.parameters() if p.requires_grad]
    lr = cfg.get("lr", 2e-4)

    if tower_trainable:
        param_groups = [
            {"params": lora_and_fusion, "lr": lr},
            {"params": tower_trainable, "lr": lr * 0.1},
        ]
        logger.info("Tower layer4: %d params at lr=%.1e", len(tower_trainable), lr * 0.1)
    else:
        param_groups = [{"params": lora_and_fusion, "lr": lr}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    all_trainable = lora_and_fusion + tower_trainable

    # ── LR Schedule ─────────────────────────────────────────────────────────
    max_epochs = cfg.get("max_epochs", 3)
    grad_accum = cfg.get("grad_accum_steps", 8)
    steps_per_epoch = len(loader)
    total_forward_steps = steps_per_epoch * max_epochs
    total_optim_steps = total_forward_steps // grad_accum

    scheduler = None
    if cfg.get("cosine_lr", True):
        from transformers import get_cosine_schedule_with_warmup
        warmup = cfg.get("warmup_steps", 200)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup, num_training_steps=total_optim_steps,
        )
        logger.info("Cosine LR: %d warmup, %d total optim steps", warmup, total_optim_steps)

    # ── Training config ─────────────────────────────────────────────────────
    out_dir = Path(cfg.get("output_dir", "./runs/qwen_v1"))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_every_epochs = cfg.get("save_every_epochs", 1)
    log_every = cfg.get("log_every_steps", 10)
    max_seq_len = cfg.get("max_seq_len", 512)

    # ── Resume ──────────────────────────────────────────────────────────────
    start_epoch = 0
    global_step = 0
    if args.resume_from:
        resume_dir = Path(args.resume_from)
        dir_name = resume_dir.name
        if dir_name.startswith("epoch"):
            start_epoch = int(dir_name[5:])
            global_step = start_epoch * steps_per_epoch
            logger.info("Resuming from epoch %d (step %d)", start_epoch, global_step)

        fa_ckpt = resume_dir / "fusion_adapter.pt"
        if fa_ckpt.exists():
            fusion_adapter.load_state_dict(torch.load(str(fa_ckpt), map_location=device))
            logger.info("Loaded fusion adapter from %s", fa_ckpt)

        tl4_ckpt = resume_dir / "tower_layer4.pt"
        if tl4_ckpt.exists():
            layer4_state = torch.load(str(tl4_ckpt), map_location=device)
            for name, param in dual_tower.named_parameters():
                if name in layer4_state:
                    param.data.copy_(layer4_state[name])
            logger.info("Loaded tower layer4 from %s", tl4_ckpt)

        lora_dir = resume_dir / "lora_adapter"
        if lora_dir.exists():
            from peft import set_peft_model_state_dict
            import safetensors.torch
            lora_file = lora_dir / "adapter_model.safetensors"
            if lora_file.exists():
                lora_state = safetensors.torch.load_file(str(lora_file))
            else:
                lora_state = torch.load(str(lora_dir / "adapter_model.bin"), map_location=device)
            set_peft_model_state_dict(model, lora_state)
            logger.info("Loaded LoRA weights from %s", lora_dir)

        opt_ckpt = resume_dir / "optimizer.pt"
        if opt_ckpt.exists():
            optimizer.load_state_dict(torch.load(str(opt_ckpt), map_location=device))
        if scheduler is not None:
            sched_ckpt = resume_dir / "scheduler.pt"
            if sched_ckpt.exists():
                scheduler.load_state_dict(torch.load(str(sched_ckpt), map_location=device))

    # ── Training Loop ───────────────────────────────────────────────────────
    logger.info("="*60)
    logger.info("TRAINING: Qwen2.5-7B + DeCUR Fusion")
    logger.info("  Epochs: %d (starting from %d)", max_epochs, start_epoch)
    logger.info("  Steps/epoch: %d | Grad accum: %d", steps_per_epoch, grad_accum)
    logger.info("  Effective batch: %d | Total optim steps: %d",
                cfg.get("batch_size", 1) * grad_accum, total_optim_steps)
    logger.info("  Images: %d | Full epochs = %d × %d images",
                len(ds), max_epochs, len(ds))
    logger.info("="*60)

    t0 = time.time()
    tower_dtype = next(dual_tower.parameters()).dtype
    optimizer.zero_grad()
    best_epoch_loss = float("inf")

    for epoch in range(start_epoch, max_epochs):
        epoch_loss = 0.0
        epoch_steps = 0
        epoch_t0 = time.time()

        for step_in_epoch, batch in enumerate(loader):
            s1 = batch["sar"].to(device, dtype=tower_dtype)
            s2 = batch["optical"].to(device, dtype=tower_dtype)
            questions = batch["question"]
            answers = batch["answer"]

            input_ids, labels, attn_mask = build_labels(
                tokenizer, questions, answers, max_len=max_seq_len,
            )
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attn_mask = attn_mask.to(device)

            # Vision tokens from DeCUR towers
            tower_out = dual_tower(s1=s1, s2=s2)
            vision_tokens = fusion_adapter(
                s1_tower_out=tower_out["s1"], s2_tower_out=tower_out["s2"],
            )

            # Merge text + vision
            merged = merge_text_and_vision(
                model, input_ids, vision_tokens, IMAGE_TOKEN_INDEX,
                attention_mask=attn_mask, labels=labels,
            )

            # Forward + backward
            out = model(
                inputs_embeds=merged["inputs_embeds"],
                attention_mask=merged["attention_mask"],
                labels=merged["labels"],
            )
            loss = out.loss / grad_accum
            loss.backward()
            epoch_loss += out.loss.item()
            epoch_steps += 1
            global_step += 1

            # Optimizer step
            if global_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad()

            # Logging
            if step_in_epoch % log_every == 0:
                avg = epoch_loss / epoch_steps
                elapsed = time.time() - epoch_t0
                cur_lr = optimizer.param_groups[0]["lr"]
                steps_left = steps_per_epoch - step_in_epoch
                eta = (elapsed / max(epoch_steps, 1)) * steps_left
                logger.info(
                    "[Epoch %d/%d] Step %d/%d | Loss: %.4f | Avg: %.4f | "
                    "LR: %.2e | ETA: %.0fs",
                    epoch + 1, max_epochs, step_in_epoch + 1, steps_per_epoch,
                    out.loss.item(), avg, cur_lr, eta,
                )

        # ── End of epoch ────────────────────────────────────────────────────
        avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
        epoch_time = time.time() - epoch_t0
        total_elapsed = time.time() - t0

        logger.info("=" * 60)
        logger.info("Epoch %d/%d COMPLETE", epoch + 1, max_epochs)
        logger.info("  Avg Loss: %.4f (best: %.4f)", avg_epoch_loss, best_epoch_loss)
        logger.info("  Epoch time: %.1f min | Total: %.1f min",
                     epoch_time / 60, total_elapsed / 60)
        logger.info("=" * 60)

        if avg_epoch_loss < best_epoch_loss:
            best_epoch_loss = avg_epoch_loss

        # Save checkpoint
        if (epoch + 1) % save_every_epochs == 0 or epoch == max_epochs - 1:
            _save_checkpoint(model, fusion_adapter, dual_tower, optimizer, scheduler,
                             out_dir / f"epoch{epoch + 1}", cfg)

    # Save final
    _save_checkpoint(model, fusion_adapter, dual_tower, optimizer, scheduler,
                     out_dir / "final", cfg)
    logger.info("Training complete! Total time: %.1f min", (time.time() - t0) / 60)
    logger.info("Checkpoints in %s", out_dir)


def _save_checkpoint(model, fusion_adapter, dual_tower, optimizer, scheduler,
                     save_dir, cfg=None):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # LoRA adapter
    model.save_pretrained(str(save_dir / "lora_adapter"))

    # Fusion adapter
    torch.save(fusion_adapter.state_dict(), str(save_dir / "fusion_adapter.pt"))

    # Tower layer4 (if unfrozen)
    tower_trainable = {n: p.data for n, p in dual_tower.named_parameters() if p.requires_grad}
    if tower_trainable:
        torch.save(tower_trainable, str(save_dir / "tower_layer4.pt"))

    # Optimizer + scheduler for resume
    torch.save(optimizer.state_dict(), str(save_dir / "optimizer.pt"))
    if scheduler is not None:
        torch.save(scheduler.state_dict(), str(save_dir / "scheduler.pt"))

    # Save config for easy eval
    if cfg is not None:
        import json
        with open(save_dir / "training_config.json", "w") as f:
            json.dump(cfg, f, indent=2)

    logger.info("Checkpoint saved: %s", save_dir)


if __name__ == "__main__":
    main()
