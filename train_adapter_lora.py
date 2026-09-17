"""
Trains the FusionAdapter + LoRA-on-GeoChat's-LLM on BigEarthNet.txt rows
matched to your locally-downloaded S1+S2 imagery (see
scripts/build_local_index.py to build that matched index first).

Run scripts/smoke_test_geochat_shim.py successfully before this — this
script assumes that already passed and does not re-validate the GeoChat
integration assumptions.

Usage:
    python train_adapter_lora.py --config configs/default.yaml

Checkpointing: saves the LoRA adapter (via peft's save_pretrained) and the
FusionAdapter's state_dict separately every `save_every_steps` — both are
needed to reload the full fine-tuned tool later (see optical_sar_tool.py).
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
from models.geochat_wrapper import load_geochat_with_ssl4eo_vision, IMAGE_TOKEN_INDEX
from models.multimodal_merge import merge_text_and_vision

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_labels(tokenizer, texts: list[str], prompts: list[str], max_len: int):
    """
    Tokenizes each full "USER: <image>\\n{question} ASSISTANT: {answer}"
    string and masks the prompt portion (everything up to and including
    "ASSISTANT:") out of the loss with -100, so the model is only trained to
    predict the answer.

    Uses geochat.mm_utils.tokenizer_image_token (NOT plain tokenizer()) —
    it replaces the literal "<image>" tag with a single IMAGE_TOKEN_INDEX
    placeholder that models/multimodal_merge.py later expands into the
    fused vision tokens. Plain tokenizer() would just BPE-tokenize the
    literal string "<image>" as ordinary text, silently breaking the splice.
    This MUST stay consistent with how optical_sar_tool.py and
    scripts/smoke_test_geochat_shim.py build input_ids at inference time.

    NOTE: the prompt/answer split is found by tokenizing the prompt prefix
    separately and using its length as the mask boundary in the full
    sequence's tokenization — a simple, fairly robust approach, but not
    necessarily byte-identical to how GeoChat's own training script
    constructs labels (BPE can merge slightly differently right at a text
    boundary). If your fine-tuned model behaves oddly (e.g. tries to
    regenerate the question), compare against geochat/train/train.py's
    `preprocess` function and switch to matching its exact convention.
    """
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
    # Right-pad to a common length. IMPORTANT: this must produce a UNIFORM
    # length across the batch (it does, via pad_id fill) — multimodal_merge's
    # per-row splice relies on that; see its docstring.
    max_l = max(x.shape[0] for x in input_ids_list)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    padded_ids = torch.full((len(input_ids_list), max_l), pad_id, dtype=torch.long)
    padded_labels = torch.full((len(input_ids_list), max_l), -100, dtype=torch.long)
    attn_mask = torch.zeros((len(input_ids_list), max_l), dtype=torch.long)
    for i, (ids, labels) in enumerate(zip(input_ids_list, labels_list)):
        padded_ids[i, : ids.shape[0]] = ids
        padded_labels[i, : labels.shape[0]] = labels
        attn_mask[i, : ids.shape[0]] = 1
    return padded_ids, padded_labels, attn_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--resume_from", default=None,
                    help="Path to checkpoint dir (e.g. runs/real_v2/step1000) to resume from")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    logger.info("Loading matched index: %s", cfg["train_index_parquet"])
    df = pd.read_parquet(cfg["train_index_parquet"])
    hf_ds = HFDataset.from_pandas(df)

    ds = BigEarthNetTxtDataset(
        hf_dataset=hf_ds,
        s1_dir=cfg["s1_dir"],
        s2_dir=cfg["s2_dir"],
        norm_stats_path=cfg["norm_stats_path"],
        sar_already_db=cfg.get("sar_already_db", False),
        prompt_template=cfg.get("prompt_template", "USER: <image>\n{question} ASSISTANT: {answer}"),
        diverse_questions=cfg.get("diverse_questions", False),
    )

    # ── Class-balanced sampling ──────────────────────────────────────────
    # Oversamples rare classes (e.g. Inland wetlands, Marine waters) and
    # undersamples dominant ones (Pastures, Arable land). Weights are
    # inverse-frequency per category.
    use_balanced = cfg.get("class_balanced_sampling", False)
    if use_balanced and "category" in df.columns:
        class_counts = df["category"].value_counts()
        sample_weights = 1.0 / class_counts[df["category"]].values
        sample_weights = sample_weights / sample_weights.sum()  # normalize
        sampler = WeightedRandomSampler(
            weights=sample_weights.tolist(),
            num_samples=len(ds),
            replacement=True,
        )
        loader = DataLoader(
            ds,
            batch_size=cfg.get("batch_size", 1),
            sampler=sampler,
            num_workers=cfg.get("num_workers", 2),
            collate_fn=collate_fn,
            drop_last=True,
        )
        logger.info("Using class-balanced sampling (%d classes)", len(class_counts))
    else:
        loader = DataLoader(
            ds,
            batch_size=cfg.get("batch_size", 1),
            shuffle=True,
            num_workers=cfg.get("num_workers", 2),
            collate_fn=collate_fn,
            drop_last=True,
        )
    logger.info("Training examples available: %d", len(ds))

    model, tokenizer, dual_tower, fusion_adapter = load_geochat_with_ssl4eo_vision(
        decur_checkpoint_path=cfg["decur_checkpoint_path"],
        geochat_repo_or_path=cfg.get("geochat_repo", "MBZUAI/geochat-7B"),
        lora_r=cfg.get("lora_r", 64),
        lora_alpha=cfg.get("lora_alpha", 16),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        modality_dropout_p=cfg.get("modality_dropout_p", 0.15),
        load_in_4bit=cfg.get("load_in_4bit", True),
        unfreeze_layer4=cfg.get("unfreeze_layer4", False),
        use_cross_attention=cfg.get("use_cross_attention", False),
    )
    device = next(model.parameters()).device
    model.train()  # enables LoRA dropout etc.; the frozen SSL4EO towers stay
                    # in eval mode regardless via SSL4EODualTower's own
                    # train() override (see models/ssl4eo_towers.py)
    dual_tower.to(device)
    fusion_adapter.to(device)
    fusion_adapter.train()  # enables modality dropout — see fusion_adapter.py

    # ── Optimizer: include tower layer4 params when unfrozen ─────────────
    trainable_params = [p for p in model.parameters() if p.requires_grad] + list(
        fusion_adapter.parameters()
    )
    # Add unfrozen tower params (layer4) — use a lower LR for them to
    # avoid disrupting the pretrained representations too aggressively.
    tower_trainable = [p for p in dual_tower.parameters() if p.requires_grad]
    if tower_trainable:
        logger.info("Adding %d tower layer4 params to optimizer (lr=%.1e)",
                     len(tower_trainable), cfg.get("lr", 2e-4) * 0.1)
        param_groups = [
            {"params": trainable_params, "lr": cfg.get("lr", 2e-4)},
            {"params": tower_trainable, "lr": cfg.get("lr", 2e-4) * 0.1},
        ]
        optimizer = torch.optim.AdamW(param_groups)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=cfg.get("lr", 2e-4))
    # Merge for grad clipping
    all_trainable = trainable_params + tower_trainable

    max_steps = cfg.get("max_steps", 2000)
    save_every = cfg.get("save_every_steps", 500)
    grad_accum = cfg.get("grad_accum_steps", 4)
    out_dir = Path(cfg.get("output_dir", "./runs/adapter_lora"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Cosine LR scheduler ─────────────────────────────────────────────
    use_cosine_lr = cfg.get("cosine_lr", False)
    scheduler = None
    if use_cosine_lr:
        from transformers import get_cosine_schedule_with_warmup
        warmup_steps = cfg.get("warmup_steps", 100)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=max_steps // grad_accum,
        )
        logger.info("Using cosine LR schedule with %d warmup steps", warmup_steps)

    # ── Resume from checkpoint ───────────────────────────────────────────
    start_step = 0
    if args.resume_from:
        resume_dir = Path(args.resume_from)
        # Parse step number from dir name (e.g. "step1000" → 1000)
        dir_name = resume_dir.name
        if dir_name.startswith("step"):
            start_step = int(dir_name[4:])
            logger.info("Resuming from step %d (checkpoint: %s)", start_step, resume_dir)
        else:
            logger.warning("Could not parse step from dir name '%s', starting from 0", dir_name)

        # Load fusion adapter weights
        fa_ckpt = resume_dir / "fusion_adapter.pt"
        if fa_ckpt.exists():
            fusion_adapter.load_state_dict(torch.load(str(fa_ckpt), map_location=device))
            logger.info("Loaded fusion adapter from %s", fa_ckpt)

        # Load tower layer4 weights
        tl4_ckpt = resume_dir / "tower_layer4.pt"
        if tl4_ckpt.exists():
            dual_tower.load_state_dict(torch.load(str(tl4_ckpt), map_location=device), strict=False)
            logger.info("Loaded tower layer4 from %s", tl4_ckpt)

        # Load LoRA weights
        lora_dir = resume_dir / "lora_adapter"
        if lora_dir.exists():
            from peft import set_peft_model_state_dict
            import safetensors.torch
            lora_file = lora_dir / "adapter_model.safetensors"
            if lora_file.exists():
                lora_state = safetensors.torch.load_file(str(lora_file))
            else:
                lora_file = lora_dir / "adapter_model.bin"
                lora_state = torch.load(str(lora_file), map_location=device)
            set_peft_model_state_dict(model, lora_state)
            logger.info("Loaded LoRA weights from %s", lora_dir)

        # Load optimizer state if saved
        opt_ckpt = resume_dir / "optimizer.pt"
        if opt_ckpt.exists():
            optimizer.load_state_dict(torch.load(str(opt_ckpt), map_location=device))
            logger.info("Loaded optimizer state from %s", opt_ckpt)

        # Load scheduler state if saved
        if scheduler is not None:
            sched_ckpt = resume_dir / "scheduler.pt"
            if sched_ckpt.exists():
                scheduler.load_state_dict(torch.load(str(sched_ckpt), map_location=device))
                logger.info("Loaded scheduler state from %s", sched_ckpt)

    step = start_step
    t0 = time.time()
    optimizer.zero_grad()
    while step < max_steps:
        for batch in loader:
            if step >= max_steps:
                break
            prompts = [t.split("ASSISTANT:")[0] + "ASSISTANT:" for t in batch["text"]]
            input_ids, labels, attn_mask = build_labels(
                tokenizer, batch["text"], prompts, max_len=cfg.get("max_seq_len", 512)
            )
            input_ids, labels, attn_mask = (
                input_ids.to(device), labels.to(device), attn_mask.to(device)
            )
            tower_dtype = next(dual_tower.parameters()).dtype  # float32
            s1 = batch["sar"].to(device, dtype=tower_dtype)
            s2 = batch["optical"].to(device, dtype=tower_dtype)

            tower_out = dual_tower(s1=s1, s2=s2)
            vision_tokens = fusion_adapter(
                s1_tower_out=tower_out["s1"], s2_tower_out=tower_out["s2"]
            )  # [B, N, LLM_HIDDEN_DIM] — N varies with this step's modality-dropout draw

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
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad()

            if step % cfg.get("log_every_steps", 20) == 0:
                elapsed = time.time() - t0
                current_lr = optimizer.param_groups[0]["lr"]
                logger.info(
                    "step %d/%d  loss=%.4f  lr=%.2e  elapsed=%.1fs",
                    step, max_steps, out.loss.item(), current_lr, elapsed
                )

            if step > 0 and step % save_every == 0:
                _save_checkpoint(model, fusion_adapter, out_dir, step,
                                 dual_tower=dual_tower, optimizer=optimizer, scheduler=scheduler)

            step += 1

    _save_checkpoint(model, fusion_adapter, out_dir, step, final=True,
                     dual_tower=dual_tower, optimizer=optimizer, scheduler=scheduler)
    logger.info("Training complete. Checkpoints in %s", out_dir)


def _save_checkpoint(model, fusion_adapter, out_dir: Path, step: int,
                     final: bool = False, dual_tower=None,
                     optimizer=None, scheduler=None):
    tag = "final" if final else f"step{step}"
    ckpt_dir = out_dir / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir / "lora_adapter")
    torch.save(fusion_adapter.state_dict(), ckpt_dir / "fusion_adapter.pt")
    # Save tower layer4 weights when they were unfrozen and trained
    if dual_tower is not None:
        tower_trainable = {n: p for n, p in dual_tower.named_parameters() if p.requires_grad}
        if tower_trainable:
            torch.save(tower_trainable, ckpt_dir / "tower_layer4.pt")
            logger.info("Saved %d tower layer4 params", len(tower_trainable))
    # Save optimizer + scheduler for resume
    if optimizer is not None:
        torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    if scheduler is not None:
        torch.save(scheduler.state_dict(), ckpt_dir / "scheduler.pt")
    logger.info("Saved checkpoint: %s", ckpt_dir)


if __name__ == "__main__":
    main()
