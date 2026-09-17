"""
Training script for bitemporal change detection with GeoChat.

Full 4-stage training pipeline:
    Stage 1: Binary change detection (change module only, SECOND data)
    Stage 2: + Semantic segmentation + transition heads (SECOND labels)
    Stage 3: Change token alignment with frozen GeoChat (CDVQA data)
    Stage 4: LoRA fine-tuning of GeoChat's Vicuna LLM (CDVQA data)

Usage:
    # Stage 1: Binary change detection on SECOND
    python train_change.py \
        --data_path data/second_prepared/train.json \
        --val_data_path data/second_prepared/val.json \
        --image_folder /path/to/SECOND \
        --output_dir checkpoints/stage1 \
        --training_stage 1 \
        --epochs 50 --batch_size 4 --lr 1e-4

    # Stage 2: + Semantic heads
    python train_change.py \
        --data_path data/second_prepared/train.json \
        --val_data_path data/second_prepared/val.json \
        --image_folder /path/to/SECOND \
        --change_ckpt checkpoints/stage1/best.pth \
        --output_dir checkpoints/stage2 \
        --training_stage 2 \
        --epochs 30 --batch_size 4 --lr 5e-5

    # Stage 3: Change token alignment with frozen GeoChat
    python train_change.py \
        --data_path data/cdvqa_prepared/train_cdvqa.json \
        --val_data_path data/cdvqa_prepared/val_cdvqa.json \
        --image_folder /path/to/SECOND \
        --model_path /path/to/geochat-7b \
        --change_ckpt checkpoints/stage2/best.pth \
        --output_dir checkpoints/stage3 \
        --training_stage 3 \
        --epochs 10 --batch_size 2 --lr 2e-5 --grad_accum 4

    # Stage 4: LoRA fine-tuning
    python train_change.py \
        --data_path data/cdvqa_prepared/train_cdvqa.json \
        --val_data_path data/cdvqa_prepared/val_cdvqa.json \
        --image_folder /path/to/SECOND \
        --model_path /path/to/geochat-7b \
        --change_ckpt checkpoints/stage3/best.pth \
        --output_dir checkpoints/stage4 \
        --training_stage 4 \
        --epochs 5 --batch_size 1 --lr 1e-5 --grad_accum 8 \
        --lora_r 16 --lora_alpha 32
"""

import argparse
import dataclasses
import os
import sys
import json
import math
import time
from typing import Dict, Optional

import types as _types

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── Stub geochat top-level to avoid broken MPT import chain ─────────
# geochat/__init__.py imports geochat.model which imports MPT which
# imports transformers.models.bloom.modeling_bloom._expand_mask
# (removed in newer transformers). We stub the geochat package first
# so our change_detection subpackage can import cleanly.
# The real geochat model is loaded only in Stage 3/4 via load_pretrained_model().
if "geochat" not in sys.modules:
    _geochat = _types.ModuleType("geochat")
    _geochat.__path__ = [os.path.join(PROJECT_ROOT, "geochat")]
    _geochat.__package__ = "geochat"
    sys.modules["geochat"] = _geochat

    _constants = _types.ModuleType("geochat.constants")
    _constants.IGNORE_INDEX = -100
    _constants.IMAGE_TOKEN_INDEX = -200
    _constants.DEFAULT_IMAGE_TOKEN = "<image>"
    _constants.DEFAULT_IM_START_TOKEN = "<im_start>"
    _constants.DEFAULT_IM_END_TOKEN = "<im_end>"
    sys.modules["geochat.constants"] = _constants

    # mm_utils stub (only needed for tokenizer_image_token in dataset.py)
    _mm = _types.ModuleType("geochat.mm_utils")
    def _tokenizer_image_token(prompt, tokenizer, image_token_index=-200, return_tensors=None):
        """Tokenize prompt, replacing <image> with IMAGE_TOKEN_INDEX."""
        chunks = prompt.split("<image>")
        token_ids = []
        for i, chunk in enumerate(chunks):
            if chunk:
                ids = tokenizer.encode(chunk, add_special_tokens=(i == 0))
                token_ids.extend(ids)
            if i < len(chunks) - 1:
                token_ids.append(image_token_index)
        if return_tensors == "pt":
            return torch.tensor(token_ids, dtype=torch.long)
        return token_ids
    _mm.tokenizer_image_token = _tokenizer_image_token
    def _expand2square(pil_img, background_color):
        w, h = pil_img.size
        if w == h:
            return pil_img
        from PIL import Image
        size = max(w, h)
        new = Image.new(pil_img.mode, (size, size), background_color)
        new.paste(pil_img, ((size - w) // 2, (size - h) // 2))
        return new
    _mm.expand2square = _expand2square
    sys.modules["geochat.mm_utils"] = _mm

    # conversation stub (needed for Stage 3+ dataset tokenization)
    _conv_mod = _types.ModuleType("geochat.conversation")
    class _Conversation:
        sep = " "
        sep2 = "</s>"
        roles = ("USER", "ASSISTANT")
        def __init__(self):
            self.messages = []
        def copy(self):
            import copy; return copy.deepcopy(self)
        def append_message(self, role, msg):
            self.messages.append((role, msg))
        def get_prompt(self):
            ret = ""
            for role, msg in self.messages:
                ret += f"{role}: {msg}{self.sep}"
            return ret
    _conv_mod.conv_templates = {"vicuna_v1": _Conversation()}
    sys.modules["geochat.conversation"] = _conv_mod

from geochat.change_detection.config import ChangeDetectionConfig
from geochat.change_detection.model import BiTemporalChangeModule
from geochat.change_detection.dataset import BiTemporalChangeDataset, BiTemporalDataCollator
from geochat.change_detection.evaluation import BinaryChangeMetrics, evaluate_change_detection
from geochat.change_detection.geochat_integration import (
    prepare_inputs_with_change_tokens,
    register_change_tokens,
    CHANGE_TOKEN_INDEX,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train bitemporal change detection")
    # Data
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to training JSON (from SECOND or CDVQA adapter)")
    parser.add_argument("--val_data_path", type=str, default=None,
                        help="Path to validation JSON")
    parser.add_argument("--image_folder", type=str, required=True,
                        help="Root folder for images (SECOND dataset root)")
    # Model
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to GeoChat model (required for Stage 3+)")
    parser.add_argument("--model_base", type=str, default=None,
                        help="Base model name if using LoRA GeoChat")
    parser.add_argument("--change_ckpt", type=str, default=None,
                        help="Pretrained change module checkpoint (Stage 2+ loads Stage 1, etc.)")
    parser.add_argument("--output_dir", type=str, required=True)
    # Training
    parser.add_argument("--training_stage", type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05,
                        help="Fraction of total steps for linear warmup")
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    # Architecture
    parser.add_argument("--fusion_type", type=str, default="concat_conv",
                        choices=["concat_conv", "concat_transformer"])
    parser.add_argument("--fusion_dim", type=int, default=512)
    parser.add_argument("--change_dim", type=int, default=256)
    parser.add_argument("--loss_type", type=str, default="focal",
                        choices=["focal", "dice", "focal_dice", "bce"])
    parser.add_argument("--focal_alpha", type=float, default=0.25)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--lambda_change", type=float, default=1.0,
                        help="Weight for change detection loss in Stage 3/4")
    parser.add_argument("--lambda_lm", type=float, default=1.0,
                        help="Weight for language modeling loss in Stage 3/4")
    # LoRA (Stage 4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", nargs="+",
                        default=["q_proj", "v_proj"])
    # Device
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16")
    parser.add_argument("--fp16", action="store_true", help="Use float16")
    # Logging
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=5)
    parser.add_argument("--eval_interval", type=int, default=1,
                        help="Run validation every N epochs")
    return parser.parse_args()


def build_config(args) -> ChangeDetectionConfig:
    """Build configuration from CLI args."""
    config = ChangeDetectionConfig(
        training_stage=args.training_stage,
        fusion_type=args.fusion_type,
        fusion_hidden_dim=args.fusion_dim,
        change_feature_dim=args.change_dim,
        loss_type=args.loss_type,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        lambda_change=args.lambda_change,
        lambda_lm=args.lambda_lm,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_target_modules=args.lora_target_modules,
    )
    return config


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """Linear warmup then cosine decay."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def load_geochat_model(args):
    """
    Load GeoChat model for Stage 3/4.
    Returns (model, tokenizer, image_processor, vision_tower).
    """
    from geochat.model.builder import load_pretrained_model
    from geochat.change_detection.geochat_integration import register_change_tokens

    print(f"Loading GeoChat from {args.model_path}...")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=args.model_path,
        model_base=args.model_base,
        model_name="geochat",
    )

    # Register <change> token
    num_added = register_change_tokens(tokenizer)
    if num_added > 0:
        model.resize_token_embeddings(len(tokenizer))
        print(f"Added {num_added} change tokens to tokenizer (total: {len(tokenizer)})")

    vision_tower = model.get_vision_tower()
    if not vision_tower.is_loaded:
        vision_tower.load_model()

    return model, tokenizer, image_processor, vision_tower


def setup_lora(model, args):
    """
    Apply LoRA to GeoChat's LLM for Stage 4.
    Returns the peft-wrapped model.
    """
    from peft import LoraConfig, get_peft_model, TaskType

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules,
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


# ═══════════════════════════════════════════════════════════════════════
# Stage 1 & 2: Binary / Semantic Change Detection (no GeoChat needed)
# ═══════════════════════════════════════════════════════════════════════

def train_stage_1_2(args):
    """
    Train Stage 1 (binary CD) or Stage 2 (+ semantic heads).
    Uses only the change detection module with SECOND dataset.
    Does NOT require GeoChat — trains standalone on CLIP features.
    """
    stage = args.training_stage
    print(f"\n{'='*60}")
    print(f"  Stage {stage}: {'Binary Change Detection' if stage == 1 else 'Semantic Change Detection'}")
    print(f"{'='*60}\n")
    os.makedirs(args.output_dir, exist_ok=True)

    config = build_config(args)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ── Load CLIP vision tower (shared encoder) ─────────────────────
    print("Loading CLIP ViT-L/14 vision tower...")
    from geochat.change_detection.clip_loader import StandaloneCLIPVisionTower
    vision_tower = StandaloneCLIPVisionTower("openai/clip-vit-large-patch14")
    vision_tower.load_model()
    image_processor = vision_tower.image_processor

    # ── Build change module ─────────────────────────────────────────
    model = BiTemporalChangeModule(config, vision_tower)

    # Load previous stage checkpoint
    if args.change_ckpt and os.path.exists(args.change_ckpt):
        state = torch.load(args.change_ckpt, map_location="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded checkpoint from {args.change_ckpt}")
        if missing:
            print(f"  Missing keys: {len(missing)} (expected for new heads)")

    model = model.to(device)

    # ── Datasets ────────────────────────────────────────────────────
    # Create a minimal tokenizer placeholder (Stage 1/2 doesn't tokenize)
    class DummyTokenizer:
        pad_token_id = 0
    tokenizer = DummyTokenizer()

    train_dataset = BiTemporalChangeDataset(
        data_path=args.data_path,
        image_folder=args.image_folder,
        image_processor=image_processor,
        tokenizer=tokenizer,
        training_stage=stage,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=BiTemporalDataCollator(tokenizer),
        pin_memory=True,
        drop_last=True,
    )

    val_loader = None
    if args.val_data_path:
        val_dataset = BiTemporalChangeDataset(
            data_path=args.val_data_path,
            image_folder=args.image_folder,
            image_processor=image_processor,
            tokenizer=tokenizer,
            training_stage=stage,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=BiTemporalDataCollator(tokenizer),
            pin_memory=True,
        )

    # ── Optimizer ───────────────────────────────────────────────────
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_trainable = sum(p.numel() for p in trainable_params)
    print(f"Trainable parameters: {total_trainable:,}")

    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay,
    )

    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Mixed precision
    scaler = None
    autocast_dtype = torch.float32
    if args.bf16 and torch.cuda.is_bf16_supported():
        autocast_dtype = torch.bfloat16
    elif args.fp16:
        autocast_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda")

    # ── Training loop ───────────────────────────────────────────────
    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            image_t1 = batch["image_t1"].to(device)
            image_t2 = batch["image_t2"].to(device)

            # Targets
            change_targets = batch.get("change_targets")
            if change_targets is not None:
                change_targets = change_targets.to(device)

            semantic_targets = None
            if "semantic_targets" in batch:
                semantic_targets = {
                    k: v.to(device) for k, v in batch["semantic_targets"].items()
                }

            with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=(autocast_dtype != torch.float32)):
                outputs = model(
                    image_t1, image_t2,
                    change_targets=change_targets,
                    semantic_targets=semantic_targets,
                )
                loss = outputs["loss_total"] / args.grad_accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % args.grad_accum == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            epoch_loss += loss.item() * args.grad_accum
            num_batches += 1

            if (step + 1) % args.log_interval == 0:
                avg = epoch_loss / num_batches
                lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                print(
                    f"  [{epoch+1}/{args.epochs}] step {step+1}/{len(train_loader)} "
                    f"loss={avg:.4f} lr={lr:.2e} "
                    f"({elapsed:.0f}s)",
                    flush=True,
                )

        avg_loss = epoch_loss / max(num_batches, 1)
        print(f"  Epoch {epoch+1} avg_loss={avg_loss:.4f} ({time.time()-t0:.0f}s)", flush=True)

        # ── Validation ──────────────────────────────────────────────
        val_loss = float("inf")
        if val_loader is not None and (epoch + 1) % args.eval_interval == 0:
            val_loss = validate_stage_1_2(model, val_loader, device, autocast_dtype)
            print(f"  Val loss={val_loss:.4f}", flush=True)

        # ── Checkpoint ──────────────────────────────────────────────
        is_best = val_loss < best_val_loss if val_loader else avg_loss < best_val_loss
        save_change_checkpoint(
            model, optimizer, scheduler, epoch, global_step,
            args.output_dir, is_best=is_best,
        )
        if is_best:
            best_val_loss = val_loss if val_loader else avg_loss

    # Save config
    config_path = os.path.join(args.output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(dataclasses.asdict(config), f, indent=2)
    print(f"\nStage {stage} complete. Config: {config_path}")


@torch.no_grad()
def validate_stage_1_2(model, val_loader, device, autocast_dtype):
    """Run validation for Stage 1/2."""
    model.eval()
    metrics = BinaryChangeMetrics()
    total_loss = 0.0
    count = 0

    for batch in val_loader:
        image_t1 = batch["image_t1"].to(device)
        image_t2 = batch["image_t2"].to(device)
        change_targets = batch.get("change_targets")
        if change_targets is not None:
            change_targets = change_targets.to(device)

        with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=(autocast_dtype != torch.float32)):
            outputs = model(image_t1, image_t2, change_targets=change_targets)

        if "loss_total" in outputs:
            total_loss += outputs["loss_total"].item()
            count += 1

        if change_targets is not None:
            preds = (outputs["change_probs"] > 0.5).float()
            metrics.update(preds, change_targets)

    result = metrics.compute()
    if result:
        print(f"  Val metrics: F1={result.get('f1', 0):.4f} "
              f"IoU={result.get('iou', 0):.4f} "
              f"P={result.get('precision', 0):.4f} R={result.get('recall', 0):.4f}")

    model.train()
    return total_loss / max(count, 1)


def save_change_checkpoint(model, optimizer, scheduler, epoch, step, output_dir, is_best=False):
    """Save change module checkpoint (excludes frozen encoder weights)."""
    state = {
        k: v for k, v in model.state_dict().items()
        if not k.startswith("encoder.")
    }
    ckpt = {
        "model_state_dict": state,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "step": step,
    }
    # Always save latest
    torch.save(ckpt, os.path.join(output_dir, "latest.pth"))
    if is_best:
        torch.save(ckpt, os.path.join(output_dir, "best.pth"))
        print(f"  * New best checkpoint saved")


# ═══════════════════════════════════════════════════════════════════════
# Stage 3: Change Token Alignment (frozen GeoChat + trainable projector)
# ═══════════════════════════════════════════════════════════════════════

def train_stage_3(args):
    """
    Stage 3: Train the change projector to align change tokens with
    GeoChat's LLM embedding space. GeoChat is frozen; only the change
    module's projector (and optionally fusion/decoder) are trained.

    Loss = λ_change * L_change + λ_lm * L_lm

    The language modeling loss forces the projector to produce change tokens
    that, when injected into the LLM, help answer change-related questions.
    """
    print(f"\n{'='*60}")
    print(f"  Stage 3: Change Token Alignment (Frozen GeoChat)")
    print(f"{'='*60}\n")
    os.makedirs(args.output_dir, exist_ok=True)

    config = build_config(args)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ── Load GeoChat ────────────────────────────────────────────────
    if args.model_path is None:
        print("ERROR: --model_path is required for Stage 3")
        sys.exit(1)

    geochat_model, tokenizer, image_processor, vision_tower = load_geochat_model(args)
    geochat_model = geochat_model.to(device)

    # Freeze GeoChat entirely
    for param in geochat_model.parameters():
        param.requires_grad = False
    geochat_model.eval()
    print("GeoChat frozen.")

    # ── Build change module ─────────────────────────────────────────
    change_module = BiTemporalChangeModule(config, vision_tower)

    # Load Stage 1/2 checkpoint
    if args.change_ckpt and os.path.exists(args.change_ckpt):
        ckpt = torch.load(args.change_ckpt, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)
        missing, unexpected = change_module.load_state_dict(state, strict=False)
        print(f"Loaded change module from {args.change_ckpt}")
        print(f"  Missing: {len(missing)}, Unexpected: {len(unexpected)}")

    change_module = change_module.to(device)
    change_module.train()

    # In Stage 3, freeze the encoder and lower layers, train projector
    # The fusion and decoder are kept trainable for fine-tuning
    for param in change_module.encoder.parameters():
        param.requires_grad = False

    trainable_params = [p for p in change_module.parameters() if p.requires_grad]
    total_trainable = sum(p.numel() for p in trainable_params)
    print(f"Trainable change module params: {total_trainable:,}")

    # ── Datasets (CDVQA format with conversations) ──────────────────
    train_dataset = BiTemporalChangeDataset(
        data_path=args.data_path,
        image_folder=args.image_folder,
        image_processor=image_processor,
        tokenizer=tokenizer,
        training_stage=3,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=BiTemporalDataCollator(tokenizer),
        pin_memory=True,
        drop_last=True,
    )

    val_loader = None
    if args.val_data_path:
        val_dataset = BiTemporalChangeDataset(
            data_path=args.val_data_path,
            image_folder=args.image_folder,
            image_processor=image_processor,
            tokenizer=tokenizer,
            training_stage=3,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=BiTemporalDataCollator(tokenizer),
            pin_memory=True,
        )

    # ── Optimizer (only change module params) ───────────────────────
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay,
    )
    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Mixed precision
    autocast_dtype = torch.float32
    scaler = None
    if args.bf16 and torch.cuda.is_bf16_supported():
        autocast_dtype = torch.bfloat16
    elif args.fp16:
        autocast_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda")

    # ── Training loop ───────────────────────────────────────────────
    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(args.epochs):
        change_module.train()
        epoch_loss_lm = 0.0
        epoch_loss_cd = 0.0
        num_batches = 0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            # Move to device
            image_t1 = batch["image_t1"].to(device)
            image_t2 = batch["image_t2"].to(device)
            images = batch["images"].to(device)  # T2 for GeoChat visual path
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            change_targets = batch.get("change_targets")
            if change_targets is not None:
                change_targets = change_targets.to(device)

            with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=(autocast_dtype != torch.float32)):
                # 1. Run change module to get change tokens
                change_outputs = change_module(
                    image_t1, image_t2,
                    change_targets=change_targets,
                )
                change_tokens = change_outputs["change_tokens"]  # [B, T, 4096]
                change_token_mask = change_outputs["change_token_mask"]  # [B, T]

                # 2. Prepare inputs with both image and change tokens
                (
                    _, new_attention_mask, past_key_values,
                    new_input_embeds, new_labels
                ) = prepare_inputs_with_change_tokens(
                    geochat_model,
                    input_ids, attention_mask,
                    past_key_values=None,
                    labels=labels,
                    images=images,
                    change_tokens=change_tokens,
                    change_token_mask=change_token_mask,
                )

                # 3. Forward through frozen GeoChat LLM
                with torch.no_grad():
                    geochat_outputs = geochat_model.model(
                        input_ids=None,
                        attention_mask=new_attention_mask,
                        past_key_values=past_key_values,
                        inputs_embeds=new_input_embeds,
                    )
                    # We only need the hidden states to flow gradients
                    # through the change tokens

                # Actually, for Stage 3 we need gradients through the
                # change projector. The trick: the LLM is frozen but
                # the change_tokens carry gradients from the change module.
                # We need to compute the LM loss on the output logits.

                # Re-run with gradient tracking through change embeddings
                # by using the frozen model's weights but not detaching
                # the change token embeddings
                lm_outputs = geochat_model.model(
                    input_ids=None,
                    attention_mask=new_attention_mask,
                    past_key_values=None,
                    inputs_embeds=new_input_embeds,
                )
                hidden_states = lm_outputs[0]
                logits = geochat_model.lm_head(hidden_states)

                # Language modeling loss (on assistant tokens only)
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = new_labels[..., 1:].contiguous()
                loss_lm = nn.CrossEntropyLoss(ignore_index=-100)(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )

                # Change detection loss (if targets available)
                loss_cd = change_outputs.get("loss_total", torch.tensor(0.0, device=device))

                # Combined loss
                loss = (config.lambda_lm * loss_lm + config.lambda_change * loss_cd) / args.grad_accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % args.grad_accum == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            epoch_loss_lm += loss_lm.item()
            epoch_loss_cd += loss_cd.item()
            num_batches += 1

            if (step + 1) % args.log_interval == 0:
                avg_lm = epoch_loss_lm / num_batches
                avg_cd = epoch_loss_cd / num_batches
                lr = scheduler.get_last_lr()[0]
                print(
                    f"  [{epoch+1}/{args.epochs}] step {step+1}/{len(train_loader)} "
                    f"L_lm={avg_lm:.4f} L_cd={avg_cd:.4f} lr={lr:.2e}"
                )

        avg_lm = epoch_loss_lm / max(num_batches, 1)
        avg_cd = epoch_loss_cd / max(num_batches, 1)
        print(f"  Epoch {epoch+1} L_lm={avg_lm:.4f} L_cd={avg_cd:.4f} ({time.time()-t0:.0f}s)")

        # ── Validation ──────────────────────────────────────────────
        val_loss = float("inf")
        if val_loader and (epoch + 1) % args.eval_interval == 0:
            val_loss = validate_stage_3_4(
                geochat_model, change_module, val_loader, device,
                config, autocast_dtype,
            )

        # ── Checkpoint (save change module only) ────────────────────
        is_best = val_loss < best_val_loss
        save_change_checkpoint(
            change_module, optimizer, scheduler, epoch, global_step,
            args.output_dir, is_best=is_best,
        )
        if is_best:
            best_val_loss = val_loss

    config_path = os.path.join(args.output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(dataclasses.asdict(config), f, indent=2)
    print(f"\nStage 3 complete. Config: {config_path}")


# ═══════════════════════════════════════════════════════════════════════
# Stage 4: LoRA Fine-tuning (change module + LoRA on GeoChat LLM)
# ═══════════════════════════════════════════════════════════════════════

def train_stage_4(args):
    """
    Stage 4: Fine-tune GeoChat's LLM with LoRA alongside the change module.

    What's trainable:
        - Change module: fusion, decoder, region extractor, projector
        - GeoChat LLM: LoRA adapters on q_proj, v_proj
        - GeoChat's mm_projector (optionally)

    What's frozen:
        - CLIP encoder (always)
        - GeoChat LLM base weights (only LoRA adapters train)
    """
    print(f"\n{'='*60}")
    print(f"  Stage 4: LoRA Fine-tuning of GeoChat")
    print(f"{'='*60}\n")
    os.makedirs(args.output_dir, exist_ok=True)

    config = build_config(args)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ── Load GeoChat + apply LoRA ───────────────────────────────────
    if args.model_path is None:
        print("ERROR: --model_path is required for Stage 4")
        sys.exit(1)

    geochat_model, tokenizer, image_processor, vision_tower = load_geochat_model(args)

    # Freeze GeoChat base, then apply LoRA
    for param in geochat_model.parameters():
        param.requires_grad = False

    geochat_model = setup_lora(geochat_model, args)
    geochat_model = geochat_model.to(device)
    geochat_model.train()

    # Count LoRA params
    lora_params = sum(p.numel() for p in geochat_model.parameters() if p.requires_grad)
    print(f"LoRA trainable params: {lora_params:,}")

    # ── Build change module ─────────────────────────────────────────
    change_module = BiTemporalChangeModule(config, vision_tower)

    if args.change_ckpt and os.path.exists(args.change_ckpt):
        ckpt = torch.load(args.change_ckpt, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)
        change_module.load_state_dict(state, strict=False)
        print(f"Loaded change module from {args.change_ckpt}")

    change_module = change_module.to(device)
    change_module.train()

    # Freeze encoder
    for param in change_module.encoder.parameters():
        param.requires_grad = False

    change_trainable = [p for p in change_module.parameters() if p.requires_grad]
    change_param_count = sum(p.numel() for p in change_trainable)
    print(f"Change module trainable params: {change_param_count:,}")

    # ── Datasets ────────────────────────────────────────────────────
    train_dataset = BiTemporalChangeDataset(
        data_path=args.data_path,
        image_folder=args.image_folder,
        image_processor=image_processor,
        tokenizer=tokenizer,
        training_stage=4,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=BiTemporalDataCollator(tokenizer),
        pin_memory=True,
        drop_last=True,
    )

    val_loader = None
    if args.val_data_path:
        val_dataset = BiTemporalChangeDataset(
            data_path=args.val_data_path,
            image_folder=args.image_folder,
            image_processor=image_processor,
            tokenizer=tokenizer,
            training_stage=4,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=BiTemporalDataCollator(tokenizer),
            pin_memory=True,
        )

    # ── Optimizer (LoRA params + change module params) ──────────────
    geochat_trainable = [p for p in geochat_model.parameters() if p.requires_grad]
    all_trainable = change_trainable + geochat_trainable

    # Use different learning rates for LoRA vs change module
    param_groups = [
        {"params": change_trainable, "lr": args.lr, "name": "change_module"},
        {"params": geochat_trainable, "lr": args.lr * 0.5, "name": "lora"},
    ]
    optimizer = torch.optim.AdamW(
        param_groups, weight_decay=args.weight_decay,
    )
    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Mixed precision
    autocast_dtype = torch.float32
    scaler = None
    if args.bf16 and torch.cuda.is_bf16_supported():
        autocast_dtype = torch.bfloat16
    elif args.fp16:
        autocast_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda")

    # ── Training loop ───────────────────────────────────────────────
    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(args.epochs):
        change_module.train()
        geochat_model.train()
        epoch_loss_lm = 0.0
        epoch_loss_cd = 0.0
        num_batches = 0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            image_t1 = batch["image_t1"].to(device)
            image_t2 = batch["image_t2"].to(device)
            images = batch["images"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            change_targets = batch.get("change_targets")
            if change_targets is not None:
                change_targets = change_targets.to(device)

            with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=(autocast_dtype != torch.float32)):
                # 1. Change module forward
                change_outputs = change_module(
                    image_t1, image_t2,
                    change_targets=change_targets,
                )
                change_tokens = change_outputs["change_tokens"]
                change_token_mask = change_outputs["change_token_mask"]

                # 2. Prepare multimodal inputs
                (
                    _, new_attention_mask, past_key_values,
                    new_input_embeds, new_labels
                ) = prepare_inputs_with_change_tokens(
                    geochat_model,
                    input_ids, attention_mask,
                    past_key_values=None,
                    labels=labels,
                    images=images,
                    change_tokens=change_tokens,
                    change_token_mask=change_token_mask,
                )

                # 3. GeoChat forward (LoRA is trainable)
                lm_outputs = geochat_model.model(
                    input_ids=None,
                    attention_mask=new_attention_mask,
                    past_key_values=None,
                    inputs_embeds=new_input_embeds,
                )
                hidden_states = lm_outputs[0]
                logits = geochat_model.lm_head(hidden_states)

                # LM loss
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = new_labels[..., 1:].contiguous()
                loss_lm = nn.CrossEntropyLoss(ignore_index=-100)(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )

                # CD loss
                loss_cd = change_outputs.get("loss_total", torch.tensor(0.0, device=device))

                loss = (config.lambda_lm * loss_lm + config.lambda_change * loss_cd) / args.grad_accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % args.grad_accum == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(all_trainable, args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(all_trainable, args.max_grad_norm)
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            epoch_loss_lm += loss_lm.item()
            epoch_loss_cd += loss_cd.item()
            num_batches += 1

            if (step + 1) % args.log_interval == 0:
                avg_lm = epoch_loss_lm / num_batches
                avg_cd = epoch_loss_cd / num_batches
                lr = scheduler.get_last_lr()[0]
                print(
                    f"  [{epoch+1}/{args.epochs}] step {step+1}/{len(train_loader)} "
                    f"L_lm={avg_lm:.4f} L_cd={avg_cd:.4f} lr={lr:.2e}"
                )

        avg_lm = epoch_loss_lm / max(num_batches, 1)
        avg_cd = epoch_loss_cd / max(num_batches, 1)
        print(f"  Epoch {epoch+1} L_lm={avg_lm:.4f} L_cd={avg_cd:.4f} ({time.time()-t0:.0f}s)")

        # ── Validation ──────────────────────────────────────────────
        val_loss = float("inf")
        if val_loader and (epoch + 1) % args.eval_interval == 0:
            val_loss = validate_stage_3_4(
                geochat_model, change_module, val_loader, device,
                config, autocast_dtype,
            )

        # ── Checkpoint ──────────────────────────────────────────────
        is_best = val_loss < best_val_loss

        # Save change module
        save_change_checkpoint(
            change_module, optimizer, scheduler, epoch, global_step,
            args.output_dir, is_best=is_best,
        )

        # Save LoRA adapters
        lora_dir = os.path.join(args.output_dir, "lora_adapters")
        if is_best:
            geochat_model.save_pretrained(os.path.join(lora_dir, "best"))
            tokenizer.save_pretrained(os.path.join(lora_dir, "best"))
            print(f"  * Saved best LoRA adapters")
            best_val_loss = val_loss

        # Always save latest
        geochat_model.save_pretrained(os.path.join(lora_dir, "latest"))
        tokenizer.save_pretrained(os.path.join(lora_dir, "latest"))

    config_path = os.path.join(args.output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(dataclasses.asdict(config), f, indent=2)
    print(f"\nStage 4 complete. Config: {config_path}")
    print(f"LoRA adapters: {lora_dir}")


@torch.no_grad()
def validate_stage_3_4(geochat_model, change_module, val_loader, device,
                       config, autocast_dtype):
    """Validation for Stage 3/4 (LM loss + CD loss)."""
    change_module.eval()
    was_training = geochat_model.training
    geochat_model.eval()

    total_lm = 0.0
    total_cd = 0.0
    count = 0

    for batch in val_loader:
        image_t1 = batch["image_t1"].to(device)
        image_t2 = batch["image_t2"].to(device)
        images = batch["images"].to(device)
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        change_targets = batch.get("change_targets")
        if change_targets is not None:
            change_targets = change_targets.to(device)

        with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=(autocast_dtype != torch.float32)):
            change_outputs = change_module(
                image_t1, image_t2, change_targets=change_targets,
            )
            change_tokens = change_outputs["change_tokens"]
            change_token_mask = change_outputs["change_token_mask"]

            (
                _, new_attention_mask, past_key_values,
                new_input_embeds, new_labels
            ) = prepare_inputs_with_change_tokens(
                geochat_model,
                input_ids, attention_mask,
                past_key_values=None,
                labels=labels,
                images=images,
                change_tokens=change_tokens,
                change_token_mask=change_token_mask,
            )

            lm_outputs = geochat_model.model(
                input_ids=None,
                attention_mask=new_attention_mask,
                inputs_embeds=new_input_embeds,
            )
            logits = geochat_model.lm_head(lm_outputs[0])
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = new_labels[..., 1:].contiguous()
            loss_lm = nn.CrossEntropyLoss(ignore_index=-100)(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        total_lm += loss_lm.item()
        total_cd += change_outputs.get("loss_total", torch.tensor(0.0)).item()
        count += 1

    avg_lm = total_lm / max(count, 1)
    avg_cd = total_cd / max(count, 1)
    combined = config.lambda_lm * avg_lm + config.lambda_change * avg_cd
    print(f"  Val: L_lm={avg_lm:.4f} L_cd={avg_cd:.4f} combined={combined:.4f}")

    if was_training:
        geochat_model.train()

    return combined


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    print(f"\n{'#'*60}")
    print(f"  Bitemporal Change Detection Training — Stage {args.training_stage}")
    print(f"{'#'*60}")
    print(f"  Data:     {args.data_path}")
    print(f"  Output:   {args.output_dir}")
    print(f"  Device:   {args.device}")
    print(f"  Epochs:   {args.epochs}")
    print(f"  Batch:    {args.batch_size} (×{args.grad_accum} accum)")
    print(f"  LR:       {args.lr}")
    if args.model_path:
        print(f"  GeoChat:  {args.model_path}")
    if args.change_ckpt:
        print(f"  Change:   {args.change_ckpt}")
    print()

    if args.training_stage in [1, 2]:
        train_stage_1_2(args)
    elif args.training_stage == 3:
        train_stage_3(args)
    elif args.training_stage == 4:
        train_stage_4(args)


if __name__ == "__main__":
    main()
