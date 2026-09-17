# Bitemporal Change Detection Module for GeoChat

## Architecture

```
                         T1 (optical)              T2 (optical)
                          │                          │
                    ┌─────▼─────┐              ┌─────▼─────┐
                    │   CLIP    │              │   CLIP    │
                    │  ViT-L   │──(shared)────│  ViT-L   │
                    │  (frozen)│              │  (frozen)│
                    └─────┬─────┘              └─────┬─────┘
                          │                          │
                     F1 [B,1296,1024]           F2 [B,1296,1024]
                          │                          │
                          └──────────┬───────────────┘
                                     │
                              concat(F1, F2, |F1-F2|)
                              [B, 1296, 3072]
                                     │
                          ┌──────────▼──────────┐
                          │  Temporal Fusion     │
                          │  (MLP or Transformer)│
                          └──────────┬──────────┘
                                     │
                              [B, 1296, 512]
                                     │
                          ┌──────────▼──────────┐
                          │  Change Decoder      │
                          │  ├─ change_map [B,N,1]│
                          │  ├─ features [B,N,256]│
                          │  └─ (sem heads, opt) │
                          └──────────┬──────────┘
                                     │
                          ┌──────────▼──────────┐
                          │  Region Extractor    │
                          │  ├─ connected comp.  │
                          │  ├─ masked avg pool  │
                          │  └─ global summary   │
                          └──────────┬──────────┘
                                     │
                          ┌──────────▼──────────┐
                          │  Change Projector    │
                          │  Linear→GELU→Linear  │
                          │  256 → 1024 → 4096   │
                          └──────────┬──────────┘
                                     │
                          change_tokens [B, T, 4096]
                                     │
                          ┌──────────▼──────────┐
                          │   GeoChat LLM       │
                          │   (Vicuna-7B/13B)   │
                          │                     │
                          │   [img_tokens]      │
                          │   [change_tokens]   │
                          │   [text_tokens]     │
                          └─────────────────────┘
```

## Tensor Shapes at Every Stage

| Stage | Tensor | Shape |
|-------|--------|-------|
| Input | T1, T2 | `[B, 3, 504, 504]` |
| Encoder | F1, F2 | `[B, 1296, 1024]` |
| Fusion input | concat(F1,F2,\|F1-F2\|) | `[B, 1296, 3072]` |
| Fusion output | fused | `[B, 1296, 512]` |
| Decoder | change_logits | `[B, 1296, 1]` |
| Decoder | change_probs | `[B, 1296, 1]` |
| Decoder | change_features | `[B, 1296, 256]` |
| Regions | region_features | `[B, 16, 256]` |
| Regions | region_bboxes | `[B, 16, 4]` |
| Regions | global_feature | `[B, 1, 256]` |
| Projector | change_tokens | `[B, ≤17, 4096]` |

## Files

### New files
```
geochat/change_detection/
├── __init__.py              # Module exports
├── config.py                # ChangeDetectionConfig dataclass
├── encoder.py               # SharedChangeEncoder (wraps CLIP)
├── temporal_fusion.py       # TemporalFusionModule
├── change_decoder.py        # ChangeDecoder + SemanticChangeHead
├── region_extractor.py      # RegionExtractor
├── change_projector.py      # ChangeProjector (→ LLM dim)
├── cloud_mask.py            # CloudMaskHandler
├── losses.py                # FocalLoss, DiceLoss, ChangeLoss, SemanticChangeLoss
├── model.py                 # BiTemporalChangeModule (full pipeline)
├── geochat_integration.py   # Change token injection into GeoChat
├── dataset.py               # BiTemporalChangeDataset
├── registration.py          # RegistrationValidator
├── evaluation.py            # BinaryChangeMetrics, SemanticSegMetrics
├── visualize.py             # Heatmaps, overlays, region drawing
└── datasets/                # Dataset adapters
    ├── __init__.py
    ├── second.py            # SECOND dataset → JSON adapter
    └── cdvqa.py             # CDVQA annotations → conversation JSON

configs/
└── change_detection_example.json

inference_change.py          # Inference CLI
train_change.py              # Full 4-stage training pipeline
tests/test_change_detection.py  # 21 unit tests

docs/
└── CHANGE_DETECTION.md      # This file
```

### Modified files
None — the change module is entirely additive. GeoChat's existing files are untouched.

## Where Change Tokens Enter GeoChat

**Injection point:** `prepare_inputs_with_change_tokens()` in `geochat_integration.py`

This extends GeoChat's `prepare_inputs_labels_for_multimodal()` to handle a `<change>` placeholder token (CHANGE_TOKEN_INDEX = -300), analogous to how `<image>` (IMAGE_TOKEN_INDEX = -200) is replaced with visual tokens.

Token sequence in the LLM:
```
[text] [image_tokens × 1296] [change_tokens × 1-17] [text question] [answer]
```

Two modes:
- **MODE A**: No change tokens → standard GeoChat (backward compatible)
- **MODE B**: Change tokens appended → bitemporal reasoning

## Full Training Pipeline

### Step 0: Prepare datasets

```bash
# Prepare SECOND dataset (generates JSON + binary change masks)
python -m geochat.change_detection.datasets.second \
    --second_root /path/to/SECOND \
    --output_dir data/second_prepared \
    --val_ratio 0.1

# Prepare CDVQA dataset (generates conversation-format JSON)
python -m geochat.change_detection.datasets.cdvqa \
    --cdvqa_root /path/to/CDVQA \
    --second_root /path/to/SECOND \
    --output_dir data/cdvqa_prepared \
    --splits train val
```

### Stage 1: Binary Change Detection (SECOND)
```bash
python train_change.py \
    --data_path data/second_prepared/train.json \
    --val_data_path data/second_prepared/val.json \
    --image_folder /path/to/SECOND \
    --output_dir checkpoints/stage1 \
    --training_stage 1 \
    --epochs 50 --batch_size 4 --lr 1e-4 \
    --loss_type focal --focal_gamma 2.0 --bf16
```

### Stage 2: + Semantic Segmentation (SECOND)
```bash
python train_change.py \
    --data_path data/second_prepared/train.json \
    --val_data_path data/second_prepared/val.json \
    --image_folder /path/to/SECOND \
    --change_ckpt checkpoints/stage1/best.pth \
    --output_dir checkpoints/stage2 \
    --training_stage 2 \
    --epochs 30 --batch_size 4 --lr 5e-5 --bf16
```

### Stage 3: Change Token Alignment (CDVQA, frozen GeoChat)
```bash
python train_change.py \
    --data_path data/cdvqa_prepared/train_cdvqa.json \
    --val_data_path data/cdvqa_prepared/val_cdvqa.json \
    --image_folder /path/to/SECOND \
    --model_path /path/to/geochat-7b \
    --change_ckpt checkpoints/stage2/best.pth \
    --output_dir checkpoints/stage3 \
    --training_stage 3 \
    --epochs 10 --batch_size 2 --lr 2e-5 --grad_accum 4 --bf16
```

### Stage 4: LoRA Fine-tuning (CDVQA, LoRA on GeoChat LLM)
```bash
python train_change.py \
    --data_path data/cdvqa_prepared/train_cdvqa.json \
    --val_data_path data/cdvqa_prepared/val_cdvqa.json \
    --image_folder /path/to/SECOND \
    --model_path /path/to/geochat-7b \
    --change_ckpt checkpoints/stage3/best.pth \
    --output_dir checkpoints/stage4 \
    --training_stage 4 \
    --epochs 5 --batch_size 1 --lr 1e-5 --grad_accum 8 \
    --lora_r 16 --lora_alpha 32 --bf16
```

## Inference Command

```bash
python inference_change.py \
    --image_t1 path/to/t1.png \
    --image_t2 path/to/t2.png \
    --question "What changed between the two images?" \
    --model_path path/to/geochat \
    --change_ckpt checkpoints/stage1/best.pth \
    --output_dir outputs/ \
    --json_output
```

## Dataset Format

```json
[
    {
        "image_t1": "pair001/t1.png",
        "image_t2": "pair001/t2.png",
        "change_mask": "pair001/change.png",
        "semantic_t1": "pair001/sem_t1.png",
        "semantic_t2": "pair001/sem_t2.png",
        "cloud_mask_t1": "pair001/cloud_t1.png",
        "cloud_mask_t2": "pair001/cloud_t2.png",
        "conversations": [
            {"from": "human", "value": "<image>\n<change>\nWhat changed?"},
            {"from": "gpt", "value": "A new building appeared in the northeast."}
        ],
        "metadata": {"t1_date": "2019-03", "t2_date": "2023-03"}
    }
]
```

All fields except `image_t1` and `image_t2` are optional.

## Unit Test Command

```bash
python tests/test_change_detection.py
```

21 tests covering: config, temporal fusion (both types), validity masking,
change decoder, semantic heads, region extraction, projection, cloud masks,
losses (focal/dice/bce), full pipeline (inference + training + cloud masks),
checkpoint save/load, backward compatibility.

## Known Limitations

1. **MockVisionTower for testing**: Unit tests use a mock encoder that returns
   random features. Real evaluation requires the actual CLIP ViT-L model.

2. **Region extraction on patch grid**: Connected components operate on the
   36×36 patch grid, not full pixel resolution. Fine-grained boundaries
   are limited to ~14px precision.

3. **No subpixel registration**: The pipeline assumes nominally co-registered
   images. Subpixel misalignment will create false change detections at
   edges. The RegistrationValidator warns but does not correct.

4. **Stage 3/4 training**: Fully implemented in `train_change.py`.
   Stage 3 trains the change projector with frozen GeoChat (LM + CD loss).
   Stage 4 adds LoRA adapters on GeoChat's q_proj/v_proj (via peft).
   Requires: GeoChat checkpoint, CDVQA-format data, and a Stage 1/2 checkpoint.

5. **Cloud masking**: The pipeline supports external cloud masks but does
   not include a built-in cloud detector. Cloud masks must be provided
   in the dataset or generated by an external tool.

6. **Raw sigmoid outputs**: Change probabilities are raw sigmoid outputs,
   not calibrated. Do not interpret them as true probabilities.

## Recommended Next Experiments

1. **A → B → C → D ablation**: Compare raw RGB diff vs. feature diff vs.
   F1+F2 vs. F1+F2+|F1-F2| to demonstrate learned features outperform
   pixel differencing.

2. **Global vs. region tokens**: Compare one global change token vs.
   multiple region-level tokens to show spatial grounding helps.

3. **Semantic supervision**: Train Stage 2 on SECOND dataset with
   land-cover labels to see if semantic transitions improve VQA answers.

4. **CDVQA evaluation**: Evaluate on CDVQA's change-VQA questions to
   benchmark against baselines.

5. **Fusion type ablation**: Compare concat_conv vs. concat_transformer
   temporal fusion on accuracy vs. compute cost.
