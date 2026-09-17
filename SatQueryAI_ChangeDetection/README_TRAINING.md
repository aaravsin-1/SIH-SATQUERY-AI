# SatQueryAI - Bitemporal Change Detection Training

## Quick Start (One Command)

```bash
python setup_and_train.py
```

This will:
1. Install Python dependencies
2. Download SECOND dataset (~2.3 GB) from Google Drive
3. Clone CDVQA dataset from GitHub
4. Generate change masks and prepare data
5. Start Stage 1 training (binary change detection)

## Requirements

- **Python** 3.10+
- **GPU**: NVIDIA with >= 6 GB VRAM (8+ recommended)
- **Disk**: ~5 GB for datasets
- **OS**: Windows (WinRAR or 7-Zip needed) or Linux
- **Internet**: For initial dataset downloads

## Training Pipeline

| Stage | Task | Dataset | Epochs | ~Time (RTX 4070) |
|-------|------|---------|--------|------------------|
| 1 | Binary change detection | SECOND | 50 | ~6 hours |
| 2 | + Semantic segmentation | SECOND | 30 | ~4 hours |
| 3 | Change token alignment | CDVQA | 10 | ~3 hours |
| 4 | LoRA fine-tuning | CDVQA | 5 | ~2 hours |

### Run specific stages:

```bash
# Stage 1 only (default)
python setup_and_train.py

# Stages 1 and 2
python setup_and_train.py --stage 1 2

# Stage 3 (needs GeoChat-7B weights)
python setup_and_train.py --stage 3 --model-path /path/to/geochat-7b

# Stage 4 (needs GeoChat-7B weights)
python setup_and_train.py --stage 4 --model-path /path/to/geochat-7b
```

### Options:

```
--skip-download     Skip dataset downloads (if you already have them)
--skip-install      Skip pip install
--prep-only         Only prepare data, don't train
--device cuda:1     Use a specific GPU
--batch-size 2      Reduce batch size if OOM
--model-path PATH   Path to GeoChat-7B (required for Stage 3/4)
```

## Project Structure

```
SatQueryAI/
├── setup_and_train.py          # <-- Run this
├── train_change.py             # Training script (all 4 stages)
├── requirements_cd.txt         # Python dependencies
├── README_TRAINING.md          # This file
├── geochat/
│   └── change_detection/
│       ├── model.py            # BiTemporalChangeModule
│       ├── config.py           # ChangeDetectionConfig
│       ├── clip_loader.py      # Standalone CLIP ViT-L/14 loader
│       ├── dataset.py          # BiTemporalChangeDataset
│       ├── encoder.py          # SharedChangeEncoder
│       ├── temporal_fusion.py  # TemporalFusionModule
│       ├── change_decoder.py   # ChangeDecoder + SemanticChangeHead
│       ├── region_extractor.py # RegionExtractor
│       ├── change_projector.py # ChangeProjector (-> LLM tokens)
│       ├── losses.py           # FocalLoss, DiceLoss, etc.
│       ├── evaluation.py       # BinaryChangeMetrics
│       ├── cloud_mask.py       # CloudMaskHandler
│       ├── geochat_integration.py  # Change token injection
│       └── datasets/
│           ├── second.py       # SECOND dataset adapter
│           └── cdvqa.py        # CDVQA dataset adapter
├── configs/
│   └── change_detection_example.json
├── docs/
│   └── CHANGE_DETECTION.md     # Architecture documentation
├── data/                       # Created by setup_and_train.py
│   ├── second_prepared/
│   └── cdvqa_prepared/
└── checkpoints/                # Created during training
    ├── stage1/
    ├── stage2/
    ├── stage3/
    └── stage4/
```

## Architecture

CLIP ViT-L/14 (frozen) encodes both T1 and T2 images into 1296 patch features each.
Temporal fusion concatenates [F1, F2, |F1-F2|] preserving direction.
Change decoder predicts binary + semantic change per patch.
Region extractor groups changed patches into regions.
Change projector maps region features into GeoChat's LLM embedding space as "change tokens."

## Team

SatQueryAI - Smart India Hackathon
