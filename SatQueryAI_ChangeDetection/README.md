# SatQuery AI — BiTemporal Change Detection Subsystem

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![SIH 2026](https://img.shields.io/badge/SIH%202026-PS26167-blue.svg)](https://sih.gov.in)

This module provides the core deep learning architecture, datasets, training pipeline, and inference scripts for **Bi-Temporal Satellite Change Detection** within the **SatQuery AI** system.

---

## 🔬 Architectural Overview

```text
  Image T1 (Before) ──┐
                      ▼
             ┌─────────────────┐
             │ Siamese Encoder │ (ResNet / CLIP Vision Backbone)
             └────────┬────────┘
                      │ Features F_t1
                      ▼
             ┌─────────────────┐
             │ Temporal Fusion │ (Difference Projection + Cross-Attention)
             └────────┬────────┘
                      ▲
                      │ Features F_t2
             ┌────────┴────────┐
             │ Siamese Encoder │ (Shared Weights)
             └─────────────────┘
                      ▲
  Image T2 (After) ───┘
                      │
                      ▼
         ┌────────────────────────┐
         │ Change Decoder Network │
         └───────────┬────────────┘
                     │
       ┌─────────────┴─────────────┐
       ▼                           ▼
┌──────────────┐          ┌───────────────────┐
│ Change Mask  │          │  VLM Change Token │
│ (Binary/LULC)│          │  (Natural Q&A)    │
└──────────────┘          └───────────────────┘
```

### Key Modules:
- **`geochat/change_detection/model.py`**: `BiTemporalChangeModule` orchestrating Siamese feature extraction and multi-scale temporal aggregation.
- **`geochat/change_detection/temporal_fusion.py`**: Temporal difference maps with cross-attention projection.
- **`geochat/change_detection/cloud_mask.py`**: Automated cloud and shadow screening to prevent false change alarms.
- **`geochat/change_detection/registration.py`**: Co-registration validation ensuring spatial alignment between pre and post acquisitions.
- **`geochat/change_detection/geochat_integration.py`**: Multimodal token injection for conversational reasoning on changes.

---

## 📦 Benchmark Datasets

1. **SECOND (Semantic Change Detection Dataset)**:
   - 4,662 pairs of aerial images ($512 \times 512$) annotated for 6 semantic land cover classes.
   - Used for Stage 1 (binary change) and Stage 2 (semantic change segmentation).
2. **CDVQA (Change Detection Visual Question Answering)**:
   - Pairs annotated with questions, answers, and change descriptions.
   - Used for Stage 3 (change token alignment) and Stage 4 (LoRA fine-tuning).

---

## ⚡ Inference Quick Start

Run change detection on any two satellite images (GeoTIFF or PNG):

```bash
python inference_change.py \
    --image_t1 path/to/t1_before.tif \
    --image_t2 path/to/t2_after.tif \
    --question "What changes occurred between these two acquisitions?" \
    --model_path /path/to/geochat_checkpoint \
    --change_ckpt checkpoints/stage4/best.pth
```

### Outputs:
- Natural-language change narrative.
- Quantitative metrics (built-up area increase %, vegetation decrease).
- Pixel-level change probability mask and side-by-side visual difference overlay.

---

## 🏋️‍♂️ Training Pipeline

For full step-by-step training instructions across all 4 stages, see **[`README_TRAINING.md`](./README_TRAINING.md)**.
