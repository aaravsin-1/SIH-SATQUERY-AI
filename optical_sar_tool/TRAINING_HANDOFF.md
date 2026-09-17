# SatQuery AI — Training Handoff Guide

## What This Is
Optical-SAR satellite imagery analysis pipeline for SIH (PS26167).
Uses frozen SSL4EO-S12/DeCUR dual-tower ResNet-50 encoders → trainable FusionAdapter → LoRA-tuned GeoChat-7B VLM.

## Hardware Requirements
- **GPU**: NVIDIA with ≥8GB VRAM (RTX 3070/4070 or better). 12GB+ recommended for full v2 config with cross-attention.
- **RAM**: 32GB system RAM recommended
- **Disk**: ~50GB free (model weights + data + checkpoints)
- **OS**: Windows 10/11 or Linux. Tested on Windows 11 with RTX 4070 Laptop GPU.

---

## Quick Setup

### 1. Create Python environment
```bash
python -m venv geochat-env
# Windows:
.\geochat-env\Scripts\activate
# Linux:
source geochat-env/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate peft bitsandbytes safetensors
pip install datasets huggingface_hub rasterio scikit-learn pandas pyarrow
pip install pyyaml numpy
```

### 2. Install GeoChat
```bash
cd GeoChat
pip install -e .
cd ..
```

### 3. Download DeCUR checkpoint
Place `rn50_ssl4eo-s12_joint_decur_ep100.pth` in `./checkpoints/`.
Source: https://github.com/zhu-xlab/DeCUR (SSL4EO-S12 joint pretrained weights).

### 4. Download training data (if not already present)
```bash
python scripts/download_10k_patches.py --n_patches 10000
```
This downloads ~10K paired S1+S2 BigEarthNet patches from HuggingFace streaming.
Takes ~1-2 hours depending on connection. Creates:
- `real_data/BigEarthNet-S1/` (10,000 SAR patches)
- `real_data/BigEarthNet-S2/` (~9,700 optical patches)
- `data_index/train_real.parquet` (7,758 rows)
- `data_index/val_real.parquet` (1,940 rows)
- `configs/norm_stats_real.yaml`

---

## Training

### Option A: Fresh training (recommended for ≥12GB VRAM)
```bash
python train_adapter_lora.py --config configs/real_10k_v2.yaml
```
Full v2 config with all improvements including cross-attention. ~15 hours for 5000 steps.

### Option B: Fresh training (8GB VRAM — stable)
```bash
python train_adapter_lora.py --config configs/real_10k_v2_stable.yaml
```
Same as v2 but cross-attention disabled. Saves ~200MB VRAM. ~12 hours for 5000 steps.

### Option C: Resume from step 1000 checkpoint
```bash
python train_adapter_lora.py --config configs/real_10k_v2.yaml --resume_from runs/real_v2/step1000
```
Loads LoRA + FusionAdapter + tower layer4 weights from the existing checkpoint.
Optimizer/scheduler state wasn't saved in the first run, so LR restarts (acts as warm restart).

### What the v2 improvements are:
| Feature | Config key | What it does |
|---------|-----------|--------------|
| Class-balanced sampling | `class_balanced_sampling: true` | Oversamples rare land cover classes |
| Diverse questions | `diverse_questions: true` | 8 question phrasings to prevent prompt overfitting |
| Cosine LR + warmup | `cosine_lr: true`, `warmup_steps: 200` | Better LR schedule than constant |
| Unfreeze layer4 | `unfreeze_layer4: true` | Fine-tunes last ResNet block at 10x lower LR |
| Cross-attention | `use_cross_attention: true` | Bidirectional S1↔S2 attention before LLM |
| Repetition penalty | (hardcoded 1.2) | Prevents generation loops at inference |
| 10K data | 5x more data than v1 | Better coverage of land cover classes |

### Training progress to expect:
- Step 0: loss ~6.2
- Step 250: loss ~0.4
- Step 450: loss ~0.2 (already better than v1 final)
- Step 1000: loss ~0.21
- Checkpoints saved every 1000 steps to `output_dir/stepN/`

---

## Evaluation

```bash
python scripts/evaluate.py \
    --config configs/real_10k_v2.yaml \
    --val_index data_index/val_real.parquet \
    --lora_dir runs/real_v2/step1000/lora_adapter \
    --fusion_ckpt runs/real_v2/step1000/fusion_adapter.pt \
    --max_samples 200
```

For the stable config, point to `runs/real_v2_stable/` checkpoints instead.

Metrics reported: Micro/Macro F1, Precision, Recall, Exact Match, per-class breakdown.

**v1 baseline**: Micro F1 = 0.644 (1.8K data, 2000 steps, no v2 improvements)

---

## Inference (single image)

```python
from optical_sar_tool import optical_sar_analyze

result = optical_sar_analyze(
    s1_path="path/to/sar_image.tif",          # S1 GeoTIFF (VV+VH bands)
    s2_path="path/to/optical_image.tif",      # S2 GeoTIFF (12 bands)
    question="What land cover types are present?",
    lora_dir="runs/real_v2/step1000/lora_adapter",
    fusion_ckpt="runs/real_v2/step1000/fusion_adapter.pt",
    decur_ckpt="checkpoints/rn50_ssl4eo-s12_joint_decur_ep100.pth",
    use_cross_attention=True,                  # match training config
    tower_layer4_ckpt="runs/real_v2/step1000/tower_layer4.pt",
)
print(result)
```

---

## Project Structure

```
optical_sar_tool/
├── configs/
│   ├── real_10k_v2.yaml          # Full v2 config (needs ≥12GB VRAM)
│   ├── real_10k_v2_stable.yaml   # v2 without cross-attention (8GB OK)
│   ├── real_2k.yaml              # v1 config (old, 2K data)
│   ├── norm_stats_real.yaml      # SAR normalization stats
│   └── default.yaml / sample.yaml
├── data/
│   ├── bigearthnet_txt_dataset.py  # Dataset class with diverse questions
│   └── preprocessing.py            # SAR/optical preprocessing (dB, normalize)
├── models/
│   ├── geochat_wrapper.py    # GeoChat loading, LoRA injection, inference
│   ├── fusion_adapter.py     # FusionAdapter + CrossModalAttention
│   ├── ssl4eo_towers.py      # Frozen DeCUR dual-tower encoders
│   └── multimodal_merge.py   # Splice vision tokens into LLM embeddings
├── scripts/
│   ├── download_10k_patches.py   # Download BigEarthNet S1+S2 from HF
│   ├── evaluate.py               # Eval script (F1, per-class metrics)
│   ├── build_local_index.py      # Build train index from local patches
│   └── compute_norm_stats.py     # Compute SAR normalization stats
├── GeoChat/                      # GeoChat fork (pip install -e .)
├── train_adapter_lora.py         # Main training script
├── optical_sar_tool.py           # Inference entry point
├── data_index/                   # Train/val parquet indexes
├── real_data/                    # Downloaded S1+S2 patches
├── checkpoints/                  # DeCUR pretrained weights
└── runs/                         # Training checkpoints
    ├── real_v2/step1000/         # v2 checkpoint (usable now)
    └── real_2k/                  # v1 checkpoints
```

---

## Known Issues

1. **OOM with cross-attention on 8GB GPUs**: Use `real_10k_v2_stable.yaml` instead.
2. **Exit code 255**: Usually OOM or GPU timeout. Close other GPU-using apps, or use stable config.
3. **GeoChat UserWarnings about meta parameters**: Harmless, ignore them.
4. **Windows: num_workers > 0 may hang**: Keep `num_workers: 0` in config.

## What Still Needs Doing
- [ ] Complete 5000-step training (only step 1000 checkpoint exists)
- [ ] Evaluate final checkpoint
- [ ] Grounding support (`[grounding]`/`[refer]` prefixes — GeoChat supports natively)
- [ ] Integration with agent controller / output aggregator / Gradio GUI (teammates)
- [ ] Change detection tool
- [ ] Fusion synthesis tool
