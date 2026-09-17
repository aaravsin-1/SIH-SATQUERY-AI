#!/bin/bash
# JarvisLabs setup — ONE command, ZERO debugging.
#
# Prerequisites (already done):
#   1. Upload jarvis_code.tar (includes code + balanced training data)
#   2. Upload bigearthnet_data.tar (from Google Drive) — S1+S2 patches
#
# Run: cd ~ && tar xf jarvis_code.tar && tar xf bigearthnet_data.tar && bash setup_jarvis.sh
#
# Then: python train_qwen.py --config configs/qwen_10k_v1.yaml

set -e

echo "=========================================="
echo "SatQuery AI — JarvisLabs Setup"
echo "=========================================="

# 1. Install Python dependencies
echo ""
echo "[1/4] Installing Python dependencies..."
pip install --quiet \
    'transformers>=4.45' \
    peft \
    accelerate \
    bitsandbytes \
    pandas \
    scipy \
    safetensors \
    pyyaml \
    rasterio

# 2. Download DeCUR checkpoint
echo ""
echo "[2/4] Downloading DeCUR checkpoint..."
mkdir -p checkpoints
if [ ! -f checkpoints/rn50_ssl4eo-s12_joint_decur_ep100.pth ]; then
    wget -q --show-progress -O checkpoints/rn50_ssl4eo-s12_joint_decur_ep100.pth \
        "https://huggingface.co/wangyi111/DeCUR/resolve/main/rn50_ssl4eo-s12_joint_decur_ep100.pth"
else
    echo "  Already exists, skipping."
fi

# 3. Pre-download Qwen2.5-7B-Instruct
echo ""
echo "[3/4] Pre-downloading Qwen2.5-7B-Instruct (~14.5GB)..."
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-7B-Instruct')
print('Qwen2.5-7B-Instruct downloaded!')
"

# 4. Verify everything
echo ""
echo "[4/4] Verifying setup..."
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
import transformers; print(f'Transformers: {transformers.__version__}')

from pathlib import Path
s1 = len(list(Path('real_data/BigEarthNet-S1').iterdir())) if Path('real_data/BigEarthNet-S1').exists() else 0
s2 = len(list(Path('real_data/BigEarthNet-S2').iterdir())) if Path('real_data/BigEarthNet-S2').exists() else 0
print(f'S1 patches: {s1} | S2 patches: {s2}')

import pandas as pd
train = pd.read_parquet('data_index/train_balanced.parquet')
val = pd.read_parquet('data_index/val_real.parquet')
print(f'Train: {len(train)} balanced | Val: {len(val)}')
print(f'Training classes: {train[\"category\"].nunique()}')
print(train['category'].value_counts().to_string())
"

echo ""
echo "=========================================="
echo "Setup complete! Run training:"
echo ""
echo "  python train_qwen.py --config configs/qwen_10k_v1.yaml"
echo ""
echo "After training, evaluate:"
echo "  python scripts/evaluate_qwen.py \\"
echo "      --config configs/qwen_10k_v1.yaml \\"
echo "      --val_index data_index/val_real.parquet \\"
echo "      --checkpoint runs/qwen_v1/epoch3"
echo ""
echo "Then DOWNLOAD checkpoints before stopping:"
echo "  tar czf checkpoint.tar.gz runs/qwen_v1/"
echo ""
echo "Baseline to beat: F1=0.546 (GeoChat v2)"
echo "=========================================="
