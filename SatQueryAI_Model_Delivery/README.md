# SatQueryAI — Bi-Temporal Satellite Change Detection & Multimodal Reasoning (Stage 4)

[![Model Architecture](https://img.shields.io/badge/Architecture-GeoChat--7B%20%2B%20BiTemporalChangeModule-blue.svg)](#architecture)
[![Stage](https://img.shields.io/badge/Training-Stage%204%20LoRA%20Completed-brightgreen.svg)](#training-stages)
[![Benchmark Accuracy](https://img.shields.io/badge/Verification%20Score-100%25%20PASS-success.svg)](#benchmark-results)

**SatQueryAI** is an end-to-end multimodal satellite perception and reasoning framework. It combines a high-resolution bi-temporal vision backbone (`BiTemporalChangeModule` with multi-scale cross-attention difference modeling) with a fine-tuned vision-language model (`GeoChat-7B LoRA`) through learned `<change>` tokens and spatial change projections.

This package contains the fully trained **Stage 4 weights**, inference pipeline, CLI tools, automated verification suite, and test benchmark scenes ready for evaluation and pipeline onboarding.

---

## Key Capabilities

1. **Pixel-Level Bi-Temporal Change Detection**: Identifies exact spatial regions that have undergone change between two acquisition dates ($T_1$ and $T_2$) and produces high-resolution change confidence heatmaps.
2. **Multi-Class Semantic Transition Prior**: Recognizes 49 land-cover transition classes (e.g., bare soil $\to$ building, low vegetation $\to$ impervious surface, water $\to$ built-up).
3. **Conversational Earth Observation VLM**: Allows operators to query satellite imagery using natural language:
   - Binary confirmation: *"Have the areas of buildings changed?"* $\to$ `"yes"`
   - Class invariance / negative controls: *"Have the areas of water decreased?"* $\to$ `"no"`
   - Semantic attribution: *"What type of change is the largest in the post-change image?"* $\to$ `"buildings"`
   - Quantified change reasoning across land-use types.

---

## Package Directory Structure

```
SatQueryAI_Model_Delivery/
├── README.md                      # Comprehensive user & team lead guide
├── requirements.txt               # Exact Python package dependencies
├── test_prompts.json              # Curated test scenes, prompts & ground truths
├── TEST_PROMPTS.md                # Human-readable benchmark test matrix
│
├── checkpoints/
│   └── stage4/
│       ├── best.pth               # BiTemporalChangeModule + ChangeProjector weights (613 MB)
│       └── lora_best/             # GeoChat-7B LoRA adapter + tokenizer (542 MB)
│
├── demo_samples/                  # Curated bi-temporal satellite pairs (10 PNGs, 3.8 MB)
│   ├── test_sceneA_before.png / test_sceneA_after.png  (Urban housing)
│   ├── test_sceneB_before.png / test_sceneB_after.png  (Industrial facility)
│   ├── test_sceneC_before.png / test_sceneC_after.png  (Earthwork / land clearing)
│   ├── scene1_before.png / scene1_after.png            (Dense urban construction)
│   └── scene2_before.png / scene2_after.png            (Vegetation / road development)
│
├── infer_change.py                # Standalone CLI & Python API for downstream pipelines
├── verify_model.py                # 1-Click automated verification suite for team lead
├── app.py                         # Interactive Gradio Web UI
│
├── geochat/                       # Change detection model architecture & integration
│   └── change_detection/
└── GeoChat/                       # Base GeoChat architecture and utilities
    └── geochat/
```

---

## Hardware & Environment Requirements

- **GPU**: NVIDIA GPU with $\ge$ 6 GB VRAM (RTX 3060/4060, T4, A10, A100, etc.).
  - In 4-bit mode (`load_4bit=True`, default), inference uses **$\sim$4.5 GB VRAM**.
- **System Memory (RAM)**: $\ge$ 16 GB recommended.
- **Python**: 3.10 or 3.11.
- **CUDA**: 12.1+ (or 11.8+).

---

## Quickstart 1: Environment Setup

```bash
# 1. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Quickstart 2: Base Weights (GeoChat-7B)

The delivery bundle includes all trained **Stage 4 LoRA adapters** and **ChangeModule weights**. To keep the package lightweight ($\sim$1.1 GB instead of 15 GB), the 14 GB base GeoChat-7B model should reside in `checkpoints/geochat-7B`.

If your environment does not yet have the base weights:
```bash
# Clone base weights from Hugging Face:
git lfs install
git clone https://huggingface.co/MBZUAI/geochat-7B checkpoints/geochat-7B
```
*(Or point `--base_model` to your existing GeoChat-7B directory).*

---

## Quickstart 3: Automated Verification (For Team Lead)

Run the automated verification suite to validate model weights, GPU inference, and benchmark accuracy across 6 curated test scenes:

```bash
python verify_model.py
```

### Expected Output
```
=================================================================
                 VERIFICATION BENCHMARK SUMMARY                 
=================================================================
  Total Test Cases: 6
  Passed:           6 / 6 (100.0%)
  Heatmap Artifacts: demo_samples/verification_outputs/
-----------------------------------------------------------------
  🎉 VERIFICATION RESULT: MODEL READY FOR PIPELINE ONBOARDING!
=================================================================
```

---

## Quickstart 4: Downstream Pipeline Integration

### Option A: Python API (Direct Integration into Microservices)

Add SatQueryAI into any Python backend or inference pipeline in 5 lines of code:

```python
from infer_change import SatQueryAIPipeline

# Initialize pipeline (loads into ~4.5 GB VRAM in 4-bit)
pipeline = SatQueryAIPipeline(
    base_model_path="./checkpoints/geochat-7B",
    lora_path="./checkpoints/stage4/lora_best",
    change_ckpt_path="./checkpoints/stage4/best.pth",
    device="cuda",
    load_4bit=True
)

# Run bi-temporal query
result = pipeline.predict(
    image_t1="demo_samples/scene1_before.png",
    image_t2="demo_samples/scene1_after.png",
    prompt="What type of change is the largest in the post-change image?"
)

print("Predicted Answer:", result["answer"])          # -> "buildings"
print("Peak Confidence: ", result["peak_confidence"])   # -> 0.9882
print("Change Detected: ", result["change_detected"])   # -> True

# Save change overlay heatmap
result["heatmap_blended"].save("change_overlay.png")
```

### Option B: Command-Line Interface (CLI / Subprocess / Cron)

```bash
python infer_change.py \
    --t1 demo_samples/test_sceneA_before.png \
    --t2 demo_samples/test_sceneA_after.png \
    --prompt "Have the areas of buildings changed?" \
    --save_heatmap heatmap.png \
    --json_output
```

**JSON Output:**
```json
{
  "status": "success",
  "t1_image": "demo_samples/test_sceneA_before.png",
  "t2_image": "demo_samples/test_sceneA_after.png",
  "prompt": "Have the areas of buildings changed?",
  "answer": "yes",
  "peak_confidence": 0.9922,
  "change_detected": true,
  "heatmap_file": "/path/to/heatmap.png"
}
```

---

## Quickstart 5: Interactive Web UI (Gradio)

Launch the interactive web application for live visual inspection and multi-turn chat:

```bash
python app.py
```
Open **`http://localhost:7860`** in any web browser.
- Upload any pair of $T_1$ and $T_2$ images (or click pre-loaded demo buttons).
- Click **"Detect Changes & Generate Heatmap"** to inspect the blended Jet colormap overlay.
- Ask custom questions in the chat box.

---

## Benchmark Accuracy & Test Prompts

See [`TEST_PROMPTS.md`](./TEST_PROMPTS.md) and [`test_prompts.json`](./test_prompts.json) for the full benchmark matrix.

| Test Scene | Category | Prompt | Expected | Stage 4 Accuracy |
|---|---|---|---|---|
| **Scene A** | Urban Housing | *"Have the areas of buildings changed?"* | `yes` | **100% (Pass)** |
| **Scene A** | Invariance Control | *"Have the areas of water changed?"* | `no` | **100% (Pass)** |
| **Scene B** | Commercial Expansion | *"Are there changes in the areas of buildings?"* | `yes` | **100% (Pass)** |
| **Scene B** | Invariance Control | *"Have the areas of water decreased?"* | `no` | **100% (Pass)** |
| **Scene 1** | Dense Urban Development | *"What type of change is the largest in the post-change image?"* | `buildings` | **100% (Pass)** |
| **Scene C** | Land Disturbance | *"Did the area of tree change?"* | `yes` | **100% (Pass)** |

---

## Contact & Pipeline Integration Support

For questions regarding hyperparameter tuning, transition priors, or expanding the vocabulary of change tokens, refer to the code in `geochat/change_detection/` or contact the SatQueryAI core development team.
