# SatQuery AI — Multimodal Remote-Sensing Agent & Foundation Suite

[![SIH 2026](https://img.shields.io/badge/SIH%202026-Problem%20Statement%20PS26167-blue.svg)](https://sih.gov.in)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-brightgreen.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**SatQuery AI** is an autonomous multimodal vision-language intelligence system designed for comprehensive Earth Observation analysis. Built for **Smart India Hackathon 2026 (Problem Statement PS26167)**, SatQuery AI resolves complex queries across single-sensor optical imagery, all-weather **Optical + Synthetic Aperture Radar (SAR)** fusion, and multitemporal change detection through natural language.

Rather than relying on brittle, fixed-taxonomy classifiers, SatQuery AI pairs specialized deep-learning vision models with an agentic **LangGraph** controller capable of dynamic tool formulation, evidence verification, and multi-sensor spatial synthesis.

---

## 🏛️ System Architecture

```text
                               ┌─────────────────────────────────────────┐
                               │       USER / WEB CLIENT INTERFACE       │
                               │   (yay-what-s-happening / React UI)     │
                               └────────────────────┬────────────────────┘
                                                    │ Natural Language Query + GeoTIFFs/PNGs
                                                    ▼
                               ┌─────────────────────────────────────────┐
                               │           FASTAPI BACKEND HOST          │
                               │          (AGENTFORSIH Server)           │
                               └────────────────────┬────────────────────┘
                                                    │
                                                    ▼
                               ┌─────────────────────────────────────────┐
                               │       LANGGRAPH AGENT CONTROLLER        │
                               │        (agent/agent_router.py)          │
                               └────────────────────┬────────────────────┘
                                                    │
                         ┌──────────────────────────┴──────────────────────────┐
                         │   Dynamic Specialist Tool Calling Subprocess        │
                         ▼                                                     ▼
        ┌──────────────────────────────────┐                 ┌──────────────────────────────────┐
        │       MODEL 2: OPTICAL + SAR     │                 │   MODEL 3: BITEMPORAL CHANGE     │
        │    (optical_sar_tool / models)   │                 │   (SatQueryAI_ChangeDetection)   │
        ├──────────────────────────────────┤                 ├──────────────────────────────────┤
        │ • Frozen SSL4EO-S12 ResNet-50    │                 │ • Siamese ResNet / CLIP Backbone │
        │   Dual Towers (Sentinel 1 + 2)   │                 │ • Difference Attention Decoder   │
        │ • Cross-Modal Fusion Adapter     │                 │ • Cloud Masking & Registration   │
        │ • LoRA-adapted GeoChat-7B Head   │                 │ • Semantic Class Transition Map  │
        │ • Penetrates Dense Monsoon Deck  │                 │ • % Built-up & Land Change Score │
        └────────────────┬─────────────────┘                 └────────────────┬─────────────────┘
                         │                                                     │
                         └──────────────────────────┬──────────────────────────┘
                                                    │ Evidence-Grounded Outputs & GeoTIFF Overlays
                                                    ▼
                               ┌─────────────────────────────────────────┐
                               │           OUTPUT SYNTHESIZER            │
                               │  • Normalized Bounding Box Spatial Maps │
                               │  • Auditable Execution Traces & Metrics │
                               │  • Confidence Scores & Class Labels     │
                               └─────────────────────────────────────────┘
```

---

## 📂 Repository Layout & Submodules

The project is structured as a modular workspace tracking key subsystems as Git submodules:

| Directory | Submodule Remote | Description |
| :--- | :--- | :--- |
| **[`AGENTFORSIH/`](./AGENTFORSIH)** | [`aaravsin-1/AGENTFORSIH`](https://github.com/aaravsin-1/AGENTFORSIH) | **Core Agent & API Server**: LangGraph agent controller, FastAPI endpoints, CLI tool runner, and evaluation suites. |
| **[`yay-what-s-happening/`](./yay-what-s-happening)** | [`aaravsin-1/yay-what-s-happening`](https://github.com/aaravsin-1/yay-what-s-happening) | **Web Frontend**: Interactive satellite visualization canvas, dual optical-SAR viewer, bitemporal change slider, and chat console. |
| **[`GeoChat/`](./GeoChat)** | [`mbzuai-oryx/GeoChat`](https://github.com/mbzuai-oryx/GeoChat) | **VLM Foundation**: GeoChat-7B with custom adaptations for modern `transformers` and multimodal token injection. |
| **[`SatQueryAI_ChangeDetection/`](./SatQueryAI_ChangeDetection)** | Local / Core | **BiTemporal Change Detection**: 4-stage pipeline for urban growth, flood damage, and land-use transition analysis. |
| **[`optical_sar_tool/`](./optical_sar_tool)** | Local / Core | **Optical-SAR Fusion Engine**: Dual-tower SSL4EO-S12/DeCUR ResNet-50 feature extractors with cross-attention fusion adapter. |
| **[`FINAL_CASES/`](./FINAL_CASES)** | Benchmark Suite | **Ground Truth Showcase**: 100% verified out-of-sample test cases across India and Europe with 3-band GeoTIFFs and clear-day satellite ground truth. |
| **[`test1/`](./test1)** | [`aaravsin-1/sweet-sih-test`](https://github.com/aaravsin-1/sweet-sih-test) | Testing and integration sandbox. |

---

## 🚀 Getting Started

### 1. Prerequisites
- **Operating System**: Linux (Ubuntu 22.04+) or Windows 11
- **Python**: 3.10 or 3.11 (with CUDA 12.1+ toolkit)
- **Node.js**: v18+ (for frontend)
- **GPU**: NVIDIA RTX GPU with >= 8 GB VRAM (RTX 4080 / 4090 recommended for local VLM inference)

### 2. Clone Workspace with Submodules
```bash
git clone --recurse-submodules https://github.com/aaravsin-1/SIH-SATQUERY-AI.git
cd SIH-SATQUERY-AI
```

If you already cloned without submodules:
```bash
git submodule update --init --recursive
```

### 3. Backend Setup
```bash
# Create Python environment
python -m venv venv
# On Windows:
.\venv\Scripts\Activate.ps1
# On Linux:
source venv/bin/activate

# Install core dependencies
pip install -r requirements.txt
pip install -r AGENTFORSIH/requirements.txt
```

### 4. Launch the Backend Server
```bash
cd AGENTFORSIH
python run_server.py --port 8000
```

### 5. Launch the Web Frontend
```bash
cd yay-what-s-happening
npm install
npm run dev
```
Open `http://localhost:5173` (or the configured Vite port) to interact with SatQuery AI in the browser.

---

## 🛰️ Core Capabilities & Specialist Models

### 1. Optical-SAR Cross-Modal Fusion
- **Problem**: Optical satellites (Sentinel-2, Cartosat) cannot penetrate monsoonal cloud decks, fog, or smoke.
- **Solution**: Active C-band radar (Sentinel-1 SAR) emits microwave pulses that penetrate clouds unimpeded. SatQuery AI extracts dual-polarization (VV/VH) radar backscatter features via frozen SSL4EO-S12/DeCUR ResNet-50 towers and fuses them with optical tokens to reconstruct ground features under 100% cloud cover.
- **Interactive Verification**: See [`FINAL_CASES/01_OPTICAL_SAR_FUSION`](./FINAL_CASES/01_OPTICAL_SAR_FUSION) for 3-way comparisons (Cloudy vs. SAR vs. Sunny Ground Truth).

### 2. Bi-Temporal Change Detection
- **Architecture**: Siamese feature extraction + Difference Attention Projector trained across the SECOND and CDVQA benchmark datasets.
- **Capabilities**:
  - Class-invariant change boundary delineation.
  - Directional transition probability matrices (`SatQueryAI_Model_Delivery/data/second_prepared/transition_weights.pt`).
  - Automated quantitative built-up surface growth and flood damage area calculation.

### 3. Agentic LangGraph Reasoning
- Natural-language queries are decomposed into multi-step tool calls.
- Inspects CRS, spatial bounds, and sensor bands automatically.
- Generates transparent, auditable execution traces for mission-critical remote sensing operations.

---

## 🏆 Benchmark & Evaluation Suite (`FINAL_CASES`)

The repository includes a curated set of verified test cases in [`FINAL_CASES/`](./FINAL_CASES):
- **`01_OPTICAL_SAR_FUSION`**: Vasai Creek Mumbai, Wicklow Ireland, Brahmaputra Floodplain Assam, and Ponnani Estuary Kerala.
- **`TEST_01_road_vqa`**: Road classification, connectivity, and infrastructure verification on raw GeoTIFFs.
- **`TEST_06_bitemporal_change_detection`**: Pre/post satellite acquisition change mapping.
- **`TEST_07_cdvqa_class_invariance`**: Semantic invariance tests for construction and deforestation.

---

## 📜 Citation & Credits
- **GeoChat**: MBZUAI Oryx Lab ([arXiv:2311.15826](https://arxiv.org/abs/2311.15826))
- **SSL4EO-S12**: Technical University of Munich ([arXiv:2211.07044](https://arxiv.org/abs/2211.07044))
- **BigEarthNet**: BIFOLD / TU Berlin ([Zenodo:10891137](https://zenodo.org/records/10891137))
