# SatQuery AI — Official Evaluation & Judging Benchmark Specification

> **SIH 2026 Problem Statement ID**: `SIH26167`  
> **Title**: *SatQuery AI - An Interactive Vision-Language Assistant for Multimodal Remote Sensing Image Analysis through Text Queries*  
> **Sponsoring Organization**: **Indian Space Research Organisation (ISRO) — Space Applications Centre (SAC), Ahmedabad**  
> **Domain / Category**: Space Technology (Software Edition)  
> **System Architecture**: *Cross-Verifying Dual-Perception Agentic Architecture (CDPA)*

---

## 1. Executive Summary & Evaluation Overview

The final evaluation for **SIH26167** assesses an interactive, agentic vision-language system capable of ingesting multimodal satellite imagery (optical, multispectral, and synthetic aperture radar), dynamically executing specialized remote-sensing neural models, and synthesizing evidence-grounded intelligence dossiers in response to natural-language user queries.

### The Two Testing Pillars

Evaluation is conducted across two complementary data streams:
1. **Prescribed Public Benchmark Test Subsets**: Standardized academic benchmark splits evaluating open-domain visual question answering, dense captioning, spatial region grounding, and bi-temporal change detection.
2. **Proprietary ISRO/SAC Evaluation Dataset**: A blinded operational dataset consisting of pre-georeferenced and co-registered **Cartosat-2S** (optical) and **RISAT** (SAR) image pairs with withheld ground-truth annotations.

```
+--------------------------------------------------------------------------------------------------+
|                                    ISRO/SAC EVALUATION HARNESS                                   |
+-------------------------------------------------+------------------------------------------------+
|          PILLAR 1: PUBLIC BENCHMARKS            |        PILLAR 2: BLIND ISRO/SAC DATASET        |
|  * VRSBench (VQA, Captioning, Grounding)        |  * Cartosat-2S Optical (~0.65m Pan-Sharpened)  |
|  * RSVQA (HR/LR Quantities, Presence, LULC)     |  * RISAT SAR (C-band Microwave Backscatter)    |
|  * CDVQA (Change VQA & Spatial Masks)           |  * Co-Registered Multi-Sensor & Multi-Epoch    |
|  * Standard Public Splits                       |  * Withheld Reference Ground Truth Annotations |
+-------------------------------------------------+------------------------------------------------+
                                                  |
                                                  v
+--------------------------------------------------------------------------------------------------+
|                                  AUDITABLE CRITERIA ASSESSMENT                                   |
|   1. Spatial Grounding (IoU@0.5)               4. Cross-Modal Optical+SAR Fusion (F1)            |
|   2. Multitemporal Change (mIoU, F1, OA)       5. Agentic Orchestration & Trace Compliance       |
|   3. VQA & Captioning Factuality (OA, CIDEr)   6. System UI & Zero-Hallucination Assurance      |
+--------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+--------------------------------------------------------------------------------------------------+
|                              MIN-MAX NORMALIZATION & COMPOSITE SCORE                             |
|              Final Score = Sum( w_k * [ S_{i,k} - min(S_k) ] / [ max(S_k) - min(S_k) ] )        |
+--------------------------------------------------------------------------------------------------+
```

### The "Observable Execution Trace" Mandate
In accordance with ISRO/SAC evaluation rules:
- **Internal Scratchpads / Chain-of-Thought Are Not Scored**: The evaluation committee does **not** grade internal hidden thoughts or token generation reasoning.
- **Strictly Observable Audit**: Grading is based strictly on the **observable execution trace**:
  1. *Task Selection*: Did the router trigger the correct operational mode (`satquery single`, `satquery change`, or `satquery fusion`)?
  2. *Parameter Extraction*: Were target phrases, temporal arguments, and sensor modalities parsed accurately?
  3. *Evidence Precision*: Are localized bounding boxes `[ymin, xmin, ymax, xmax]`, segmentation masks, and difference heatmaps mathematically consistent?
  4. *Latency Budget*: Did the workflow execute within the operational latency threshold?
  5. *Zero Conversational Hallucination*: Did conversational greetings (`"hi"`, `"help"`) trigger unnecessary model executions?

---

## 2. Public Benchmark Test Subsets

| Benchmark Suite | Modality & Resolution | Target Tasks | Core Evaluation Metrics |
| :--- | :--- | :--- | :--- |
| **VRSBench** | High-resolution satellite RGB (0.5m–2m) | 1. Visual Grounding<br>2. Image Captioning<br>3. Open-set VQA | - Grounding: **mIoU**, **IoU@0.5**, **Accuracy@tau**<br>- Captioning: **BLEU-4**, **ROUGE-L**, **METEOR**, **CIDEr**<br>- VQA: **Short-Answer Exact Match (OA)** |
| **RSVQA** | Multispectral & Optical (LR 10m Sentinel-2 / HR 0.15m–1m) | 1. Presence / Absence<br>2. Numerical Counting<br>3. Urban / Rural Comparison | - **Overall Accuracy (OA)**<br>- **Average Accuracy (AA)**<br>- **Mean Absolute Error (MAE)** for counting |
| **CDVQA** | Bi-Temporal Multi-Epoch Optical Pairs ($T_1, T_2$) | 1. Change Visual QA<br>2. Spatial Change Localization<br>3. Semantic Transition Labeling | - **Change QA Accuracy (OA / AA)**<br>- **Spatial Localization mIoU**<br>- **Overall IoU (oIoU)**<br>- **Change F1-Score** |

---

## 3. Proprietary ISRO/SAC Evaluation Dataset

The confidential evaluation dataset provided by ISRO/SAC tests the system against operational Indian Earth Observation assets:

### 1. Cartosat-2S (High-Resolution Optical)
- **Sensor Characteristics**: Panchromatic (~0.65m ground sampling distance) and 4-band Multispectral (~1.6m–2m GSD) pan-sharpened imagery.
- **Evaluation Challenge**: Dense structural layout in Indian urban corridors, irregular agricultural field parcels, high-contrast road networks, and peri-urban industrial sheds.
- **Target Tasks**: Fine-grained entity localization (`satquery single --target "..."`), building footprint grounding, and infrastructure expansion tracking.

### 2. RISAT (Radar Imaging Satellite / EOS-04)
- **Sensor Characteristics**: C-band Synthetic Aperture Radar (SAR) with multi-polarization (typically VV/VH or HH/HV).
- **Evaluation Challenge**: Day/night, all-weather penetration through monsoon cloud decks and atmospheric haze.
- **Physical Signatures**:
  - *Specular Reflection (Low backscatter, <-18 dB)*: Smooth standing floodwater, open reservoirs, airport runways.
  - *Double-Bounce Dihedral Scattering (High backscatter, >10 dB)*: Vertical building facades, urban structures, powerline pylons.
  - *Volume Scattering*: Crop canopy, forest vegetation.

### 3. Co-Registered Pairs & Ground Truth
- Cartosat-2S and RISAT images are provided **pre-georeferenced and co-registered** to a shared coordinate reference frame (e.g. UTM / EPSG:4326).
- **Withheld Ground Truth**: Reference answers, object category labels, normalized bounding boxes `[ymin, xmin, ymax, xmax]`, and binary change masks are strictly withheld from participants to ensure unbiased automated scoring.

---

## 4. Official Evaluation & Judging Criteria Table

| Domain / Category | Task Component | Primary Metric(s) | Weight | How ISRO Evaluators Test the System |
| :--- | :--- | :--- | :---: | :--- |
| **1. Spatial Grounding & Localization** | Single Optical Grounding (**VRSBench** & Cartosat-2S) | **mIoU**, **IoU@0.5**, Precision@0.5 | **20%** | The test harness feeds target natural-language phrases (e.g. *"Locate water reservoir"*, *"Outline aircraft"*). The agent must return normalized bounding box coordinates matching the reference annotations. |
| **2. Multitemporal Change Analysis** | Bi-Temporal Change Detection (**CDVQA** & Multi-Epoch Cartosat) | **Change Answer OA**, **Spatial Change mIoU / oIoU**, **Change F1-Score** | **25%** | Evaluators feed pairs ($T_1, T_2$) with queries (e.g. *"What major residential construction occurred between these two dates?"*). Evaluates both the descriptive transition answer and the pixel difference heatmap. |
| **3. Visual Question Answering & Captioning** | Single-Image VQA & Scene Understanding (**RSVQA** & **VRSBench**) | **Overall Accuracy (OA)**, **Average Accuracy (AA)**, CIDEr, BLEU-4 | **20%** | Evaluators test factual correctness, object counting, presence/absence, and classification according to CORINE Land Cover (CLC) and LULC taxonomies. |
| **4. Optical + SAR Cross-Modal Fusion** | Joint Dual-Sensor Inundation & Feature Analysis (**Cartosat-2S + RISAT Pairs**) | **Inundation Detection F1**, Cross-Modal Consistency, Double-Bounce Precision | **15%** | Evaluators submit flood and structural queries on co-registered Optical + SAR pairs to verify that the system correctly leverages microwave specular reflection (water) vs. double-bounce (buildings) beneath cloud cover. |
| **5. Agentic Orchestration & Trace Compliance** | Autonomous Controller & CLI Tool Dispatcher | **Tool Selection Accuracy (TSA)**, **Execution Success Rate (ESR)**, Latency (ms) | **10%** | The test harness audits the `execution_trace` JSON. Confirms the agent invoked the correct CLI tool (`single`, `change`, `fusion`), passed valid flags, and avoided tool execution on conversational greetings. |
| **6. System Usability & Evidence Dossier** | Web Application & Exported Deliverables | UI Responsiveness, Visual Layer Overlays, PDF Dossier Export, Zero-Hallucination Rate | **10%** | Judges inspect the interactive GUI: split-panel viewport, thermal heatmap rendering, multi-grounded layer inspector, and evidence transparency. |

---

## 5. Mathematical Score Normalization & Composite Ranking

Because raw evaluation metrics operate across dissimilar numeric domains (IoU $\in [0, 1]$, Accuracy $\in [0, 100]$, CIDEr $\in [0, 10]$, Latency in milliseconds), ISRO/SAC applies **Min-Max Feature Scaling** across all competing teams before computing the final weighted grade:

### 1. Standard Metrics (Higher is Better)
For metrics where higher values denote superior performance (e.g., IoU, Accuracy, F1-Score, CIDEr):

$$\hat{S}_{i,k} = \frac{S_{i,k} - \min(S_k)}{\max(S_k) - \min(S_k)}$$

Where:
- $S_{i,k}$ is the raw score of team $i$ on metric $k$.
- $\min(S_k)$ and $\max(S_k)$ are the minimum and maximum scores recorded across all participating teams on metric $k$.
- $\hat{S}_{i,k} \in [0.0, 1.0]$ is the normalized score.

### 2. Inverted Metrics (Lower is Better)
For cost metrics where lower values denote superior performance (e.g., Execution Latency $L$, Hallucination / False-Alarm Rate $F$):

$$\hat{S}_{i,k} = \frac{\max(S_k) - S_{i,k}}{\max(S_k) - \min(S_k)}$$

### 3. Final Composite Evaluation Score

$$\text{Final Score}_i = \sum_{k=1}^{K} w_k \cdot \hat{S}_{i,k}$$

$$\text{with} \quad \sum_{k=1}^K w_k = 1.00 \quad (100\%)$$

---

## 6. How SatQuery AI (CDPA) Outperforms Evaluation Standards

SatQuery AI was designed specifically around the **Cross-Verifying Dual-Perception Agentic Architecture (CDPA)** to maximize performance against each scoring pillar:

```
+------------------------------------+-------------------------------------------------------------------------------------+
| Judging Criterion                  | SatQuery AI Technical Advantage                                                     |
+------------------------------------+-------------------------------------------------------------------------------------+
| Spatial Grounding (20%)            | Localized neural models run on native GeoTIFF tensors to output exact bounding      |
|                                    | boxes [ymin, xmin, ymax, xmax] rather than coarse text estimations.                  |
+------------------------------------+-------------------------------------------------------------------------------------+
| Bi-Temporal Change Detection (25%) | Stitched single-image dual-epoch canvas (T1 | White Divider | T2) gives instant    |
|                                    | visual perception; 49-class neural change weights produce pixel-accurate heatmaps.  |
+------------------------------------+-------------------------------------------------------------------------------------+
| VQA & Captioning Factuality (20%)  | Dual-perception cross-verification: Gemini 2.5 Flash visual prior validates against |
|                                    | CLC Level-3 classification, eliminating hallucinated land-use categories.           |
+------------------------------------+-------------------------------------------------------------------------------------+
| Optical + SAR Fusion (15%)         | Intelligent SAR filtering shields the LLM from speckle hallucinations while          |
|                                    | specialist Model 2 computes physical backscatter dB, specular pooling & facades.    |
+------------------------------------+-------------------------------------------------------------------------------------+
| Agentic Trace & Latency (10%)      | Decoupled two-tier architecture runs VLM perception in ~2-3s and emits structured   |
|                                    | execution_trace JSON matching ISRO's exact audit parameters. Zero tools on chitchat.|
+------------------------------------+-------------------------------------------------------------------------------------+
| Usability & Export (10%)           | Full-stack scientific GUI with multi-grounded visual layer toggle, viewport active  |
|                                    | coordinates, and automated PDF Intelligence Dossier generation.                     |
+------------------------------------+-------------------------------------------------------------------------------------+
```

---

## 7. Verification Test Suite Reference

To run the automated verification test harness locally against the evaluation criteria:

```bash
# 1. Test Single-Image VQA & Grounding (VRSBench / Cartosat-2S emulation)
python scratch/test_two_tier_e2e.py

# 2. Test Bi-Temporal Change Detection (CDVQA emulation)
python scratch/test_multimodal_change_e2e.py

# 3. Test Optical + SAR Cross-Modal Fusion (Cartosat-2S + RISAT emulation)
python scratch/test_multimodal_fusion_e2e.py
```
