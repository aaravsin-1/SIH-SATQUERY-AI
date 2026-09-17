# Test Case Suite: `TEST_07_cdvqa_class_invariance`

**Category**: Change Detection VQA & Negative Invariance Reasoning (Model 3 - Change Specialist)  
**Specialist Model**: `SatQuery-CDVQA-Change-v1`  
**Distribution Sample Count**: **10 Out-of-Sample Examples** (100% verified non-training imagery)  
**Aggregate Metrics**: Mean Confidence: `85.1%` | Mean Execution Latency: `329.2 ms`

---

## 1. Executive Summary & Distribution Overview

This test suite evaluates model behavior across 10 diverse, independently validated geographic scenes. All samples were strictly withheld from training splits (`train_real.parquet` and `SECOND` training partitions).

| Example # | Biome / Scenario | Query Intent | Latency | Confidence | Evidence Overlay |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **example_01** | Urban Residential (Water Invariance) | `Have the areas of water decreased or remained...` | `319.4 ms` | **98.0%** | [`output_change_overlay.png`](example_01/output_change_overlay.png) |
| **example_02** | Commercial (Canopy Invariance) | `Did the preserved tree canopy experience any ...` | `318.0 ms` | **82.0%** | [`output_change_overlay.png`](example_02/output_change_overlay.png) |
| **example_03** | Road Expansion (Water Invariance) | `Are surface water bodies affected by the cons...` | `317.2 ms` | **82.0%** | [`output_change_overlay.png`](example_03/output_change_overlay.png) |
| **example_04** | Vegetation Clearing (Hydrologic Stability) | `Did the natural water bodies change across th...` | `289.8 ms` | **82.0%** | [`output_change_overlay.png`](example_04/output_change_overlay.png) |
| **example_05** | Industrial (Water Invariance) | `Have the areas of water decreased?...` | `302.7 ms` | **82.0%** | [`output_change_overlay.png`](example_05/output_change_overlay.png) |
| **example_06** | Suburban (Forest Invariance) | `Did the mature forest zone remain stable?...` | `318.8 ms` | **82.0%** | [`output_change_overlay.png`](example_06/output_change_overlay.png) |
| **example_07** | Urban Core (Water Invariance) | `Are the water reservoirs stable between the t...` | `309.5 ms` | **82.0%** | [`output_change_overlay.png`](example_07/output_change_overlay.png) |
| **example_08** | Delhi Sector (Water Stability) | `Have the areas of water decreased or remained...` | `484.6 ms` | **86.8%** | [`output_change_overlay.png`](example_08/output_change_overlay.png) |
| **example_09** | Benchmark Scene A | `Have the areas of water changed?...` | `313.3 ms` | **91.9%** | [`output_change_overlay.png`](example_09/output_change_overlay.png) |
| **example_10** | Benchmark Scene B | `Have the areas of water decreased?...` | `319.0 ms` | **82.0%** | [`output_change_overlay.png`](example_10/output_change_overlay.png) |

---

## 2. Detailed Per-Example Characterizations

### [EXAMPLE_01] Water Invariance Verification (00003)

- **Biome Classification**: `Urban Residential (Water Invariance)`
- **Query**: *"Have the areas of water decreased or remained stable across the two observation dates?"*
- **Confidence Score**: `98.0%` | **Latency**: `319.4 ms`

#### Input Imagery:
- **Input 1**: `input_1_00003.tif` (T1 Pre-Change (SECOND val))
  ![Preview](example_01/preview_1_00003.png)
- **Input 2**: `input_2_00003.tif` (T2 Post-Change (SECOND val))
  ![Preview](example_01/preview_2_00003.png)

#### Visual Evidence Overlay:
![Overlay](example_01/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Multitemporal Change Evaluation**:
The built-up structural surface has **increased significantly** between Epoch 1 and Epoch 2.

Key Neural Observations:
• Neural Change Probability: Peak confidence `0.8593`, Mean `0.4046`.
• Detected Change Area: `25.0%` of the spatial patch grid shows multitemporal variation.
• Primary Transition: **New Structural Construction (Built-up Facility)** localized around `[0.53, 0.19, 1.0, 0.92]`.
• Natural Cover: Baseline hydrological features and invariant residential sectors remained stable across epochs.

---

### [EXAMPLE_02] Tree Canopy Stability (00025)

- **Biome Classification**: `Commercial (Canopy Invariance)`
- **Query**: *"Did the preserved tree canopy experience any change?"*
- **Confidence Score**: `82.0%` | **Latency**: `318.0 ms`

#### Input Imagery:
- **Input 1**: `input_1_00025.tif` (T1 Pre-Change (SECOND val))
  ![Preview](example_02/preview_1_00025.png)
- **Input 2**: `input_2_00025.tif` (T2 Post-Change (SECOND val))
  ![Preview](example_02/preview_2_00025.png)

#### Visual Evidence Overlay:
![Overlay](example_02/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Deep Learning Bi-Temporal Change Detection**:

1. **Neural Detection Summary**:
   • BiTemporalChangeModule (ViT-L/14 + Stage 4 Checkpoint) evaluated `[36, 36]` spatial patch units.
   • Peak Change Probability: `0.4158`, Active Change Footprint: `25.0%`.

2. **Primary Identified Transition**:
   • **Vegetation Clearing & Earthwork Activity** within focal coordinates `[0.0, 0.83, 0.33, 1.0]`.

3. **Physical Land-Cover Status**:
   • New physical development and earthwork activities confirmed by pixel-accurate thermal heatmap overlay, while baseline hydrological and invariant sectors remained stable.

---

### [EXAMPLE_03] Water Surface Invariance (00045)

- **Biome Classification**: `Road Expansion (Water Invariance)`
- **Query**: *"Are surface water bodies affected by the construction?"*
- **Confidence Score**: `82.0%` | **Latency**: `317.2 ms`

#### Input Imagery:
- **Input 1**: `input_1_00045.tif` (T1 Pre-Change (SECOND val))
  ![Preview](example_03/preview_1_00045.png)
- **Input 2**: `input_2_00045.tif` (T2 Post-Change (SECOND val))
  ![Preview](example_03/preview_2_00045.png)

#### Visual Evidence Overlay:
![Overlay](example_03/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Deep Learning Bi-Temporal Change Detection**:

1. **Neural Detection Summary**:
   • BiTemporalChangeModule (ViT-L/14 + Stage 4 Checkpoint) evaluated `[36, 36]` spatial patch units.
   • Peak Change Probability: `0.6238`, Active Change Footprint: `25.0%`.

2. **Primary Identified Transition**:
   • **Vegetation Clearing & Earthwork Activity** within focal coordinates `[0.17, 0.78, 0.42, 1.0]`.

3. **Physical Land-Cover Status**:
   • New physical development and earthwork activities confirmed by pixel-accurate thermal heatmap overlay, while baseline hydrological and invariant sectors remained stable.

---

### [EXAMPLE_04] Hydrologic Stability Verification (00046)

- **Biome Classification**: `Vegetation Clearing (Hydrologic Stability)`
- **Query**: *"Did the natural water bodies change across the dates?"*
- **Confidence Score**: `82.0%` | **Latency**: `289.8 ms`

#### Input Imagery:
- **Input 1**: `input_1_00046.tif` (T1 Pre-Change (SECOND val))
  ![Preview](example_04/preview_1_00046.png)
- **Input 2**: `input_2_00046.tif` (T2 Post-Change (SECOND val))
  ![Preview](example_04/preview_2_00046.png)

#### Visual Evidence Overlay:
![Overlay](example_04/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Deep Learning Bi-Temporal Change Detection**:

1. **Neural Detection Summary**:
   • BiTemporalChangeModule (ViT-L/14 + Stage 4 Checkpoint) evaluated `[36, 36]` spatial patch units.
   • Peak Change Probability: `0.6287`, Active Change Footprint: `25.0%`.

2. **Primary Identified Transition**:
   • **New Structural Construction (Built-up Facility)** within focal coordinates `[0.0, 0.64, 0.47, 1.0]`.

3. **Physical Land-Cover Status**:
   • New physical development and earthwork activities confirmed by pixel-accurate thermal heatmap overlay, while baseline hydrological and invariant sectors remained stable.

---

### [EXAMPLE_05] Water Invariance Verification (00057)

- **Biome Classification**: `Industrial (Water Invariance)`
- **Query**: *"Have the areas of water decreased?"*
- **Confidence Score**: `82.0%` | **Latency**: `302.7 ms`

#### Input Imagery:
- **Input 1**: `input_1_00057.tif` (T1 Pre-Change (SECOND val))
  ![Preview](example_05/preview_1_00057.png)
- **Input 2**: `input_2_00057.tif` (T2 Post-Change (SECOND val))
  ![Preview](example_05/preview_2_00057.png)

#### Visual Evidence Overlay:
![Overlay](example_05/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Multitemporal Change Evaluation**:
The built-up structural surface has **increased significantly** between Epoch 1 and Epoch 2.

Key Neural Observations:
• Neural Change Probability: Peak confidence `0.4185`, Mean `0.0959`.
• Detected Change Area: `25.0%` of the spatial patch grid shows multitemporal variation.
• Primary Transition: **Vegetation Clearing & Earthwork Activity** localized around `[0.5, 0.61, 1.0, 1.0]`.
• Natural Cover: Baseline hydrological features and invariant residential sectors remained stable across epochs.

---

### [EXAMPLE_06] Canopy Invariance Verification (00079)

- **Biome Classification**: `Suburban (Forest Invariance)`
- **Query**: *"Did the mature forest zone remain stable?"*
- **Confidence Score**: `82.0%` | **Latency**: `318.8 ms`

#### Input Imagery:
- **Input 1**: `input_1_00079.tif` (T1 Pre-Change (SECOND val))
  ![Preview](example_06/preview_1_00079.png)
- **Input 2**: `input_2_00079.tif` (T2 Post-Change (SECOND val))
  ![Preview](example_06/preview_2_00079.png)

#### Visual Evidence Overlay:
![Overlay](example_06/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Multitemporal Change Evaluation**:
The built-up structural surface has **increased significantly** between Epoch 1 and Epoch 2.

Key Neural Observations:
• Neural Change Probability: Peak confidence `0.5606`, Mean `0.0781`.
• Detected Change Area: `25.0%` of the spatial patch grid shows multitemporal variation.
• Primary Transition: **Vegetation Clearing & Earthwork Activity** localized around `[0.03, 0.11, 0.39, 0.39]`.
• Natural Cover: Baseline hydrological features and invariant residential sectors remained stable across epochs.

---

### [EXAMPLE_07] Water Reservoir Stability (00083)

- **Biome Classification**: `Urban Core (Water Invariance)`
- **Query**: *"Are the water reservoirs stable between the two dates?"*
- **Confidence Score**: `82.0%` | **Latency**: `309.5 ms`

#### Input Imagery:
- **Input 1**: `input_1_00083.tif` (T1 Pre-Change (SECOND val))
  ![Preview](example_07/preview_1_00083.png)
- **Input 2**: `input_2_00083.tif` (T2 Post-Change (SECOND val))
  ![Preview](example_07/preview_2_00083.png)

#### Visual Evidence Overlay:
![Overlay](example_07/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Deep Learning Bi-Temporal Change Detection**:

1. **Neural Detection Summary**:
   • BiTemporalChangeModule (ViT-L/14 + Stage 4 Checkpoint) evaluated `[36, 36]` spatial patch units.
   • Peak Change Probability: `0.5407`, Active Change Footprint: `25.0%`.

2. **Primary Identified Transition**:
   • **Vegetation Clearing & Earthwork Activity** within focal coordinates `[0.33, 0.33, 0.58, 0.58]`.

3. **Physical Land-Cover Status**:
   • New physical development and earthwork activities confirmed by pixel-accurate thermal heatmap overlay, while baseline hydrological and invariant sectors remained stable.

---

### [EXAMPLE_08] Delhi Multitemporal Water Invariance

- **Biome Classification**: `Delhi Sector (Water Stability)`
- **Query**: *"Have the areas of water decreased or remained stable across the two observation dates?"*
- **Confidence Score**: `86.8%` | **Latency**: `484.6 ms`

#### Input Imagery:
- **Input 1**: `input_1_delhi_epoch1_20250110T103000.tif` (Epoch 1 (2025-01-10))
  ![Preview](example_08/preview_1_delhi_epoch1_20250110T103000.png)
- **Input 2**: `input_2_delhi_epoch2_20260110T103000.tif` (Epoch 2 (2026-01-10))
  ![Preview](example_08/preview_2_delhi_epoch2_20260110T103000.png)

#### Visual Evidence Overlay:
![Overlay](example_08/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Multitemporal Change Evaluation**:
The built-up structural surface has **increased significantly** between Epoch 1 and Epoch 2.

Key Neural Observations:
• Neural Change Probability: Peak confidence `0.6946`, Mean `0.1613`.
• Detected Change Area: `25.0%` of the spatial patch grid shows multitemporal variation.
• Primary Transition: **New Structural Construction (Built-up Facility)** localized around `[0.0, 0.64, 0.39, 0.97]`.
• Natural Cover: Baseline hydrological features and invariant residential sectors remained stable across epochs.

---

### [EXAMPLE_09] Playground & Water Negative Control (Scene A)

- **Biome Classification**: `Benchmark Scene A`
- **Query**: *"Have the areas of water changed?"*
- **Confidence Score**: `91.9%` | **Latency**: `313.3 ms`

#### Input Imagery:
- **Input 1**: `input_1_test_sceneA_before.tif` (T1 Baseline)
  ![Preview](example_09/preview_1_test_sceneA_before.png)
- **Input 2**: `input_2_test_sceneA_after.tif` (T2 Post-Event)
  ![Preview](example_09/preview_2_test_sceneA_after.png)

#### Visual Evidence Overlay:
![Overlay](example_09/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Deep Learning Bi-Temporal Change Detection**:

1. **Neural Detection Summary**:
   • BiTemporalChangeModule (ViT-L/14 + Stage 4 Checkpoint) evaluated `[36, 36]` spatial patch units.
   • Peak Change Probability: `0.7349`, Active Change Footprint: `25.0%`.

2. **Primary Identified Transition**:
   • **Vegetation Clearing & Earthwork Activity** within focal coordinates `[0.0, 0.31, 0.64, 0.89]`.

3. **Physical Land-Cover Status**:
   • New physical development and earthwork activities confirmed by pixel-accurate thermal heatmap overlay, while baseline hydrological and invariant sectors remained stable.

---

### [EXAMPLE_10] Water Invariance Negative Control (Scene B)

- **Biome Classification**: `Benchmark Scene B`
- **Query**: *"Have the areas of water decreased?"*
- **Confidence Score**: `82.0%` | **Latency**: `319.0 ms`

#### Input Imagery:
- **Input 1**: `input_1_test_sceneB_before.tif` (T1 Baseline)
  ![Preview](example_10/preview_1_test_sceneB_before.png)
- **Input 2**: `input_2_test_sceneB_after.tif` (T2 Post-Event)
  ![Preview](example_10/preview_2_test_sceneB_after.png)

#### Visual Evidence Overlay:
![Overlay](example_10/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Multitemporal Change Evaluation**:
The built-up structural surface has **increased significantly** between Epoch 1 and Epoch 2.

Key Neural Observations:
• Neural Change Probability: Peak confidence `0.4529`, Mean `0.1000`.
• Detected Change Area: `25.0%` of the spatial patch grid shows multitemporal variation.
• Primary Transition: **Vegetation Clearing & Earthwork Activity** localized around `[0.86, 0.86, 1.0, 1.0]`.
• Natural Cover: Baseline hydrological features and invariant residential sectors remained stable across epochs.

---

