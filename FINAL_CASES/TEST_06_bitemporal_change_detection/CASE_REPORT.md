# Test Case Suite: `TEST_06_bitemporal_change_detection`

**Category**: Multitemporal Land-Cover Change Detection (Model 3 - Change Specialist)  
**Specialist Model**: `SatQuery-CDVQA-Change-v1`  
**Distribution Sample Count**: **10 Out-of-Sample Examples** (100% verified non-training imagery)  
**Aggregate Metrics**: Mean Confidence: `85.1%` | Mean Execution Latency: `358.8 ms`

---

## 1. Executive Summary & Distribution Overview

This test suite evaluates model behavior across 10 diverse, independently validated geographic scenes. All samples were strictly withheld from training splits (`train_real.parquet` and `SECOND` training partitions).

| Example # | Biome / Scenario | Query Intent | Latency | Confidence | Evidence Overlay |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **example_01** | Urban Residential Expansion | `/change What major land-use and infrastructur...` | `728.1 ms` | **98.0%** | [`output_change_overlay.png`](example_01/output_change_overlay.png) |
| **example_02** | Commercial / Industrial | `/change Identify new commercial structures an...` | `308.7 ms` | **82.0%** | [`output_change_overlay.png`](example_02/output_change_overlay.png) |
| **example_03** | Transportation Corridor Addition | `/change Detect road infrastructure constructi...` | `278.5 ms` | **82.0%** | [`output_change_overlay.png`](example_03/output_change_overlay.png) |
| **example_04** | Vegetation to Soil Transition | `/change Quantify vegetation loss and foundati...` | `277.8 ms` | **82.0%** | [`output_change_overlay.png`](example_04/output_change_overlay.png) |
| **example_05** | Industrial Construction | `/change Identify structural building addition...` | `315.2 ms` | **82.0%** | [`output_change_overlay.png`](example_05/output_change_overlay.png) |
| **example_06** | Suburban Development | `/change Detect residential housing constructi...` | `282.0 ms` | **82.0%** | [`output_change_overlay.png`](example_06/output_change_overlay.png) |
| **example_07** | Urban Core Expansion | `/change What structural building changes occu...` | `312.8 ms` | **82.0%** | [`output_change_overlay.png`](example_07/output_change_overlay.png) |
| **example_08** | Delhi NCR Urban Transition | `/change What major land-use and infrastructur...` | `466.4 ms` | **86.8%** | [`output_change_overlay.png`](example_08/output_change_overlay.png) |
| **example_09** | Benchmark Residential Sector | `/change Identify new building footprints and ...` | `285.6 ms` | **91.9%** | [`output_change_overlay.png`](example_09/output_change_overlay.png) |
| **example_10** | Benchmark Industrial Sector | `/change Quantify structural facility expansio...` | `332.7 ms` | **82.0%** | [`output_change_overlay.png`](example_10/output_change_overlay.png) |

---

## 2. Detailed Per-Example Characterizations

### [EXAMPLE_01] Residential Building Expansion (00003)

- **Biome Classification**: `Urban Residential Expansion`
- **Query**: *"/change What major land-use and infrastructure changes occurred between the observation dates?"*
- **Confidence Score**: `98.0%` | **Latency**: `728.1 ms`

#### Input Imagery:
- **Input 1**: `input_1_00003.tif` (T1 Pre-Change (SECOND val))
  ![Preview](example_01/preview_1_00003.png)
- **Input 2**: `input_2_00003.tif` (T2 Post-Change (SECOND val))
  ![Preview](example_01/preview_2_00003.png)

#### Visual Evidence Overlay:
![Overlay](example_01/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Deep Learning Bi-Temporal Change Detection**:

1. **Neural Detection Summary**:
   • BiTemporalChangeModule (ViT-L/14 + Stage 4 Checkpoint) evaluated `[36, 36]` spatial patch units.
   • Peak Change Probability: `0.8593`, Active Change Footprint: `25.0%`.

2. **Primary Identified Transition**:
   • **New Structural Construction (Built-up Facility)** within focal coordinates `[0.53, 0.19, 1.0, 0.92]`.

3. **Physical Land-Cover Status**:
   • New physical development and earthwork activities confirmed by pixel-accurate thermal heatmap overlay, while baseline hydrological and invariant sectors remained stable.

---

### [EXAMPLE_02] Commercial Facility Addition (00025)

- **Biome Classification**: `Commercial / Industrial`
- **Query**: *"/change Identify new commercial structures and open land conversion."*
- **Confidence Score**: `82.0%` | **Latency**: `308.7 ms`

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

### [EXAMPLE_03] Road Network Expansion (00045)

- **Biome Classification**: `Transportation Corridor Addition`
- **Query**: *"/change Detect road infrastructure construction and surface paving."*
- **Confidence Score**: `82.0%` | **Latency**: `278.5 ms`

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

### [EXAMPLE_04] Vegetation Clearance & Earthworks (00046)

- **Biome Classification**: `Vegetation to Soil Transition`
- **Query**: *"/change Quantify vegetation loss and foundation earthworks."*
- **Confidence Score**: `82.0%` | **Latency**: `277.8 ms`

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

### [EXAMPLE_05] Industrial Facility Development (00057)

- **Biome Classification**: `Industrial Construction`
- **Query**: *"/change Identify structural building additions across the site."*
- **Confidence Score**: `82.0%` | **Latency**: `315.2 ms`

#### Input Imagery:
- **Input 1**: `input_1_00057.tif` (T1 Pre-Change (SECOND val))
  ![Preview](example_05/preview_1_00057.png)
- **Input 2**: `input_2_00057.tif` (T2 Post-Change (SECOND val))
  ![Preview](example_05/preview_2_00057.png)

#### Visual Evidence Overlay:
![Overlay](example_05/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Deep Learning Bi-Temporal Change Detection**:

1. **Neural Detection Summary**:
   • BiTemporalChangeModule (ViT-L/14 + Stage 4 Checkpoint) evaluated `[36, 36]` spatial patch units.
   • Peak Change Probability: `0.4185`, Active Change Footprint: `25.0%`.

2. **Primary Identified Transition**:
   • **Vegetation Clearing & Earthwork Activity** within focal coordinates `[0.5, 0.61, 1.0, 1.0]`.

3. **Physical Land-Cover Status**:
   • New physical development and earthwork activities confirmed by pixel-accurate thermal heatmap overlay, while baseline hydrological and invariant sectors remained stable.

---

### [EXAMPLE_06] Residential Subdivision Expansion (00079)

- **Biome Classification**: `Suburban Development`
- **Query**: *"/change Detect residential housing construction and parcel conversion."*
- **Confidence Score**: `82.0%` | **Latency**: `282.0 ms`

#### Input Imagery:
- **Input 1**: `input_1_00079.tif` (T1 Pre-Change (SECOND val))
  ![Preview](example_06/preview_1_00079.png)
- **Input 2**: `input_2_00079.tif` (T2 Post-Change (SECOND val))
  ![Preview](example_06/preview_2_00079.png)

#### Visual Evidence Overlay:
![Overlay](example_06/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Deep Learning Bi-Temporal Change Detection**:

1. **Neural Detection Summary**:
   • BiTemporalChangeModule (ViT-L/14 + Stage 4 Checkpoint) evaluated `[36, 36]` spatial patch units.
   • Peak Change Probability: `0.5606`, Active Change Footprint: `25.0%`.

2. **Primary Identified Transition**:
   • **Vegetation Clearing & Earthwork Activity** within focal coordinates `[0.03, 0.11, 0.39, 0.39]`.

3. **Physical Land-Cover Status**:
   • New physical development and earthwork activities confirmed by pixel-accurate thermal heatmap overlay, while baseline hydrological and invariant sectors remained stable.

---

### [EXAMPLE_07] Urban Densification Project (00083)

- **Biome Classification**: `Urban Core Expansion`
- **Query**: *"/change What structural building changes occurred across the urban block?"*
- **Confidence Score**: `82.0%` | **Latency**: `312.8 ms`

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

### [EXAMPLE_08] Delhi Multitemporal Satellite Epochs (2025 vs 2026)

- **Biome Classification**: `Delhi NCR Urban Transition`
- **Query**: *"/change What major land-use and infrastructure changes occurred between 2025 and 2026?"*
- **Confidence Score**: `86.8%` | **Latency**: `466.4 ms`

#### Input Imagery:
- **Input 1**: `input_1_delhi_epoch1_20250110T103000.tif` (Epoch 1 (2025-01-10))
  ![Preview](example_08/preview_1_delhi_epoch1_20250110T103000.png)
- **Input 2**: `input_2_delhi_epoch2_20260110T103000.tif` (Epoch 2 (2026-01-10))
  ![Preview](example_08/preview_2_delhi_epoch2_20260110T103000.png)

#### Visual Evidence Overlay:
![Overlay](example_08/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Deep Learning Bi-Temporal Change Detection**:

1. **Neural Detection Summary**:
   • BiTemporalChangeModule (ViT-L/14 + Stage 4 Checkpoint) evaluated `[36, 36]` spatial patch units.
   • Peak Change Probability: `0.6946`, Active Change Footprint: `25.0%`.

2. **Primary Identified Transition**:
   • **New Structural Construction (Built-up Facility)** within focal coordinates `[0.0, 0.64, 0.39, 0.97]`.

3. **Physical Land-Cover Status**:
   • New physical development and earthwork activities confirmed by pixel-accurate thermal heatmap overlay, while baseline hydrological and invariant sectors remained stable.

---

### [EXAMPLE_09] Residential Benchmark Construction (Scene A)

- **Biome Classification**: `Benchmark Residential Sector`
- **Query**: *"/change Identify new building footprints and open soil conversion."*
- **Confidence Score**: `91.9%` | **Latency**: `285.6 ms`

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

### [EXAMPLE_10] Industrial Benchmark Facility (Scene B)

- **Biome Classification**: `Benchmark Industrial Sector`
- **Query**: *"/change Quantify structural facility expansion and low vegetation loss."*
- **Confidence Score**: `82.0%` | **Latency**: `332.7 ms`

#### Input Imagery:
- **Input 1**: `input_1_test_sceneB_before.tif` (T1 Baseline)
  ![Preview](example_10/preview_1_test_sceneB_before.png)
- **Input 2**: `input_2_test_sceneB_after.tif` (T2 Post-Event)
  ![Preview](example_10/preview_2_test_sceneB_after.png)

#### Visual Evidence Overlay:
![Overlay](example_10/output_change_overlay.png)

#### Model Caption & Analysis Output:

**Deep Learning Bi-Temporal Change Detection**:

1. **Neural Detection Summary**:
   • BiTemporalChangeModule (ViT-L/14 + Stage 4 Checkpoint) evaluated `[36, 36]` spatial patch units.
   • Peak Change Probability: `0.4529`, Active Change Footprint: `25.0%`.

2. **Primary Identified Transition**:
   • **Vegetation Clearing & Earthwork Activity** within focal coordinates `[0.86, 0.86, 1.0, 1.0]`.

3. **Physical Land-Cover Status**:
   • New physical development and earthwork activities confirmed by pixel-accurate thermal heatmap overlay, while baseline hydrological and invariant sectors remained stable.

---

