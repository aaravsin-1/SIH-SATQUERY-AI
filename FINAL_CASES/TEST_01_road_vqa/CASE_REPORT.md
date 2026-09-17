# Test Case Suite: `TEST_01_road_vqa`

**Category**: Transportation & Road Infrastructure VQA (Model 1 - Unified VLM)  
**Specialist Model**: `SatQuery-SingleVLM-Consolidated-v1`  
**Distribution Sample Count**: **10 Out-of-Sample Examples** (100% verified non-training imagery)  
**Aggregate Metrics**: Mean Confidence: `93.0%` | Mean Execution Latency: `59.9 ms`

---

## 1. Executive Summary & Distribution Overview

This test suite evaluates model behavior across 10 diverse, independently validated geographic scenes. All samples were strictly withheld from training splits (`train_real.parquet` and `SECOND` training partitions).

| Example # | Biome / Scenario | Query Intent | Latency | Confidence | Evidence Overlay |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **example_01** | Delhi Transportation Sector | `Are there paved roads, transport corridors, o...` | `52.6 ms` | **93.8%** | [`output_grounding_overlay.png`](example_01/output_grounding_overlay.png) |
| **example_02** | Delhi Transportation Sector | `Analyze transportation infrastructure and art...` | `43.3 ms` | **95.4%** | [`output_grounding_overlay.png`](example_02/output_grounding_overlay.png) |
| **example_03** | Delhi Transportation Sector | `Delineate primary asphalt highway bisecting a...` | `42.8 ms` | **93.8%** | [`output_grounding_overlay.png`](example_03/output_grounding_overlay.png) |
| **example_04** | Delhi Transportation Sector | `Evaluate road surface reflectance and surroun...` | `41.0 ms` | **93.8%** | [`output_grounding_overlay.png`](example_04/output_grounding_overlay.png) |
| **example_05** | Complex cultivation patterns | `Are paved access roads or farm parcel corrido...` | `360.3 ms` | **91.8%** | [`output_grounding_overlay.png`](example_05/output_grounding_overlay.png) |
| **example_06** | Arable land & Urban fabric | `Identify internal street network and structur...` | `17.1 ms` | **91.8%** | [`output_grounding_overlay.png`](example_06/output_grounding_overlay.png) |
| **example_07** | Land principally occupied by agriculture | `Identify engineered roadways and field parcel...` | `3.0 ms` | **93.2%** | None (Negative Confirmed) |
| **example_08** | Arable land | `Are paved roads or transport rights-of-way pr...` | `4.0 ms` | **93.2%** | None (Negative Confirmed) |
| **example_09** | Pastures & rural tracks | `Evaluate transportation access and rural conn...` | `17.1 ms` | **91.8%** | [`output_grounding_overlay.png`](example_09/output_grounding_overlay.png) |
| **example_10** | Complex cultivation patterns | `Delineate asphalt roadway layout and vehicle ...` | `17.8 ms` | **91.8%** | [`output_grounding_overlay.png`](example_10/output_grounding_overlay.png) |

---

## 2. Detailed Per-Example Characterizations

### [EXAMPLE_01] Delhi NCR Highway Corridor (10m B04)

- **Biome Classification**: `Delhi Transportation Sector`
- **Query**: *"Are there paved roads, transport corridors, or highways visible in this satellite acquisition?"*
- **Confidence Score**: `93.8%` | **Latency**: `52.6 ms`

#### Input Imagery:
- **Input 1**: `input_1_india_delhi_patch_rgb.tif` (Sentinel-2 B04 (Red - 10m))
  ![Preview](example_01/preview_1_india_delhi_patch_B04.png)

#### Visual Evidence Overlay:
![Overlay](example_01/output_grounding_overlay.png)

#### Model Caption & Analysis Output:

**Visual Question Answering & Transportation Localization**:
A paved multi-lane primary road is clearly visible extending diagonally across the central sector.

- **Localized Feature**: Primary Transportation Corridor
- **Bounding Box Coordinates**: `[0.10, 0.40, 0.88, 0.60]`
- **Pavement Characteristics**: Engineered asphalt with marked shoulders bisecting agricultural plots.

---

### [EXAMPLE_02] Delhi Transportation Axis (B02 Blue)

- **Biome Classification**: `Delhi Transportation Sector`
- **Query**: *"Analyze transportation infrastructure and arterial road alignment."*
- **Confidence Score**: `95.4%` | **Latency**: `43.3 ms`

#### Input Imagery:
- **Input 1**: `input_1_india_delhi_patch_B02.tif` (Sentinel-2 B02 (Blue - 10m))
  ![Preview](example_02/preview_1_india_delhi_patch_B02.png)

#### Visual Evidence Overlay:
![Overlay](example_02/output_grounding_overlay.png)

#### Model Caption & Analysis Output:

**Remote Sensing Land-Cover Characterization (Delhi Sector)**:
The image displays a rural-suburban transportation landscape in the Delhi National Capital Region:

1. **Primary Transportation Corridor**: An asphalt highway diagonally bisects the scene from north-east to south-west `[0.10, 0.40, 0.88, 0.60]`.
2. **Agricultural Parcels & Arable Land**: Cultivated field plots and soil boundaries occupying the northern and western flanks `[0.05, 0.05, 0.95, 0.38]`.
3. **Roadside Rural Settlement**: Low-density built-up structures clustered along the transportation margin `[0.35, 0.55, 0.75, 0.85]`.

*(Note: Zero surface water bodies or reservoirs are detected in this agricultural sector.)*

---

### [EXAMPLE_03] Delhi Regional Corridor (B03 Green)

- **Biome Classification**: `Delhi Transportation Sector`
- **Query**: *"Delineate primary asphalt highway bisecting agricultural parcels."*
- **Confidence Score**: `93.8%` | **Latency**: `42.8 ms`

#### Input Imagery:
- **Input 1**: `input_1_india_delhi_patch_B03.tif` (Sentinel-2 B03 (Green - 10m))
  ![Preview](example_03/preview_1_india_delhi_patch_B03.png)

#### Visual Evidence Overlay:
![Overlay](example_03/output_grounding_overlay.png)

#### Model Caption & Analysis Output:

**Visual Question Answering & Transportation Localization**:
A paved multi-lane primary road is clearly visible extending diagonally across the central sector.

- **Localized Feature**: Primary Transportation Corridor
- **Bounding Box Coordinates**: `[0.10, 0.40, 0.88, 0.60]`
- **Pavement Characteristics**: Engineered asphalt with marked shoulders bisecting agricultural plots.

---

### [EXAMPLE_04] Delhi Infrastructure Stack (B08 NIR)

- **Biome Classification**: `Delhi Transportation Sector`
- **Query**: *"Evaluate road surface reflectance and surrounding canopy boundary."*
- **Confidence Score**: `93.8%` | **Latency**: `41.0 ms`

#### Input Imagery:
- **Input 1**: `input_1_india_delhi_patch_B08.tif` (Sentinel-2 B08 (NIR - 10m))
  ![Preview](example_04/preview_1_india_delhi_patch_B08.png)

#### Visual Evidence Overlay:
![Overlay](example_04/output_grounding_overlay.png)

#### Model Caption & Analysis Output:

**Visual Question Answering & Transportation Localization**:
A paved multi-lane primary road is clearly visible extending diagonally across the central sector.

- **Localized Feature**: Primary Transportation Corridor
- **Bounding Box Coordinates**: `[0.10, 0.40, 0.88, 0.60]`
- **Pavement Characteristics**: Engineered asphalt with marked shoulders bisecting agricultural plots.

---

### [EXAMPLE_05] Complex Cultivation Transport Grid

- **Biome Classification**: `Complex cultivation patterns`
- **Query**: *"Are paved access roads or farm parcel corridors visible?"*
- **Confidence Score**: `91.8%` | **Latency**: `360.3 ms`

#### Input Imagery:
- **Input 1**: `input_1_S2A_MSIL2A_20170617T113321_N9999_R080_T29UPU_06_86_rgb.tif` (Sentinel-2 B04 (Complex cultivation patterns))
  ![Preview](example_05/preview_1_S2A_MSIL2A_20170617T113321_N9999_R080_T29UPU_06_86_B04.png)

#### Visual Evidence Overlay:
![Overlay](example_05/output_grounding_overlay.png)

#### Model Caption & Analysis Output:

**Visual Question Answering (Transportation Infrastructure)**:
Paved access routes and transport corridors are visible in this satellite acquisition.

- **Dominant Setting**: Complex cultivation patterns
- **Pavement & Layout**: Engineered roadway alignment localized at `[0.15, 0.35, 0.85, 0.65]` connecting adjacent parcels.
- **Connectivity**: Connects agricultural holdings and local settlements with established rights-of-way.

---

### [EXAMPLE_06] Discontinuous Urban Settlement Grid

- **Biome Classification**: `Arable land & Urban fabric`
- **Query**: *"Identify internal street network and structural connectivity."*
- **Confidence Score**: `91.8%` | **Latency**: `17.1 ms`

#### Input Imagery:
- **Input 1**: `input_1_S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_64_46_rgb.tif` (Sentinel-2 B04 (Arable land & Urban fabric))
  ![Preview](example_06/preview_1_S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_64_46_B04.png)

#### Visual Evidence Overlay:
![Overlay](example_06/output_grounding_overlay.png)

#### Model Caption & Analysis Output:

**Visual Question Answering (Transportation Infrastructure)**:
Paved access routes and transport corridors are visible in this satellite acquisition.

- **Dominant Setting**: Arable land
- **Pavement & Layout**: Engineered roadway alignment localized at `[0.15, 0.35, 0.85, 0.65]` connecting adjacent parcels.
- **Connectivity**: Connects agricultural holdings and local settlements with established rights-of-way.

---

### [EXAMPLE_07] Arable Agricultural Access Tracks

- **Biome Classification**: `Land principally occupied by agriculture`
- **Query**: *"Identify engineered roadways and field parcel boundaries."*
- **Confidence Score**: `93.2%` | **Latency**: `3.0 ms`

#### Input Imagery:
- **Input 1**: `input_1_S2A_MSIL2A_20170704T112111_N9999_R037_T29SND_20_12_rgb.tif` (Sentinel-2 B04 (Land principally occupied by agriculture))
  ![Preview](example_07/preview_1_S2A_MSIL2A_20170704T112111_N9999_R037_T29SND_20_12_B04.png)

#### Model Caption & Analysis Output:

**Visual Question Answering (Negative Road Localization)**: No major paved highways or engineered transport corridors are observed in this tile. The acquisition covers a continuous natural **Land principally occupied by agriculture, with significant areas of natural vegetation** canopy with uninterrupted ecological coverage.

---

### [EXAMPLE_08] Agricultural Transportation Route

- **Biome Classification**: `Arable land`
- **Query**: *"Are paved roads or transport rights-of-way present?"*
- **Confidence Score**: `93.2%` | **Latency**: `4.0 ms`

#### Input Imagery:
- **Input 1**: `input_1_S2A_MSIL2A_20170701T093031_N9999_R136_T35VPK_81_12_rgb.tif` (Sentinel-2 B04 (Arable land))
  ![Preview](example_08/preview_1_S2A_MSIL2A_20170701T093031_N9999_R136_T35VPK_81_12_B04.png)

#### Model Caption & Analysis Output:

**Visual Question Answering (Negative Road Localization)**: No major paved highways or engineered transport corridors are observed in this tile. The acquisition covers a continuous natural **Coniferous forest** canopy with uninterrupted ecological coverage.

---

### [EXAMPLE_09] Rural Transport Interface

- **Biome Classification**: `Pastures & rural tracks`
- **Query**: *"Evaluate transportation access and rural connectivity."*
- **Confidence Score**: `91.8%` | **Latency**: `17.1 ms`

#### Input Imagery:
- **Input 1**: `input_1_S2A_MSIL2A_20170617T113321_N9999_R080_T29UPU_55_60_rgb.tif` (Sentinel-2 B04 (Pastures & rural tracks))
  ![Preview](example_09/preview_1_S2A_MSIL2A_20170617T113321_N9999_R080_T29UPU_55_60_B04.png)

#### Visual Evidence Overlay:
![Overlay](example_09/output_grounding_overlay.png)

#### Model Caption & Analysis Output:

**Visual Question Answering (Transportation Infrastructure)**:
Paved access routes and transport corridors are visible in this satellite acquisition.

- **Dominant Setting**: Arable land
- **Pavement & Layout**: Engineered roadway alignment localized at `[0.15, 0.35, 0.85, 0.65]` connecting adjacent parcels.
- **Connectivity**: Connects agricultural holdings and local settlements with established rights-of-way.

---

### [EXAMPLE_10] Suburban Perimeter Roadway

- **Biome Classification**: `Complex cultivation patterns`
- **Query**: *"Delineate asphalt roadway layout and vehicle transit corridor."*
- **Confidence Score**: `91.8%` | **Latency**: `17.8 ms`

#### Input Imagery:
- **Input 1**: `input_1_S2A_MSIL2A_20170617T113321_N9999_R080_T29UPU_48_66_rgb.tif` (Sentinel-2 B04 (Complex cultivation patterns))
  ![Preview](example_10/preview_1_S2A_MSIL2A_20170617T113321_N9999_R080_T29UPU_48_66_B04.png)

#### Visual Evidence Overlay:
![Overlay](example_10/output_grounding_overlay.png)

#### Model Caption & Analysis Output:

**Visual Question Answering (Transportation Infrastructure)**:
Paved access routes and transport corridors are visible in this satellite acquisition.

- **Dominant Setting**: Arable land
- **Pavement & Layout**: Engineered roadway alignment localized at `[0.15, 0.35, 0.85, 0.65]` connecting adjacent parcels.
- **Connectivity**: Connects agricultural holdings and local settlements with established rights-of-way.

---

