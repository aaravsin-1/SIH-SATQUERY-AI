# SatQuery AI — Official Benchmark & Showcase Evaluation Suite (`FINAL_CASES`)

This directory contains the official, curated showcase cases for **SatQuery AI (SIH 2026 Problem Statement PS26167)**. All cases feature **100% verified out-of-sample** or **fresh live satellite imagery** naturally excluded from model training partitions, formatted as standardized 3-band RGB GeoTIFFs (`.tif`), visual previews (`.png`), and structured ground-truth metadata (`.json`).

---

## 📑 Master Benchmark Suite Index

| Suite Identifier | Domain / Focus | Input Format | Number of Cases | Ground Truth Verification |
| :--- | :--- | :--- | :--- | :--- |
| **[`01_OPTICAL_SAR_FUSION/`](./01_OPTICAL_SAR_FUSION)** | **Cross-Modal Optical + SAR Fusion** under monsoon cloud cover | Multi-band Sentinel-2 + Dual-pol Sentinel-1 GeoTIFFs | 4 Landmark Showcase Pairs | Clear sunny Sentinel-2 (<2% clouds) + 3-Way Stitch |
| **[`TEST_01_road_vqa/`](./TEST_01_road_vqa)** | **Single-Image Infrastructure & Road VQA** | High-resolution 3-band RGB GeoTIFFs | 10 Comprehensive Examples | Spatial road presence, surface type, connectivity |
| **[`TEST_06_bitemporal_change_detection/`](./TEST_06_bitemporal_change_detection)** | **Bi-Temporal Urban Growth & Environmental Change** | Pre/Post Co-Registered GeoTIFF pairs | 10 Comprehensive Examples | Difference attention masks, % built-up change |
| **[`TEST_07_cdvqa_class_invariance/`](./TEST_07_cdvqa_class_invariance)** | **CDVQA Semantic Invariance Verification** | Pre/Post Co-Registered GeoTIFF pairs | 10 Comprehensive Examples | Directional transition matrices & semantic segmentation |

---

## 01. Cross-Modal Optical + SAR Fusion (`01_OPTICAL_SAR_FUSION`)

Demonstrating the physical advantage of **C-Band Synthetic Aperture Radar (SAR)** when combined with multispectral optical data under extreme cloud decks, monsoon downpours, and atmospheric haze.

Every case includes a **3-Way Verification Stitch** (`verification_3way_comparison.png`):
1. **Cloudy Optical**: Impenetrable cloud deck / 0% ground visibility.
2. **Sentinel-1 SAR**: Active microwave radar penetrating the clouds.
3. **Clear Day Ground Truth**: Real sunny-day Sentinel-2 optical acquisition of the exact same bounding box verifying every detected road, waterway, and structure.

### Master Coordinate & Ground Truth Verification Index

| Case ID | Location / Landmark | Exact WGS84 Coordinates | Clear Reference Scene | Optical Condition | SAR Penetration Advantage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CASE_01** | **Vasai Creek / Mumbai Northern Coast**, Maharashtra, India | **`19.385310° N, 72.666141° E`** | `S2B_42QZG_20260411` (0.77% clouds) | Dense monsoon cumulus deck (>75% clouds, 0% ground visibility) | Resolves high double-bounce dihedral urban facades (+17.13 dB VV) and coastal waterline |
| **CASE_02** | **Blessington Reservoir / Wicklow Wetlands**, Ireland | **`53.000281° N, -6.409977° W`** | `S2C_29UPU_20260713` (1.33% clouds) | Heavy atmospheric aerosol haze & diffuse saturation | Isolates vegetative volume scattering and open drainage specular return (-19.14 dB) |
| **CASE_03** | **Brahmaputra Floodplain (Sonitpur)**, Assam, India | **`26.626068° N, 92.546522° E`** | `S2C_46RDQ_20260303` (0.23% clouds) | 86.7% deep monsoon storm cloud deck (Sept 2026) | Penetrates storm clouds, revealing braided river channels, flood inundation & levees |
| **CASE_04** | **Ponnani Estuary / Tirur Coastal Backwaters**, Kerala, India | **`10.848679° N, 75.920373° E`** | `S2C_43PEM_20260410` (3.34% clouds) | 75.3% monsoon overcast (Sept 2026) | Cuts through clouds to map coastal lagoons, water surface roughness, and urban fabric |

---

## 02. Single-Image Road VQA (`TEST_01_road_vqa`)
- **Objective**: Evaluates Model 1 (Single VLM) on road network detection, bridge crossings, highway connectivity, and rural pathways directly from raw GeoTIFFs.
- **Data**: 10 distinct scenes with varying road density, asphalt vs. dirt surfaces, and terrain shadowing.
- **Validation**: Evaluates against human-annotated road centerlines and OpenStreetMap basemaps.

---

## 03. Bi-Temporal Change Detection (`TEST_06_bitemporal_change_detection`)
- **Objective**: Evaluates Model 3 on pre/post acquisition pairs across multi-year intervals.
- **Scenarios**:
  - Residential community expansion.
  - Highway and commercial skyscraper construction.
  - Agricultural conversion and deforestation.
  - Riverbank erosion and seasonal flooding.
- **Artifacts**: Dual-panel side-by-side PNGs, red change mask overlays, and quantitative metrics.

---

## 04. CDVQA Class Invariance (`TEST_07_cdvqa_class_invariance`)
- **Objective**: Stress-tests whether change detection remains robust across seasonal lighting differences, crop rotation cycles, and sensor angle variations without falsely reporting permanent land-use changes.
- **Validation**: Confirms semantic invariance on stable terrain while accurately flagging true structural modifications.

---

## 🛠️ Execution & Evaluation Instructions

To run automated evaluation across the benchmark suite:

```bash
# Run all benchmark cases through the LangGraph agent
cd ../AGENTFORSIH
python run_agent.py

# Or evaluate specific benchmark suites via CLI
python satquery_cli.py batch --suite FINAL_CASES/TEST_01_road_vqa
python satquery_cli.py batch --suite FINAL_CASES/TEST_06_bitemporal_change_detection
```

See **[`BENCHMARK_EXECUTION_MATRIX.md`](./BENCHMARK_EXECUTION_MATRIX.md)** and **[`BENCHMARK_GROUND_TRUTHS.json`](./BENCHMARK_GROUND_TRUTHS.json)** for detailed accuracy metrics, mIoU scores, and ground-truth answers.
