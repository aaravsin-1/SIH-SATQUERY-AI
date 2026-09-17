# SatQuery AI — Official Benchmark & Showcase Evaluation Suite (`FINAL_CASES`)

This directory contains curated showcase cases designed for live jury demonstrations, evaluator testing, and rigorous scientific verification. All cases feature **100% verified out-of-sample** or **fresh live satellite imagery** naturally excluded from model training partitions.

---

## 01. Cross-Modal Optical + SAR Fusion (`01_OPTICAL_SAR_FUSION`)

Demonstrating the physical superiority of **C-Band Synthetic Aperture Radar (SAR)** when combined with multispectral optical data under extreme cloud cover, monsoon storms, and atmospheric haze.

Every case includes a **3-Way Verification Stitch** (`verification_3way_comparison.png`) allowing evaluators to compare:
1. **Cloudy Optical**: Impenetrable cloud deck / 0% ground visibility.
2. **Sentinel-1 SAR**: Active microwave radar penetrating the clouds.
3. **Clear Day Ground Truth**: Real sunny-day Sentinel-2 optical imagery of the exact same bounding box verifying every detected road, waterway, and structure.

---

### Master Coordinate & Ground Truth Verification Index

| Case ID | Location / Landmark | Exact WGS84 Coordinates | Live Map Verification | Clear Reference Scene | Optical Condition | SAR Advantage |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CASE_01** | **Vasai Creek / Mumbai Northern Coast**, Maharashtra, India | **`19.385310° N, 72.666141° E`** | [Google Maps](https://www.google.com/maps?q=19.385310,72.666141) \| [OpenStreetMap](https://www.openstreetmap.org/?mlat=19.385310&mlon=72.666141#map=15/19.385310/72.666141) | `S2B_42QZG_20260411` (0.77% clouds) | Dense monsoon cumulus deck (>75% clouds, 0% ground visibility) | Resolves high double-bounce dihedral urban facades (+17.13 dB VV) and coastal waterline |
| **CASE_02** | **Blessington Reservoir / Wicklow Wetlands**, Ireland | **`53.000281° N, -6.409977° W`** | [Google Maps](https://www.google.com/maps?q=53.000281,-6.409977) \| [OpenStreetMap](https://www.openstreetmap.org/?mlat=53.000281&mlon=-6.409977#map=15/53.000281/-6.409977) | `S2C_29UPU_20260713` (1.33% clouds) | Heavy atmospheric aerosol haze & diffuse saturation | Isolates vegetative volume scattering and open drainage specular return (-19.14 dB) |
| **CASE_03** | **Brahmaputra Floodplain (Sonitpur)**, Assam, India | **`26.626068° N, 92.546522° E`** | [Google Maps](https://www.google.com/maps?q=26.626068,92.546522) \| [OpenStreetMap](https://www.openstreetmap.org/?mlat=26.626068&mlon=92.546522#map=15/26.626068/92.546522) | `S2C_46RDQ_20260303` (0.23% clouds) | 86.7% deep monsoon storm cloud deck (Sept 2026) | Penetrates storm clouds, revealing braided river channels, flood inundation & levees |
| **CASE_04** | **Ponnani Estuary / Tirur Coastal Backwaters**, Kerala, India | **`10.848679° N, 75.920373° E`** | [Google Maps](https://www.google.com/maps?q=10.848679,75.920373) \| [OpenStreetMap](https://www.openstreetmap.org/?mlat=10.848679&mlon=75.920373#map=15/10.848679/75.920373) | `S2C_43PEM_20260410` (3.34% clouds) | 75.3% monsoon overcast (Sept 2026) | Cuts through clouds to map coastal lagoons, water surface roughness, and urban fabric |

---

### Folder Architecture Per Case

```text
CASE_XX_.../
├── input_1_optical_*.tif               # Raw Multi-Band Sentinel-2 GeoTIFF
├── input_2_sar_*.tif                   # Dual-Polarization (VV/VH) Sentinel-1 SAR GeoTIFF
├── preview_1_optical_*.png             # Visual PNG showing impenetrable cloud cover
├── preview_2_sar_*.png                 # Visual PNG showing sub-cloud microwave radar details
├── preview_3_clear_ground_truth.png    # Crystal-clear sunny optical acquisition (<2% clouds)
├── verification_3way_comparison.png    # Side-by-side verification stitch (Cloudy vs SAR vs Clear)
├── fusion_overlay_evidence.png         # DeCUR Specialist Fused Evidence Map with live metrics
├── query.txt                           # Copy-paste demonstration query for chat or CLI
└── case_info.json                      # Complete coordinates, map links, and metadata
```
