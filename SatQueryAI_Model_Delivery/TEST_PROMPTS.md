# SatQueryAI — Test Benchmark & Prompts Guide

This document catalogs the test scenes provided in `demo_samples/` along with recommended prompts, expected model answers, and reasoning categories. Use these prompts to verify model capabilities either via CLI (`infer_change.py`), the automated script (`verify_model.py`), or the interactive UI (`app.py`).

---

## Benchmark Test Matrix

| Scene ID | Category | Image Pair | Test Prompt | Expected Answer | Type |
|---|---|---|---|---|---|
| **Scene A** | Urban Housing | `test_sceneA_before.png`<br>`test_sceneA_after.png` | *"Have the areas of buildings changed?"* | **`yes`** | Binary Change |
| **Scene A** | Urban Housing | *(same pair)* | *"Have the areas of water changed?"* | **`no`** | Invariance Control |
| **Scene A** | Urban Housing | *(same pair)* | *"Have the areas of playground changed?"* | **`no`** | Invariance Control |
| **Scene B** | Commercial Expansion | `test_sceneB_before.png`<br>`test_sceneB_after.png` | *"Are there changes in the areas of buildings?"* | **`yes`** | Binary Change |
| **Scene B** | Commercial Expansion | *(same pair)* | *"Has there been any changes in the area of low vegetation?"* | **`yes`** | Semantic Change |
| **Scene B** | Commercial Expansion | *(same pair)* | *"Have the areas of water decreased?"* | **`no`** | Invariance Control |
| **Scene 1** | Dense Urban Development | `scene1_before.png`<br>`scene1_after.png` | *"What type of change is the largest in the post-change image?"* | **`buildings`** | Multi-class Attribution |
| **Scene 1** | Dense Urban Development | *(same pair)* | *"Have the areas of water increased?"* | **`no`** | Invariance Control |
| **Scene 1** | Dense Urban Development | *(same pair)* | *"Did the area of tree change?"* | **`yes`** | Binary Change |
| **Scene C** | Earthwork & Land Clearing | `test_sceneC_before.png`<br>`test_sceneC_after.png` | *"Did the area of tree change?"* | **`yes`** | Binary Change |
| **Scene C** | Earthwork & Land Clearing | *(same pair)* | *"Are there changes in the areas of water?"* | **`no`** | Invariance Control |
| **Scene 2** | Agricultural Transition | `scene2_before.png`<br>`scene2_after.png` | *"Have the areas of low vegetation changed?"* | **`yes`** | Binary Change |

---

## Quick CLI Verification Examples

```bash
# Test Scene A - Building Change (Expect 'yes')
python infer_change.py \
    --t1 demo_samples/test_sceneA_before.png \
    --t2 demo_samples/test_sceneA_after.png \
    --prompt "Have the areas of buildings changed?"

# Test Scene A - Water Invariance (Expect 'no')
python infer_change.py \
    --t1 demo_samples/test_sceneA_before.png \
    --t2 demo_samples/test_sceneA_after.png \
    --prompt "Have the areas of water changed?"

# Test Scene 1 - Largest Semantic Class (Expect 'buildings')
python infer_change.py \
    --t1 demo_samples/scene1_before.png \
    --t2 demo_samples/scene1_after.png \
    --prompt "What type of change is the largest in the post-change image?"
```
