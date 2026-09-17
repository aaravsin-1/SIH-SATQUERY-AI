# Optical-SAR Tool — SatQuery AI (PS26167)

Frozen SSL4EO-S12/DeCUR dual-tower ResNet-50 (S1 + S2) → trainable Fusion
Adapter → LoRA-tuned GeoChat-7B. Generates evidence-grounded natural-language
answers about a co-registered optical/SAR image pair, for the "Optical-SAR
tool" slot in the agent controller.

## Why this architecture (read before changing anything)

- **SSL4EO-S12/DeCUR towers stay frozen, not fine-tuned on BigEarthNet.**
  SSL4EO-S12's pretraining corpus is globally distributed (~250k locations,
  many biomes); BigEarthNet-MM is 10 European countries only. Fine-tuning
  the backbone itself on BigEarthNet would narrow it toward a European
  CORINE-style distribution — a bad match for the ISRO/SAC Cartosat-2S/RISAT
  evaluation domain. Only the new adapter + LoRA layers train.
- **BigEarthNet.txt supervises the adapter+LoRA, not the backbone.** Checked
  its generation methodology (arXiv:2603.29630): captions/QA are built from
  ground-truth LULC reference maps via template + LLM augmentation, not from
  a model inspecting pixels. That's valid supervision for both towers (real
  land-cover targets, not one modality's hallucinated description of the
  other), but optical is typically the easier predictor — see modality
  dropout below.
- **Modality dropout (`FusionAdapter`, `modality_dropout_p`, default 0.15
  each direction)** randomly drops one tower's tokens per training step, so
  the LLM can't learn to just ignore the SAR branch.
- **Confidence is a generation-confidence proxy** (mean token probability of
  the generated answer), not a calibrated per-class probability — this is a
  generative model, not a fixed 19-class classifier. If you need the latter
  for the agent controller's structured confidence, consider also running
  `BIFOLD-BigEarthNetv2-0/resnet50-all-v0.1.1` (off-the-shelf, MIT-licensed,
  macro AP 0.72 on BigEarthNet-v2.0) as a cheap second pass and merging both
  — this tool does not do that automatically.

## Setup

```bash
# 1. Python env
python -m venv venv && source venv/bin/activate   # or conda
pip install -r requirements.txt

# 2. GeoChat source (not on PyPI — package name is `geochat`, needed for
#    GeoChatLlamaForCausalLM, tokenizer_image_token, IMAGE_TOKEN_INDEX).
#    MUST install from INSIDE the cloned directory — `pip install -e ./GeoChat`
#    run from outside it can fail with "not a valid editable requirement"
#    depending on your pip/OS (this bit a real run of this project on Windows).
#    MUST use --no-deps — GeoChat's pyproject.toml pins exact 2023-era
#    versions (torch==2.0.1, transformers==4.31.0, peft==0.4.0,
#    deepspeed==0.9.5, ...) that plain PyPI no longer serves for current
#    Python/Windows, and deepspeed in particular is painful to build
#    natively on Windows and isn't needed — our own train_adapter_lora.py
#    doesn't use it. requirements.txt above already installs modern,
#    compatible versions of everything shared (torch, transformers, peft,
#    accelerate, bitsandbytes, timm, einops):
git clone https://github.com/mbzuai-oryx/GeoChat
cd GeoChat && pip install -e . --no-deps && cd ..
# If importing geochat.model later raises ModuleNotFoundError for something
# like gradio/fastapi/scikit-learn — those are only used by GeoChat's own
# demo/web-UI scripts, not the modules this project imports. Just
# `pip install <that package>` (unpinned) rather than matching GeoChat's
# exact old version.

# 3. DeCUR SSL4EO-S12 joint checkpoint
python scripts/download_checkpoints.py --out_dir ./checkpoints
```

GeoChat-7B's own weights (`MBZUAI/geochat-7B`, ~13-14GB) download and cache
automatically the first time any script loads the model — no separate step.

## Data

BigEarthNet.txt has no pixel data — you need the actual imagery separately:

```bash
# Official BigEarthNet-MM v2.0 (S1 ~51GiB + S2 ~59GiB, https://zenodo.org/records/10891137)
# extract both archives, then:

# Sanity check band order/units BEFORE trusting anything downstream —
# BigEarthNet mirrors vary; this prints value ranges so you can eyeball it
python scripts/verify_band_order.py --s2 /path/to/one_s2_patch_band.tif --s1 /path/to/one_s1_patch.tif

# Compute SAR dB normalization stats from your actual data (do NOT skip —
# see data/preprocessing.py for why hardcoded constants aren't used)
python scripts/compute_norm_stats.py --s1_dir /path/to/BigEarthNet-S1 --sample_size 5000

# Filter BigEarthNet.txt (9.6M rows, streamed — no full download) down to
# rows whose patch you actually have locally
python scripts/build_local_index.py \
    --s1_dir /path/to/BigEarthNet-S1 --s2_dir /path/to/BigEarthNet-S2 \
    --out ./data_index/train_index.parquet --max_per_category 2000
```

You do NOT need the full ~110GB — download whatever subset of patches you
have bandwidth/disk for; `build_local_index.py` only keeps rows with local
files present, and per-category capping keeps the resulting training set
from skewing toward whatever you happened to download most of.

## Verify the GeoChat integration BEFORE training

GeoChat internals were checked against its real source (not just docs) while
building this — package name is `geochat` (not `llava`), model class is
`GeoChatLlamaForCausalLM`, `IMAGE_TOKEN_INDEX == -200`. The integration also
does NOT monkeypatch GeoChat's own vision_tower/mm_projector anymore (an
earlier version tried that; GeoChat's `prepare_inputs_labels_for_multimodal`
does shape/type checks on `images` before calling the vision tower, which
crashed on our dict input) — instead `models/multimodal_merge.py` builds
`inputs_embeds` directly and bypasses GeoChat's multimodal merge code
entirely. Still, none of this has been executed end-to-end (no GPU in the
build environment) — run this first:

```bash
python scripts/smoke_test_geochat_shim.py --decur_ckpt ./checkpoints/rn50_ssl4eo-s12_joint_decur_ep100.pth
```

If step 1 fails, your `pip install -e .` likely wasn't run from inside the
cloned GeoChat directory, or `geochat`'s package layout has changed upstream
— check `import geochat; print(geochat.__file__)`. Later steps' assertions
name exactly what mismatched.

## Train

Fill in `configs/default.yaml` (paths marked REQUIRED), then:

```bash
python train_adapter_lora.py --config configs/default.yaml
```

Checkpoints (LoRA adapter + FusionAdapter state dict) save to
`./runs/adapter_lora/step{N}/` every `save_every_steps`, and to `.../final/`
at completion.

## Use the tool

```python
from optical_sar_tool import optical_sar_analyze

result = optical_sar_analyze(
    optical_img_path="path/to/optical.tif",
    sar_img_path="path/to/sar.tif",
    query="Use the optical and SAR images together to identify built-up and water-covered regions.",
)
# {"answer": str, "detected_classes": [...], "confidence": float, "query": str}
```

Defaults point at `./runs/adapter_lora/final/...` and
`./checkpoints/...` — override via kwargs if yours live elsewhere.

## Project structure

```
models/
  ssl4eo_towers.py     frozen DeCUR S1+S2 ResNet-50 dual tower
  fusion_adapter.py     trainable projector + modality dropout
  geochat_wrapper.py    loads GeoChat + LoRA + towers/adapter (no monkeypatching)
  multimodal_merge.py   splices fused vision tokens into text embeddings directly
data/
  preprocessing.py      SAR dB/clip/standardize, optical [0,1] + B10 zero-pad
  bigearthnet_txt_dataset.py   joins BigEarthNet.txt rows to local imagery
scripts/
  download_checkpoints.py     DeCUR checkpoint + sanity check
  verify_band_order.py        eyeball your actual data's layout/units
  compute_norm_stats.py       SAR normalization stats from your data
  build_local_index.py        BigEarthNet.txt filtered to locally-available patches
  smoke_test_geochat_shim.py  RUN BEFORE TRAINING — validates the GeoChat integration
train_adapter_lora.py   training loop
optical_sar_tool.py     the callable tool: optical_sar_analyze(...)
configs/default.yaml    fill in REQUIRED paths before running
```

## Known open items / where to look if something breaks

1. **GeoChat internal API** — confirmed against real source for the pieces
   this project uses (package name, model class, IMAGE_TOKEN_INDEX,
   tokenizer_image_token, prepare_inputs_labels_for_multimodal's shape
   checks), but still not executed end-to-end. `scripts/smoke_test_geochat_shim.py`
   catches any remaining mismatch — its assertions name what to check.
2. **S2 band order** — `data/bigearthnet_txt_dataset.py`'s `S2_BAND_ORDER`
   and the on-disk layout it assumes (one file per band vs. one multi-band
   GeoTIFF) — verify against what your extraction tool actually produced.
3. **SAR units** (linear power vs. pre-converted dB) — `verify_band_order.py`
   tells you which; set `sar_already_db` in `configs/default.yaml`
   accordingly.
4. **Label-masking boundary** in `train_adapter_lora.py::build_labels` — a
   simple prefix-length approach, not byte-verified against GeoChat's own
   `preprocess()` — see that function's docstring.
5. **Batch size > 1 + modality dropout**: `FusionAdapter`'s modality dropout
   draws ONE decision per forward call, shared across the whole batch (see
   its docstring) — `merge_text_and_vision` relies on every row in a batch
   getting the same number of vision tokens N, which holds under this
   design but would break if you change dropout to be per-row independent
   without also generalizing the merge function.
6. **`generate()` with `inputs_embeds`**: `optical_sar_tool.py` assumes HF's
   `generate()` returns ONLY the newly generated tokens in `sequences` when
   called with `inputs_embeds` (no `input_ids` to prepend) — this is
   standard behavior but wasn't executed against your installed
   `transformers` version; if `answer` comes back empty, check that first.
