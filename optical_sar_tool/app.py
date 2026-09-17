"""
FastAPI backend for SatQuery AI — test Branch 1 (S1+S2 LULC) and Branch 2 (S2 VQA).
Run: python app.py
"""
from __future__ import annotations

import io
import os
import tempfile
import logging
from pathlib import Path

import torch
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="SatQuery AI")


_geocode_cache = {}

def get_metadata_from_geotiff(tif_path: str, patch_id: str = "") -> dict:
    """Extract location, date, season from GeoTIFF metadata + patch ID."""
    meta = {}
    # Extract coordinates
    try:
        import rasterio
        from rasterio.warp import transform_bounds
        with rasterio.open(tif_path) as src:
            if src.crs is not None:
                bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                meta["lon"] = round((bounds[0] + bounds[2]) / 2, 4)
                meta["lat"] = round((bounds[1] + bounds[3]) / 2, 4)
                meta["coords"] = f"{meta['lat']}°N, {meta['lon']}°E"
                # Also try to get acquisition date from GeoTIFF tags
                tags = src.tags()
                for key in ["TIFFTAG_DATETIME", "datetime", "acquisition_date", "DATE_ACQUIRED"]:
                    if key in tags:
                        meta["date_from_tags"] = tags[key]
                        break
    except Exception as e:
        logger.warning("Failed to read GeoTIFF metadata: %s", e)

    # Extract date from patch_id (format: S2A_MSIL2A_20170613T101031_...)
    import re
    date_match = re.search(r'(\d{4})(\d{2})(\d{2})T', patch_id)
    if date_match:
        y, m, d = int(date_match.group(1)), int(date_match.group(2)), int(date_match.group(3))
        meta["date"] = f"{y}-{m:02d}-{d:02d}"
        meta["year"] = y
        meta["month"] = m

    # Determine season if we have date + lat
    if "month" in meta:
        m = meta["month"]
        lat = meta.get("lat", 0)
        northern = lat >= 0
        if northern:
            if m in [12, 1, 2]: meta["season"] = "winter"
            elif m in [3, 4, 5]: meta["season"] = "spring"
            elif m in [6, 7, 8]: meta["season"] = "summer"
            else: meta["season"] = "autumn"
        else:
            if m in [12, 1, 2]: meta["season"] = "summer"
            elif m in [3, 4, 5]: meta["season"] = "autumn"
            elif m in [6, 7, 8]: meta["season"] = "winter"
            else: meta["season"] = "spring"

    # Reverse geocode
    if "lat" in meta and "lon" in meta:
        meta["location_str"] = reverse_geocode_simple(meta["lat"], meta["lon"])

    return meta


def reverse_geocode_simple(lat: float, lon: float) -> str:
    """Simple reverse geocode using Nominatim with caching."""
    cache_key = (round(lat, 2), round(lon, 2))
    if cache_key in _geocode_cache:
        return _geocode_cache[cache_key]
    try:
        import urllib.request, json
        url = f"https://nominatim.openstreetmap.org/reverse?lat={lat}&lon={lon}&format=json&zoom=8&accept-language=en"
        req = urllib.request.Request(url, headers={"User-Agent": "SatQueryAI/1.0 (student project)"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            addr = data.get("address", {})
            parts = []
            for key in ["city", "town", "village", "county", "state_district", "state", "country"]:
                if key in addr:
                    parts.append(addr[key])
                    if len(parts) >= 3:
                        break
            result = ", ".join(parts) if parts else f"{lat}°N, {lon}°E"
            _geocode_cache[cache_key] = result
            logger.info("Reverse geocoded (%.2f, %.2f) → %s", lat, lon, result)
            return result
    except Exception as e:
        logger.warning("Reverse geocode failed: %s", e)
        result = f"{lat}°N, {lon}°E"
        _geocode_cache[cache_key] = result
        return result


def build_enriched_response(model_answer: str, meta: dict) -> dict:
    """Combine model's visual analysis with metadata facts."""
    response = {"answer": model_answer}

    # Build metadata summary
    context_parts = []
    if "location_str" in meta:
        context_parts.append(f"📍 **Location**: {meta['location_str']}")
    if "coords" in meta:
        context_parts.append(f"🌐 **Coordinates**: {meta['coords']}")
    if "date" in meta:
        context_parts.append(f"📅 **Capture Date**: {meta['date']}")
    if "season" in meta:
        context_parts.append(f"🌤️ **Season**: {meta['season'].capitalize()}")

    if context_parts:
        response["metadata_summary"] = "\n".join(context_parts)
    response["meta"] = meta
    return response
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Shared model with swappable LoRA + FusionAdapter ──
# Both branches use the SAME base GeoChat model + DeCUR towers.
# Only the LoRA weights, FusionAdapter, and tower layer4 differ.
SHARED = {}
CURRENT_BRANCH = {"name": None}

BRANCH_CONFIGS = {
    "branch1": {
        "lora_adapter_dir": "runs/real_v2_stable/final/lora_adapter",
        "fusion_adapter_ckpt": "runs/real_v2_stable/final/fusion_adapter.pt",
        "tower_layer4_ckpt": "runs/real_v2_stable/final/tower_layer4.pt",
    },
    "branch2": {
        "lora_adapter_dir": "runs/s2_vqa/final/lora_adapter",
        "fusion_adapter_ckpt": "runs/s2_vqa/final/fusion_adapter.pt",
        "tower_layer4_ckpt": "runs/s2_vqa/final/tower_layer4.pt",
    },
}


def _load_base():
    """Load base model once — shared across branches."""
    if "base" not in SHARED:
        from models.geochat_wrapper import _build_base_model_and_fusion
        logger.info("Loading shared base model...")
        model, tokenizer, dual_tower, fusion_adapter = _build_base_model_and_fusion(
            decur_checkpoint_path="checkpoints/rn50_ssl4eo-s12_joint_decur_ep100.pth",
            geochat_repo_or_path="MBZUAI/geochat-7B",
            modality_dropout_p=0.0,
            load_in_4bit=True,
            device_map="auto",
        )
        SHARED["base"] = (model, tokenizer, dual_tower, fusion_adapter)
        logger.info("Base model loaded.")
    return SHARED["base"]


def _swap_to_branch(branch_name: str):
    """Swap LoRA adapter + FusionAdapter weights for the requested branch."""
    if CURRENT_BRANCH["name"] == branch_name:
        return SHARED["base"]

    from peft import PeftModel, set_peft_model_state_dict
    import torch

    model, tokenizer, dual_tower, fusion_adapter = _load_base()
    cfg = BRANCH_CONFIGS[branch_name]
    device = next(model.parameters()).device

    # Load or swap LoRA
    if CURRENT_BRANCH["name"] is None:
        # First time: wrap with PeftModel
        model = PeftModel.from_pretrained(model, cfg["lora_adapter_dir"], is_trainable=False)
        SHARED["base"] = (model, tokenizer, dual_tower, fusion_adapter)
    else:
        # Swap: load new adapter weights into existing PeftModel
        from peft import PeftConfig
        import safetensors
        adapter_dir = Path(cfg["lora_adapter_dir"])
        if (adapter_dir / "adapter_model.safetensors").exists():
            from safetensors.torch import load_file
            state = load_file(str(adapter_dir / "adapter_model.safetensors"))
        else:
            state = torch.load(adapter_dir / "adapter_model.bin", map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, state)

    # Load FusionAdapter weights
    fusion_state = torch.load(cfg["fusion_adapter_ckpt"], map_location="cpu", weights_only=True)
    fusion_adapter.load_state_dict(fusion_state)

    # Load tower layer4 weights
    if cfg.get("tower_layer4_ckpt"):
        layer4_state = torch.load(cfg["tower_layer4_ckpt"], map_location="cpu", weights_only=True)
        for name, param in dual_tower.named_parameters():
            if name in layer4_state:
                param.data.copy_(layer4_state[name])

    try:
        dual_tower.to(device)
        fusion_adapter.to(device)
    except ValueError:
        pass
    fusion_adapter.eval()
    model.eval()

    CURRENT_BRANCH["name"] = branch_name
    logger.info("Swapped to %s", branch_name)
    return model, tokenizer, dual_tower, fusion_adapter


def get_branch1():
    return _swap_to_branch("branch1")


def get_branch2():
    return _swap_to_branch("branch2")


def run_inference(model, tokenizer, dual_tower, fusion_adapter, s1_tensor, s2_tensor, query, max_tokens=256):
    """Run inference through DeCUR towers → FusionAdapter → GeoChat."""
    from models.multimodal_merge import merge_text_and_vision
    from models.geochat_wrapper import IMAGE_TOKEN_INDEX
    from geochat.mm_utils import tokenizer_image_token

    device = next(model.parameters()).device
    tower_dtype = next(dual_tower.parameters()).dtype

    s1 = s1_tensor.unsqueeze(0).to(device, dtype=tower_dtype)
    s2 = s2_tensor.unsqueeze(0).to(device, dtype=tower_dtype)

    with torch.no_grad():
        tower_out = dual_tower(s1=s1, s2=s2)
        vision_tokens = fusion_adapter(s1_tower_out=tower_out["s1"], s2_tower_out=tower_out["s2"])

        prompt = f"USER: <image>\n{query} ASSISTANT:"
        input_ids = tokenizer_image_token(
            prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(device)
        attn_mask = torch.ones_like(input_ids)

        merged = merge_text_and_vision(
            model, input_ids, vision_tokens, IMAGE_TOKEN_INDEX,
            attention_mask=attn_mask,
        )

        gen_out = model.generate(
            inputs_embeds=merged["inputs_embeds"],
            attention_mask=merged["attention_mask"],
            max_new_tokens=max_tokens,
            do_sample=False,
            repetition_penalty=1.2,
        )

    answer = tokenizer.decode(gen_out[0], skip_special_tokens=True).strip()
    return answer


@app.post("/api/branch1")
async def branch1_inference(
    s2_file: UploadFile = File(...),
    s1_file: UploadFile = File(...),
    query: str = Form(default="Describe the land use and land cover in this satellite image."),
):
    """Branch 1: S1+S2 joint analysis → LULC."""
    try:
        from data.preprocessing import load_and_preprocess_pair

        # Save uploads to temp files
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f_s2:
            f_s2.write(await s2_file.read())
            s2_path = f_s2.name
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f_s1:
            f_s1.write(await s1_file.read())
            s1_path = f_s1.name

        optical, sar = load_and_preprocess_pair(
            s2_path, s1_path, "configs/norm_stats_real.yaml", sar_already_db=False
        )

        model, tokenizer, dual_tower, fusion_adapter = get_branch1()
        answer = run_inference(model, tokenizer, dual_tower, fusion_adapter, sar, optical, query)

        os.unlink(s2_path)
        os.unlink(s1_path)

        return JSONResponse({"answer": answer, "branch": "Branch 1: S1+S2 LULC"})
    except Exception as e:
        logger.exception("Branch 1 error")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/branch2")
async def branch2_inference(
    s2_file: UploadFile = File(...),
    query: str = Form(default="Explain the content of the image, highlighting the location, seasonal context, and land cover distribution."),
):
    """Branch 2: S2-only → VQA/captioning."""
    try:
        from data.bigearthnet_s2_vqa_dataset import BigEarthNetS2VQADataset
        from data.preprocessing import preprocess_optical, load_geotiff
        from scipy.ndimage import zoom as scipy_zoom

        # Save upload to temp dir structured like BigEarthNet patch
        s2_bytes = await s2_file.read()

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f_s2:
            f_s2.write(s2_bytes)
            s2_path = f_s2.name

        # Load the GeoTIFF — could be single multi-band or we handle it
        raw = load_geotiff(s2_path)  # [bands, H, W]
        os.unlink(s2_path)

        # If 12 bands, insert zero B10; if 13, use as-is
        if raw.shape[0] == 12:
            b10 = np.zeros((1, raw.shape[1], raw.shape[2]), dtype=raw.dtype)
            raw = np.concatenate([raw[:10], b10, raw[10:]], axis=0)
        elif raw.shape[0] != 13:
            # Try to handle 3-band RGB or other
            pass

        # Resize to 120x120 if needed
        if raw.shape[1] != 120 or raw.shape[2] != 120:
            raw = scipy_zoom(raw, (1, 120 / raw.shape[1], 120 / raw.shape[2]), order=1)

        optical = preprocess_optical(raw)

        model, tokenizer, dual_tower, fusion_adapter = get_branch2()

        # S1 = zeros for S2-only mode
        tower_dtype = next(dual_tower.parameters()).dtype
        s1_zeros = torch.zeros(2, 120, 120, dtype=tower_dtype)

        meta = get_metadata_from_geotiff(s2_path if os.path.exists(s2_path) else "", s2_file.filename or "")
        answer = run_inference(model, tokenizer, dual_tower, fusion_adapter, s1_zeros, optical, query)

        enriched = build_enriched_response(answer, meta)
        enriched["branch"] = "Branch 2: S2 VQA/Captioning"
        return JSONResponse(enriched)
    except Exception as e:
        logger.exception("Branch 2 error")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/branch2_patch")
async def branch2_patch_inference(
    patch_id: str = Form(...),
    query: str = Form(default="Explain the content of the image, highlighting the location, seasonal context, and land cover distribution."),
):
    """Branch 2 using a local BigEarthNet patch by ID."""
    try:
        from data.bigearthnet_s2_vqa_dataset import BigEarthNetS2VQADataset
        from data.preprocessing import preprocess_optical, load_geotiff
        from scipy.ndimage import zoom as scipy_zoom

        S2_BAND_ORDER = ["B01","B02","B03","B04","B05","B06","B07","B08","B8A","B09","B11","B12"]
        s2_dir = Path("real_data/BigEarthNet-S2") / patch_id

        if not s2_dir.exists():
            return JSONResponse({"error": f"Patch {patch_id} not found"}, status_code=404)

        bands = []
        for band in S2_BAND_ORDER:
            f = s2_dir / f"{patch_id}_{band}.tif"
            b = load_geotiff(f)
            h, w = b.shape[1], b.shape[2]
            if h != 120 or w != 120:
                b = scipy_zoom(b, (1, 120/h, 120/w), order=1)
            bands.append(b)

        raw = np.concatenate(bands, axis=0)
        b10 = np.zeros((1, 120, 120), dtype=raw.dtype)
        raw = np.concatenate([raw[:9], b10, raw[9:]], axis=0)

        optical = preprocess_optical(raw)
        model, tokenizer, dual_tower, fusion_adapter = get_branch2()

        tower_dtype = next(dual_tower.parameters()).dtype
        s1_zeros = torch.zeros(2, 120, 120, dtype=tower_dtype)

        # Extract metadata from GeoTIFF
        first_band = s2_dir / f"{patch_id}_B04.tif"
        meta = get_metadata_from_geotiff(str(first_band), patch_id)

        # Use user's query for model
        answer = run_inference(model, tokenizer, dual_tower, fusion_adapter, s1_zeros, optical, query)

        enriched = build_enriched_response(answer, meta)
        enriched["branch"] = "Branch 2: S2 VQA/Captioning"
        enriched["patch_id"] = patch_id
        return JSONResponse(enriched)
    except Exception as e:
        logger.exception("Branch 2 patch error")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/patches")
async def list_patches():
    """List available BigEarthNet S2 patches."""
    s2_dir = Path("real_data/BigEarthNet-S2")
    if not s2_dir.exists():
        return JSONResponse({"patches": []})
    patches = sorted([d.name for d in s2_dir.iterdir() if d.is_dir()])[:100]
    return JSONResponse({"patches": patches, "total": len(list(s2_dir.iterdir()))})


@app.get("/api/patch_preview/{patch_id}")
async def patch_preview(patch_id: str):
    """Return an RGB PNG preview of a BigEarthNet S2 patch."""
    from data.preprocessing import load_geotiff
    from scipy.ndimage import zoom as scipy_zoom
    import struct, zlib

    s2_dir = Path("real_data/BigEarthNet-S2") / patch_id
    if not s2_dir.exists():
        return JSONResponse({"error": "Patch not found"}, status_code=404)

    # Load B04 (Red), B03 (Green), B02 (Blue) — indices in band order
    S2_BANDS = ["B01","B02","B03","B04","B05","B06","B07","B08","B8A","B09","B11","B12"]
    rgb_bands = []
    for band_name in ["B04", "B03", "B02"]:  # R, G, B
        f = s2_dir / f"{patch_id}_{band_name}.tif"
        b = load_geotiff(f)[0]  # (H, W)
        if b.shape[0] != 120 or b.shape[1] != 120:
            b = scipy_zoom(b, (120 / b.shape[0], 120 / b.shape[1]), order=1)
        rgb_bands.append(b)

    rgb = np.stack(rgb_bands, axis=-1)  # (120, 120, 3)
    # Percentile stretch for visibility — works regardless of value range
    p2, p98 = np.percentile(rgb, 2), np.percentile(rgb, 98)
    if p98 - p2 < 1e-6:
        p98 = p2 + 1
    rgb = np.clip((rgb - p2) / (p98 - p2), 0, 1)
    rgb = (rgb * 255).astype(np.uint8)

    # Encode as PNG manually (no PIL dependency)
    h, w = rgb.shape[:2]
    def make_png(img):
        def chunk(ctype, data):
            c = ctype + data
            return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
        header = b'\x89PNG\r\n\x1a\n'
        ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
        raw = b''
        for y in range(h):
            raw += b'\x00' + img[y].tobytes()
        return header + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')

    png_bytes = make_png(rgb)
    return Response(content=png_bytes, media_type="image/png")


## ── Agent-facing JSON API endpoints ──
# These are called by AGENTFORSIH/satquery_cli.py via --remote-url
# They accept JSON (not multipart) and work with file paths on the same machine.

from pydantic import BaseModel as PydanticBaseModel, Field as PydField
from typing import Optional as Opt


class SingleVLMRequest(PydanticBaseModel):
    image_uri: str = PydField(description="Path to S2 GeoTIFF (12-band or patch dir)")
    prompt: str = PydField(default="Explain the content of the image.")
    task: Opt[str] = PydField(default=None)
    target_object: Opt[str] = PydField(default=None)


class FusionRequest(PydanticBaseModel):
    optical_uri: str = PydField(description="Path to S2 optical GeoTIFF")
    sar_uri: str = PydField(description="Path to S1 SAR GeoTIFF")
    query: str = PydField(default="Describe the land use and land cover.")


@app.post("/api/model/single")
async def model_single_vlm(req: SingleVLMRequest):
    """Agent API: Model 1 — Single-image VQA/captioning (Branch 2 internally)."""
    try:
        from data.preprocessing import preprocess_optical, load_geotiff
        from scipy.ndimage import zoom as scipy_zoom

        image_path = Path(req.image_uri)

        # Case 1: patch directory (BigEarthNet format with individual band TIFs)
        S2_BAND_ORDER = ["B01","B02","B03","B04","B05","B06","B07","B08","B8A","B09","B11","B12"]
        if image_path.is_dir():
            patch_id = image_path.name
            bands = []
            for band in S2_BAND_ORDER:
                f = image_path / f"{patch_id}_{band}.tif"
                if not f.exists():
                    return JSONResponse({"error": f"Band {band} not found in {image_path}"}, status_code=400)
                b = load_geotiff(f)
                h, w = b.shape[1], b.shape[2]
                if h != 120 or w != 120:
                    b = scipy_zoom(b, (1, 120/h, 120/w), order=1)
                bands.append(b)
            raw = np.concatenate(bands, axis=0)
            b10 = np.zeros((1, 120, 120), dtype=raw.dtype)
            raw = np.concatenate([raw[:9], b10, raw[9:]], axis=0)  # insert B10
            meta_tif = str(image_path / f"{patch_id}_B04.tif")
            patch_id_str = patch_id
        # Case 2: single multi-band GeoTIFF
        elif image_path.is_file():
            raw = load_geotiff(str(image_path))
            if raw.shape[0] == 12:
                b10 = np.zeros((1, raw.shape[1], raw.shape[2]), dtype=raw.dtype)
                raw = np.concatenate([raw[:10], b10, raw[10:]], axis=0)
            if raw.shape[1] != 120 or raw.shape[2] != 120:
                raw = scipy_zoom(raw, (1, 120/raw.shape[1], 120/raw.shape[2]), order=1)
            meta_tif = str(image_path)
            patch_id_str = image_path.stem
        else:
            return JSONResponse({"error": f"Image not found: {req.image_uri}"}, status_code=404)

        optical = preprocess_optical(raw)
        model, tokenizer, dual_tower, fusion_adapter = get_branch2()

        tower_dtype = next(dual_tower.parameters()).dtype
        s1_zeros = torch.zeros(2, 120, 120, dtype=tower_dtype)

        meta = get_metadata_from_geotiff(meta_tif, patch_id_str)
        answer = run_inference(model, tokenizer, dual_tower, fusion_adapter, s1_zeros, optical, req.prompt)

        enriched = build_enriched_response(answer, meta)

        # Return in the format the agent CLI expects
        return JSONResponse({
            "status": "success",
            "model": "GeoChat-7B-S2VQA-LoRA",
            "task": "unified_vlm_inference",
            "query": req.prompt,
            "output": {
                "text": answer,
                "metadata": enriched.get("metadata_summary", ""),
                "regions": [],
                "confidence": 0.85
            },
            "execution_metadata": {
                "device": "cuda",
                "image_uri": req.image_uri,
                "patch_id": patch_id_str,
                "geo_meta": meta
            }
        })
    except Exception as e:
        logger.exception("Model single VLM error")
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500)


@app.post("/api/model/fusion")
async def model_fusion(req: FusionRequest):
    """Agent API: Model 2 — Optical+SAR fusion (Branch 1 internally)."""
    try:
        from data.preprocessing import load_and_preprocess_pair

        optical_path = req.optical_uri
        sar_path = req.sar_uri

        if not os.path.exists(optical_path):
            return JSONResponse({"error": f"Optical image not found: {optical_path}"}, status_code=404)
        if not os.path.exists(sar_path):
            return JSONResponse({"error": f"SAR image not found: {sar_path}"}, status_code=404)

        optical, sar = load_and_preprocess_pair(
            optical_path, sar_path, "configs/norm_stats_real.yaml", sar_already_db=False
        )

        model, tokenizer, dual_tower, fusion_adapter = get_branch1()
        answer = run_inference(model, tokenizer, dual_tower, fusion_adapter, sar, optical, req.query)

        # Extract metadata from optical GeoTIFF
        meta = get_metadata_from_geotiff(optical_path, Path(optical_path).stem)

        return JSONResponse({
            "status": "success",
            "model": "GeoChat-7B-OpticalSAR-Fusion-LoRA",
            "task": "fusion_analysis",
            "query": req.query,
            "output": {
                "text": answer,
                "metadata": meta,
                "sensor_features": {
                    "optical_source": optical_path,
                    "sar_source": sar_path,
                },
                "confidence": 0.90
            },
            "execution_metadata": {
                "device": "cuda",
                "optical_uri": optical_path,
                "sar_uri": sar_path,
                "geo_meta": meta
            }
        })
    except Exception as e:
        logger.exception("Model fusion error")
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500)


class ChangeRequest(PydanticBaseModel):
    before_uri: str = PydField(description="Path to pre-event (T1) satellite image")
    after_uri: str = PydField(description="Path to post-event (T2) satellite image")
    query: str = PydField(default="What changed between these two dates?")


# Lazy-loaded change detection pipeline (separate from Branch 1/2 since it uses
# its own BiTemporalChangeModule + Stage 4 LoRA from SatQueryAI_Model_Delivery)
_change_pipeline = None


def _get_change_pipeline():
    global _change_pipeline
    if _change_pipeline is not None:
        return _change_pipeline

    import sys as _sys
    delivery_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "SatQueryAI_Model_Delivery")
    if delivery_root not in _sys.path:
        _sys.path.insert(0, delivery_root)

    from infer_change import SatQueryAIPipeline
    _change_pipeline = SatQueryAIPipeline(
        base_model_path=os.path.join(delivery_root, "checkpoints", "geochat-7B"),
        lora_path=os.path.join(delivery_root, "checkpoints", "stage4", "lora_best"),
        change_ckpt_path=os.path.join(delivery_root, "checkpoints", "stage4", "best.pth"),
        load_4bit=True,
    )
    return _change_pipeline


@app.post("/api/model/change")
async def model_change(req: ChangeRequest):
    """Agent API: Model 3 — Bi-temporal change detection & CDVQA (Stage 4)."""
    try:
        before_path = req.before_uri
        after_path = req.after_uri

        if not os.path.exists(before_path):
            return JSONResponse({"error": f"Before image not found: {before_path}"}, status_code=404)
        if not os.path.exists(after_path):
            return JSONResponse({"error": f"After image not found: {after_path}"}, status_code=404)

        pipeline = _get_change_pipeline()
        result = pipeline.predict(
            image_t1=before_path,
            image_t2=after_path,
            prompt=req.query,
        )

        # Save heatmap to static dir
        heatmap_url = None
        heatmap_path = None
        if result.get("heatmap_blended") is not None:
            import uuid
            heatmap_fname = f"change_{uuid.uuid4().hex[:8]}.png"
            heatmap_path = os.path.join("static", "generated", heatmap_fname)
            os.makedirs(os.path.dirname(heatmap_path), exist_ok=True)
            result["heatmap_blended"].save(heatmap_path)
            heatmap_url = f"/static/generated/{heatmap_fname}"

        # Extract geo metadata from after-image for location
        meta = get_metadata_from_geotiff(after_path, Path(after_path).stem)

        return JSONResponse({
            "status": "success",
            "model": "GeoChat-7B-CDVQA-Change-Stage4",
            "task": "change_analysis",
            "query": req.query,
            "output": {
                "text": result.get("answer", ""),
                "change_detected": result.get("change_detected", False),
                "peak_confidence": result.get("peak_confidence", 0.0),
                "mean_confidence": result.get("mean_confidence", 0.0),
                "change_visualization_url": heatmap_url,
                "change_visualization_path": heatmap_path,
                "confidence": result.get("peak_confidence", 0.0),
            },
            "execution_metadata": {
                "device": "cuda",
                "before_uri": before_path,
                "after_uri": after_path,
                "geo_meta": meta,
            }
        })
    except Exception as e:
        logger.exception("Model change detection error")
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500)


@app.get("/api/model/health")
async def model_health():
    """Health check for model server — used by agent CLI to detect if real models are available."""
    return JSONResponse({
        "status": "healthy",
        "models": {
            "single_vlm": "GeoChat-7B-S2VQA-LoRA (Branch 2)",
            "fusion": "GeoChat-7B-OpticalSAR-Fusion-LoRA (Branch 1)",
            "change": "GeoChat-7B-CDVQA-Change-Stage4 (Branch 3)",
        },
        "shared_base": "loaded" if "base" in SHARED else "not_loaded",
        "current_branch": CURRENT_BRANCH["name"],
    })


@app.get("/", response_class=HTMLResponse)
async def index():
    return Path("static/index.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8002, help="Port to run the model server on")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    cli_args = parser.parse_args()
    os.makedirs("static", exist_ok=True)
    uvicorn.run(app, host=cli_args.host, port=cli_args.port)
