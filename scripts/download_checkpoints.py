"""
Downloads the DeCUR SSL4EO-S12 joint (S1+S2) ResNet-50 checkpoint. GeoChat's
own weights are NOT downloaded here — `LlavaLlamaForCausalLM.from_pretrained`
in models/geochat_wrapper.py pulls them from the Hugging Face Hub
automatically on first use (~13-14GB for the 7B model) and caches them, same
as any other `transformers` model.

Usage:
    python scripts/download_checkpoints.py --out_dir ./checkpoints
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import requests
from tqdm import tqdm

DECUR_CKPT_URL = (
    "https://huggingface.co/wangyi111/DeCUR/resolve/main/"
    "rn50_ssl4eo-s12_joint_decur_ep100.pth"
)
DECUR_CKPT_FILENAME = "rn50_ssl4eo-s12_joint_decur_ep100.pth"


def download(url: str, dest: Path, chunk_size: int = 1 << 20):
    if dest.exists():
        print(f"Already exists, skipping: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                f.write(chunk)
                pbar.update(len(chunk))
    tmp.rename(dest)
    print(f"Downloaded: {dest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./checkpoints")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    dest = out_dir / DECUR_CKPT_FILENAME
    download(DECUR_CKPT_URL, dest)

    # Quick structural sanity check — confirms the file is a real torch
    # checkpoint with the expected dual-tower key prefixes before you sink
    # time into anything downstream (see models/ssl4eo_towers.py).
    import torch
    raw = torch.load(dest, map_location="cpu", weights_only=False)
    state_dict = raw.get("state_dict", raw)
    keys = list(state_dict.keys())
    has_b1 = any("backbone_1" in k for k in keys)
    has_b2 = any("backbone_2" in k for k in keys)
    print(f"Checkpoint has {len(keys)} keys. backbone_1 (S1) present: {has_b1}, "
          f"backbone_2 (S2) present: {has_b2}")
    if not (has_b1 and has_b2):
        print(
            "WARNING: expected keys prefixed 'backbone_1'/'backbone_2' not "
            "both found. The checkpoint layout may have changed upstream — "
            "inspect `keys` above and update "
            "models/ssl4eo_towers.py::_remap_decur_state_dict accordingly "
            "before trusting anything downstream."
        )
    print(f"\nGeoChat-7B weights are NOT downloaded by this script — they "
          f"pull automatically (and cache) the first time you run "
          f"scripts/smoke_test_geochat_shim.py or train_adapter_lora.py.")


if __name__ == "__main__":
    main()
