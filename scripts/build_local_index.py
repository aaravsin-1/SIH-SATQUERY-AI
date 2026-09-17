"""
Filters BigEarthNet.txt (9.6M rows) down to only the rows whose referenced
S1+S2 patch is actually present in your local download, and saves that
filtered subset to disk so BigEarthNetTxtDataset doesn't need to check the
filesystem on every __getitem__ call.

Also applies an optional per-category cap so you don't end up with a
training set wildly skewed toward whatever categories happen to dominate
your downloaded patches' coverage.

Usage:
    python scripts/build_local_index.py \
        --s1_dir /path/to/BigEarthNet-S1 --s2_dir /path/to/BigEarthNet-S2 \
        --out ./data_index/train_index.parquet --max_per_category 2000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.bigearthnet_txt_dataset import _s1_band_paths, _s2_band_paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1_dir", required=True)
    ap.add_argument("--s2_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_per_category", type=int, default=None,
                     help="Cap rows per BigEarthNet.txt `category` field to avoid skew. Omit for no cap.")
    ap.add_argument("--hf_dataset", default="BIFOLD-BigEarthNetv2-0/BigEarthNet.txt")
    ap.add_argument("--hf_split", default="all_data")
    args = ap.parse_args()

    s1_dir, s2_dir = Path(args.s1_dir), Path(args.s2_dir)

    print(f"Streaming {args.hf_dataset} (split={args.hf_split}) — this avoids "
          f"downloading the full 9.6M-row dataset up front; we only keep matches.")
    ds = load_dataset(args.hf_dataset, split=args.hf_split, streaming=True)

    kept_rows = []
    per_category_count: dict[str, int] = {}
    n_seen = 0
    for row in tqdm(ds, desc="scanning BigEarthNet.txt"):
        n_seen += 1
        patch_id, s1_name = row.get("patch_id"), row.get("s1_name")
        if not patch_id or not s1_name:
            continue
        if _s2_band_paths(s2_dir, patch_id) is None:
            continue
        if _s1_band_paths(s1_dir, s1_name) is None:
            continue

        cat = row.get("category", "unknown")
        if args.max_per_category is not None:
            if per_category_count.get(cat, 0) >= args.max_per_category:
                continue
            per_category_count[cat] = per_category_count.get(cat, 0) + 1

        kept_rows.append(row)

    if not kept_rows:
        raise RuntimeError(
            f"Scanned {n_seen} rows, matched 0 against local patches under "
            f"{s1_dir} / {s2_dir}. Check: (a) directory layout matches "
            f"data/bigearthnet_txt_dataset.py's assumed layout — run "
            f"scripts/verify_band_order.py on one real file first, (b) your "
            f"downloaded patches actually overlap with BigEarthNet.txt's "
            f"referenced patch_ids (both are drawn from BigEarthNet-MM, so "
            f"they should, but confirm you downloaded the same version/split)."
        )

    df = pd.DataFrame(kept_rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    print(f"\nScanned {n_seen} rows, kept {len(df)} with local imagery available.")
    print(f"Category distribution:\n{df['category'].value_counts() if 'category' in df else 'n/a'}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
