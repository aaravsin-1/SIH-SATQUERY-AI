"""Build training/val parquets for S2-only GeoChat from BigEarthNet.txt."""
import pandas as pd
import os

df = pd.read_parquet("downloads/bigearthnet_txt/BigEarthNet.txt.parquet")
s2_dirs = set(os.listdir("real_data/BigEarthNet-S2"))

# Filter to local patches, train split
train = df[(df["patch_id"].isin(s2_dirs)) & (df["split"] == "train")].copy()

print("Before balancing:")
print(train["type"].value_counts().to_string())

# Balance: take all captioning (smallest), cap others at 3x captioning count
cap_count = len(train[train["type"] == "captioning"])
balanced_parts = []
for t in train["type"].unique():
    subset = train[train["type"] == t]
    limit = cap_count * 3 if t != "captioning" else len(subset)
    if len(subset) > limit:
        subset = subset.sample(n=limit, random_state=42)
    balanced_parts.append(subset)

balanced = pd.concat(balanced_parts).sample(frac=1, random_state=42).reset_index(drop=True)
print("\nAfter balancing:")
print(balanced["type"].value_counts().to_string())
print(f"\nTotal training samples: {len(balanced)}")

os.makedirs("data_index", exist_ok=True)
balanced.to_parquet("data_index/train_s2_vqa.parquet", index=False)

# Val set: sample 500 per type
val = df[(df["patch_id"].isin(s2_dirs)) & (df["split"] == "validation")].copy()
val_parts = []
for t in val["type"].unique():
    subset = val[val["type"] == t]
    val_parts.append(subset.sample(n=min(500, len(subset)), random_state=42))
val_sample = pd.concat(val_parts).sample(frac=1, random_state=42).reset_index(drop=True)
val_sample.to_parquet("data_index/val_s2_vqa.parquet", index=False)
print(f"\nVal samples: {len(val_sample)}")
print(val_sample["type"].value_counts().to_string())
