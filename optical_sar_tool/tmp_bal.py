import pandas as pd
from collections import Counter

CLASSES = [
    "Urban fabric", "Industrial or commercial units", "Arable land",
    "Permanent crops", "Pastures", "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas", "Broad-leaved forest", "Coniferous forest",
    "Mixed forest", "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub", "Beaches, dunes, sands",
    "Inland wetlands", "Coastal wetlands", "Inland waters", "Marine waters",
]

df = pd.read_parquet('data_index/train_real.parquet')
counts = Counter()
for _, r in df.iterrows():
    lower = str(r['output']).lower()
    for c in CLASSES:
        if c.lower() in lower:
            counts[c] += 1

print(f"Total rows: {len(df)}")
print(f"\nClass distribution:")
for c in CLASSES:
    n = counts.get(c, 0)
    bar = "#" * (n // 20)
    print(f"  {n:>5}  {c:<70} {bar}")
