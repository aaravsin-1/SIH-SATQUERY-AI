import pandas as pd
df = pd.read_parquet('data_index/train_balanced.parquet')

# Show rare classes
for cls in ['Coastal wetlands', 'Marine waters', 'Beaches, dunes, sands', 'Agro-forestry areas']:
    subset = df[df['category'] == cls]
    unique_patches = subset['patch_id'].nunique()
    print(f'=== {cls} ===')
    print(f'Rows: {len(subset)}, Unique patches: {unique_patches}')
    for _, r in subset.head(3).iterrows():
        pid = r['patch_id']
        q = r['input']
        a = r['output'][:200]
        print(f'  Patch: {pid}')
        print(f'  Q: {q}')
        print(f'  A: {a}')
        print()

# Show well-represented classes
print('\n')
for cls in ['Pastures', 'Urban fabric', 'Inland waters']:
    subset = df[df['category'] == cls]
    unique_patches = subset['patch_id'].nunique()
    print(f'=== {cls} ===')
    print(f'Rows: {len(subset)}, Unique patches: {unique_patches}')
    for _, r in subset.head(2).iterrows():
        pid = r['patch_id']
        q = r['input']
        a = r['output'][:200]
        print(f'  Patch: {pid}')
        print(f'  Q: {q}')
        print(f'  A: {a}')
        print()

# Summary
print('\n=== SUMMARY ===')
print(f'Total rows: {len(df)}')
print(f'Unique patches: {df["patch_id"].nunique()}')
print(f'Classes: {df["category"].nunique()}')
print()
for cls in df['category'].value_counts().index:
    sub = df[df['category'] == cls]
    print(f'  {cls:<75} {len(sub):>4} rows, {sub["patch_id"].nunique():>5} unique patches')
