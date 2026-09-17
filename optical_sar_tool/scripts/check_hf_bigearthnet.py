"""
Check available BigEarthNet datasets on HuggingFace.
Try lc-col/bigearthnet which uses HDF5 format (standard).
"""
from datasets import load_dataset

# Try lc-col/bigearthnet (HDF5 format, standard loader)
print("Trying lc-col/bigearthnet...")
try:
    ds = load_dataset("lc-col/bigearthnet", streaming=True)
    print("Splits:", list(ds.keys()))
    example = next(iter(ds[list(ds.keys())[0]]))
    print("Keys:", list(example.keys()))
    for k, v in example.items():
        if isinstance(v, (str, int, float, bool)):
            print(f"  {k}: {repr(v)[:200]}")
        elif isinstance(v, list):
            print(f"  {k}: list len={len(v)}, first={repr(v[0]) if v else 'empty'}")
        elif hasattr(v, 'shape'):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
        elif hasattr(v, 'size'):
            print(f"  {k}: PIL size={v.size}, mode={v.mode}")
        else:
            print(f"  {k}: type={type(v).__name__}, repr={repr(v)[:200]}")
except Exception as e:
    print(f"Failed: {e}")

# Also try danielz01/BigEarthNet-S2-v1.0
print("\nTrying danielz01/BigEarthNet-S2-v1.0...")
try:
    ds2 = load_dataset("danielz01/BigEarthNet-S2-v1.0", streaming=True)
    print("Splits:", list(ds2.keys()))
    example = next(iter(ds2[list(ds2.keys())[0]]))
    print("Keys:", list(example.keys()))
    for k, v in example.items():
        if isinstance(v, (str, int, float, bool)):
            print(f"  {k}: {repr(v)[:200]}")
        elif isinstance(v, list):
            print(f"  {k}: list len={len(v)}, first={repr(v[0]) if v else 'empty'}")
        elif hasattr(v, 'size'):
            print(f"  {k}: PIL size={v.size}, mode={v.mode}")
        else:
            print(f"  {k}: type={type(v).__name__}, repr={repr(v)[:200]}")
except Exception as e:
    print(f"Failed: {e}")
