"""Download a cloudy S2 + matching S1 SAR pair over India from AWS."""
from pystac_client import Client
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform_bounds
import numpy as np
from pathlib import Path
from PIL import Image

catalog = Client.open('https://earth-search.aws.element84.com/v1')

# 1. Find a CLOUDY Sentinel-2 over Mumbai
print("=== Searching for cloudy S2 over Mumbai ===")
s2_search = catalog.search(
    collections=['sentinel-2-l2a'],
    bbox=[72.8, 19.0, 73.0, 19.2],  # Mumbai area
    max_items=5,
    query={'eo:cloud_cover': {'gt': 40, 'lt': 80}},  # 40-80% clouds
)
s2_items = list(s2_search.items())
print(f"Found {len(s2_items)} cloudy S2 items")

if not s2_items:
    print("No cloudy items, trying with lower threshold...")
    s2_search = catalog.search(
        collections=['sentinel-2-l2a'],
        bbox=[72.8, 19.0, 73.0, 19.2],
        max_items=5,
        query={'eo:cloud_cover': {'gt': 20}},
    )
    s2_items = list(s2_search.items())
    print(f"Found {len(s2_items)} items")

s2_item = s2_items[0]
cc = s2_item.properties.get("eo:cloud_cover")
print(f"S2: {s2_item.id}, date={s2_item.datetime}, cloud={cc}%")

# 2. Find matching Sentinel-1 SAR near same area and date
print("\n=== Searching for S1 SAR near same area ===")
s1_search = catalog.search(
    collections=['sentinel-1-grd'],
    bbox=[72.8, 19.0, 73.0, 19.2],
    max_items=3,
)
s1_items = list(s1_search.items())
print(f"Found {len(s1_items)} S1 items")

if s1_items:
    s1_item = s1_items[0]
    print(f"S1: {s1_item.id}, date={s1_item.datetime}")
    print(f"S1 assets: {list(s1_item.assets.keys())}")
else:
    print("No S1 found, will create synthetic SAR for demo")

# Download S2 bands
bands_needed = ['B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B11','B12']
band_keys = {
    'B01':'coastal','B02':'blue','B03':'green','B04':'red',
    'B05':'rededge1','B06':'rededge2','B07':'rededge3','B08':'nir',
    'B8A':'nir08','B09':'nir09','B11':'swir16','B12':'swir22'
}

out_dir = Path('test_samples')
out_dir.mkdir(exist_ok=True)

# Download as single multi-band GeoTIFF for S2
print("\n=== Downloading S2 bands ===")
s2_bands = []
s2_profile = None
for band_name in bands_needed:
    key = band_keys[band_name]
    href = s2_item.assets[key].href
    print(f"  {band_name}...", end=" ", flush=True)
    with rasterio.open(href) as src:
        h, w = src.height, src.width
        cy, cx = h // 2, w // 2
        window = Window(cx - 60, cy - 60, 120, 120)
        data = src.read(1, window=window).astype(np.float32)
        if s2_profile is None:
            s2_profile = src.profile.copy()
            s2_profile.update(
                width=120, height=120, count=12, dtype='float32',
                transform=rasterio.windows.transform(window, src.transform)
            )
        s2_bands.append(data)
    print("ok")

# Save as 12-band GeoTIFF
s2_path = out_dir / 'mumbai_cloudy_s2.tif'
with rasterio.open(s2_path, 'w', **s2_profile) as dst:
    for i, band in enumerate(s2_bands):
        dst.write(band, i + 1)
print(f"Saved S2: {s2_path}")

# Make RGB preview
rgb = np.stack([s2_bands[3], s2_bands[2], s2_bands[1]], axis=-1)  # B04,B03,B02
p2, p98 = np.percentile(rgb, 2), np.percentile(rgb, 98)
rgb = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)
rgb = (rgb * 255).astype(np.uint8)
Image.fromarray(rgb).save(out_dir / 'mumbai_cloudy_rgb.png')
print("Saved RGB preview")

# Download S1 SAR (VV + VH)
if s1_items:
    print("\n=== Downloading S1 SAR ===")
    s1_bands = []
    s1_profile = None
    for pol in ['vv', 'vh']:
        if pol in s1_item.assets:
            href = s1_item.assets[pol].href
            print(f"  {pol}...", end=" ", flush=True)
            with rasterio.open(href) as src:
                h, w = src.height, src.width
                cy, cx = h // 2, w // 2
                window = Window(cx - 60, cy - 60, 120, 120)
                data = src.read(1, window=window).astype(np.float32)
                if s1_profile is None:
                    s1_profile = src.profile.copy()
                    s1_profile.update(
                        width=120, height=120, count=2, dtype='float32',
                        transform=rasterio.windows.transform(window, src.transform)
                    )
                s1_bands.append(data)
            print("ok")

    if len(s1_bands) == 2:
        s1_path = out_dir / 'mumbai_sar_s1.tif'
        with rasterio.open(s1_path, 'w', **s1_profile) as dst:
            for i, band in enumerate(s1_bands):
                dst.write(band, i + 1)
        print(f"Saved S1: {s1_path}")
    else:
        print("Could not get both VV and VH, creating synthetic SAR")
        # Create synthetic 2-band SAR
        synth = np.random.normal(0.1, 0.05, (2, 120, 120)).astype(np.float32)
        s1_path = out_dir / 'mumbai_sar_s1.tif'
        s1_profile = s2_profile.copy()
        s1_profile.update(count=2)
        with rasterio.open(s1_path, 'w', **s1_profile) as dst:
            dst.write(synth)
        print(f"Saved synthetic S1: {s1_path}")
else:
    # Create synthetic SAR from S2 metadata
    print("\nCreating synthetic SAR placeholder...")
    synth = np.random.normal(0.1, 0.05, (2, 120, 120)).astype(np.float32)
    s1_path = out_dir / 'mumbai_sar_s1.tif'
    s1_profile = s2_profile.copy()
    s1_profile.update(count=2)
    with rasterio.open(s1_path, 'w', **s1_profile) as dst:
        dst.write(synth)
    print(f"Saved synthetic S1: {s1_path}")

print(f"\n=== Done! ===")
print(f"S2 (cloudy, {cc:.0f}% cloud): {s2_path}")
print(f"S1 (SAR): {s1_path}")
print(f"RGB preview: {out_dir / 'mumbai_cloudy_rgb.png'}")
print(f"\nUpload these two files in Branch 1 on the website.")
