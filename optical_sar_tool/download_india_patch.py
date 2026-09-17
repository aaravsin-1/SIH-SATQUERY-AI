"""Download a Sentinel-2 patch over Delhi, India from AWS."""
from pystac_client import Client
import rasterio
from rasterio.windows import Window
import numpy as np
from pathlib import Path

# Search for a Sentinel-2 tile over Delhi
catalog = Client.open('https://earth-search.aws.element84.com/v1')
search = catalog.search(
    collections=['sentinel-2-l2a'],
    bbox=[77.1, 28.5, 77.3, 28.7],  # Delhi area
    max_items=1,
    query={'eo:cloud_cover': {'lt': 10}},
)
items = list(search.items())
print(f'Found {len(items)} items')
item = items[0]
print(f'ID: {item.id}')
print(f'Date: {item.datetime}')
cc = item.properties.get("eo:cloud_cover")
print(f'Cloud: {cc}%')

bands_needed = ['B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B11','B12']
band_keys = {
    'B01':'coastal','B02':'blue','B03':'green','B04':'red',
    'B05':'rededge1','B06':'rededge2','B07':'rededge3','B08':'nir',
    'B8A':'nir08','B09':'nir09','B11':'swir16','B12':'swir22'
}

patch_name = 'india_delhi_patch'
patch_dir = Path('real_data/BigEarthNet-S2') / patch_name
patch_dir.mkdir(parents=True, exist_ok=True)

for band_name in bands_needed:
    key = band_keys[band_name]
    href = item.assets[key].href
    print(f'Downloading {band_name}...')

    with rasterio.open(href) as src:
        h, w = src.height, src.width
        cy, cx = h // 2, w // 2
        window = Window(cx - 60, cy - 60, 120, 120)
        data = src.read(1, window=window).astype(np.float32)

        profile = src.profile.copy()
        profile.update(width=120, height=120, count=1, dtype='float32',
                      transform=rasterio.windows.transform(window, src.transform))

        out_path = patch_dir / f'{patch_name}_{band_name}.tif'
        with rasterio.open(out_path, 'w', **profile) as dst:
            dst.write(data, 1)
    print(f'  Saved {out_path} ({data.shape})')

# Also make RGB preview
from scipy.ndimage import zoom as scipy_zoom
from PIL import Image

rgb_bands = []
for b in ['B04','B03','B02']:
    with rasterio.open(patch_dir / f'{patch_name}_{b}.tif') as src:
        arr = src.read(1).astype(np.float32)
        rgb_bands.append(arr)
rgb = np.stack(rgb_bands, axis=-1)
p2, p98 = np.percentile(rgb, 2), np.percentile(rgb, 98)
rgb = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)
rgb = (rgb * 255).astype(np.uint8)
Image.fromarray(rgb).save('india_delhi_rgb.png')
print(f'\nRGB preview saved: india_delhi_rgb.png')
print(f'Patch ID for website: {patch_name}')
