"""Convert a GeoTIFF mask into a polygon layer.

Requires: rasterio, geopandas, shapely>=2
"""

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape

# ---- Settings ----
INPUT_TIF = r"C:\Users\josie\OneDrive - UCB-O365\Quartz Creek and Restoration\Data\Deer Creek\RGB Products\20260623\processed_on_12082026\segmentation\valid_data_mask_from_points_ortho_sieved_10_clipped_to_valley_bottom.tif"
OUTPUT_FILE = r"C:\Users\josie\OneDrive - UCB-O365\Quartz Creek and Restoration\Data\Deer Creek\RGB Products\20260623\processed_on_12082026\segmentation\valid_data_mask_from_points_ortho_sieved_10_clipped_to_valley_bottom.shp"  # .gpkg or .shp
BAND = 1
TARGET_VALUES = None   # None = every nonzero pixel, or a list such as [1] or [255]
MIN_AREA = 0        # drop polygons smaller than this (CRS units squared)
SIMPLIFY_TOL = 0.05    # smooth stair-step edges (CRS units), 0 = off
# ------------------

with rasterio.open(INPUT_TIF) as src:
    data = src.read(BAND)
    valid = src.read_masks(BAND) > 0  # False where nodata
    transform = src.transform
    crs = src.crs

if TARGET_VALUES is None:
    keep = valid & (data != 0) & ~np.isnan(data)
else:
    keep = valid & np.isin(data, TARGET_VALUES)

if not keep.any():
    raise SystemExit("No mask pixels found. Check TARGET_VALUES and BAND.")

# With several target values, each class gets its own polygons.
# Otherwise all kept pixels are treated as one class.
if TARGET_VALUES is not None and len(TARGET_VALUES) > 1:
    image = np.where(keep, data, 0).astype("int32")
else:
    image = keep.astype("uint8")

records = []
for geom, value in shapes(image, mask=keep, connectivity=4,
                          transform=transform):
    polygon = shape(geom)
    records.append({"value": int(value), "geometry": polygon})

gdf = gpd.GeoDataFrame(records, crs=crs)

if SIMPLIFY_TOL > 0:
    gdf["geometry"] = gdf.simplify(SIMPLIFY_TOL, preserve_topology=True)

if crs is not None and crs.is_geographic:
    print("Warning: CRS is in degrees, so areas and tolerances are in degrees.")

gdf["area"] = gdf.geometry.apply(lambda g: g.area)
gdf = gdf[gdf["area"] >= MIN_AREA].reset_index(drop=True)

if gdf.empty:
    raise SystemExit("All polygons were below MIN_AREA.")

gdf.to_file(OUTPUT_FILE)
print(f"Wrote {len(gdf)} polygons to {OUTPUT_FILE}")