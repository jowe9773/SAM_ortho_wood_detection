
"""
Tile a large orthomosaic GeoTIFF, run SAM3 semantic segmentation for wood
on each tile, and stitch the binary masks back into one georeferenced
GeoTIFF (same CRS/transform/extent as the input).
 
Memory approach: rather than holding a full-resolution mask array in RAM
(which can get big for a large ortho), the output GeoTIFF is written
tile-by-tile with a windowed read-OR-write, so overlapping tiles merge
via logical OR directly on disk.
 
Just edit the CONFIG block below and run.
"""
 
import pyexpat  # load before cv2 to avoid a DLL clash on Windows
import shutil
import tempfile
from pathlib import Path

import rasterio
from rasterio.windows import Window

import cv2
import numpy as np
from ultralytics.models.sam import SAM3SemanticPredictor

# ----------------------------------------------------------------------
# CONFIG — edit these
# ----------------------------------------------------------------------
INPUT_TIF = r"C:\Users\josie\OneDrive - UCB-O365\Quartz Creek and Restoration\Data\Deer Creek\RGB Products\20260623\processed_on_12082026\CLIPPED_deer_creek_orthophoto_12082026.tif"
OUTPUT_TIF = r"CLIPPED_deer_creek_orthophoto_12082026_output.tif"

TILE_SIZE = 1024          # pixels per side — tune to your GPU memory
OVERLAP_FRACTION = 0.15   # 15% overlap between neighboring tiles

TEXT_PROMPTS = ["vegetation", "trees", "bushes", "grass", "shrubs"]  # SAM3 text prompts for vegatation OR ["logs", "wood"]  # SAM3 text prompts for vegatation
CONF = 0.25 #tune to adjust how confident the model needs to be to mask a particular area


MODEL_WEIGHTS = "sam3.pt" #download separately and put in the same folder as this script.

# CAN GENERALLY IGNORE THE ONES BELOW, ALTHOUGH CHECK TO MAKE SURE THEY ARE CORRECT
# 1-indexed band numbers to use as R, G, B. Check your ortho's band
# order first (some drone outputs are BGR, or have an alpha band as
# band 4) — e.g. rasterio.open(INPUT_TIF).colorinterp
RGB_BANDS = (1, 2, 3)
 
# Skip a tile if less than this fraction of its pixels are real (non-nodata)
# data. Useful when the ortho covers an irregular footprint (e.g. a river
# valley) with large no-data margins on a rectangular raster extent.
MIN_VALID_FRACTION = 0.25
# ----------------------------------------------------------------------
 
 
def get_tile_starts(total_size, tile_size, step):
    """Start coordinates of tiles covering [0, total_size)."""
    if total_size <= tile_size:
        return [0]
    starts = list(range(0, total_size - tile_size + 1, step))
    if starts[-1] + tile_size < total_size:
        starts.append(total_size - tile_size)  # flush final tile to the edge
    return starts
 
 
def main():
    step = int(TILE_SIZE * (1 - OVERLAP_FRACTION))
    temp_dir = Path(tempfile.mkdtemp(prefix="sam3_tiles_"))
 
    with rasterio.open(INPUT_TIF) as src:
        width, height = src.width, src.height
        profile = src.profile
 
        col_starts = get_tile_starts(width, TILE_SIZE, step)
        row_starts = get_tile_starts(height, TILE_SIZE, step)
        tiles = [(r, c) for r in row_starts for c in col_starts]
        print(f"Image is {width}x{height}px -> {len(tiles)} tiles "
              f"({len(row_starts)} rows x {len(col_starts)} cols), "
              f"tile size {TILE_SIZE}, step {step}")
 
        # Create the output raster (single band, uint8) with the same
        # georeferencing as the input. GDAL zero-fills it on creation.
        out_profile = profile.copy()
        out_profile.update(count=1, dtype="uint8", compress="lzw", nodata=0)
        with rasterio.open(OUTPUT_TIF, "w", **out_profile):
            pass
 
        predictor = SAM3SemanticPredictor(overrides={
            "conf": CONF,
            "task": "segment",
            "mode": "predict",
            "model": MODEL_WEIGHTS,
            "quantize": 16,
            "save": False,   # we handle saving ourselves
        })
 
        with rasterio.open(OUTPUT_TIF, "r+") as dst:
            for i, (row, col) in enumerate(tiles):
                tile_h = min(TILE_SIZE, height - row)
                tile_w = min(TILE_SIZE, width - col)
                window = Window(col, row, tile_w, tile_h)
 
                # dataset_mask() respects the file's actual nodata value
                # (or alpha band), unlike just checking for zero pixels
                valid_mask = src.dataset_mask(window=window) > 0
                valid_fraction = valid_mask.mean()
                if valid_fraction < MIN_VALID_FRACTION:
                    print(f"  [{i + 1}/{len(tiles)}] ({row},{col}): "
                          f"skipped, only {valid_fraction:.1%} valid data")
                    continue
 
                data = src.read(RGB_BANDS, window=window)  # (3, h, w)
                img = np.moveaxis(data, 0, -1)  # -> (h, w, 3), RGB
                if img.dtype != np.uint8:
                    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                img[~valid_mask] = 0  # blank out no-data pixels so they don't get "detected"
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
 
                tile_path = temp_dir / f"tile_{row}_{col}.jpg"
                cv2.imwrite(str(tile_path), img_bgr)
 
                predictor.set_image(str(tile_path))
                results = predictor(text=TEXT_PROMPTS)
                tile_path.unlink(missing_ok=True)
 
                if results[0].masks is None:
                    print(f"  [{i + 1}/{len(tiles)}] ({row},{col}): no detections")
                    continue
 
                combined = np.zeros(results[0].masks.data.shape[1:], dtype=bool)
                for m in results[0].masks.data:
                    combined |= m.cpu().numpy().astype(bool)
 
                # resize back to tile pixel size if the model changed resolution
                if combined.shape != (tile_h, tile_w):
                    combined = cv2.resize(
                        combined.astype(np.uint8), (tile_w, tile_h),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
 
                # merge with whatever is already on disk from a prior
                # overlapping tile, then write straight back
                existing = dst.read(1, window=window).astype(bool)
                merged = (existing | combined).astype(np.uint8) * 255
                dst.write(merged, 1, window=window)
 
                print(f"  [{i + 1}/{len(tiles)}] ({row},{col}): {combined.sum()} wood px")
 
    shutil.rmtree(temp_dir, ignore_errors=True)
    print(f"Saved mask to {OUTPUT_TIF}")
 
 
if __name__ == "__main__":
    main()
