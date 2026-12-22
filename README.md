# SAM_segmentation_and_masking

Three Python scripts for making and using masks from drone imagery and point clouds. Each one runs on its own.

| Script | What it does | Input | Output |
| --- | --- | --- | --- |
| `rasterize_point_cloud.py` | Turns a colored point cloud into an RGB image | `.las` or `.laz` | GeoTIFF |
| `semantic_segmentation_large_image.py` | Finds things you describe in words (such as wood or vegetation) in a large orthomosaic, using SAM3 | GeoTIFF | GeoTIFF mask |
| `raster_mask_to_polygon.py` | Turns a mask into polygons | GeoTIFF mask | `.shp` or `.gpkg` |

They can also be used in that order: point cloud to image, image to mask, mask to polygons. If you already have an orthomosaic, start with the segmentation script.

## Before you start

- [Miniforge](https://github.com/conda-forge/miniforge) or another conda installation
- [Git](https://git-scm.com/downloads)

For the segmentation script only:

- A Hugging Face account (for the model weights)
- An NVIDIA GPU is strongly recommended. Without one, the script runs on the CPU and can be very slow.

On Windows, run the commands below in Miniforge Prompt.

## 1. Download the repository

```bash
git clone https://github.com/jowe9773/SAM_segmentation_and_masking.git
cd SAM_segmentation_and_masking
```

You can also choose **Code > Download ZIP** on the GitHub page and unzip it.

## 2. Create the conda environment

One environment covers all three scripts. **Before you create it**, check whether `sam3-environment.yml` needs a change for your computer:

| Your computer | Change to make |
| --- | --- |
| Most NVIDIA GPUs | None |
| NVIDIA RTX 50-series | Change `cu126` to `cu130` in all three places |
| No NVIDIA GPU | Delete the `--extra-index-url` line and both `+cu126` tags |

Then, from the folder that contains `sam3-environment.yml`:

```bash
conda env create -f sam3-environment.yml
conda activate sam3-env
```

Check the installation:

```bash
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

With an NVIDIA GPU, both versions should end in the same `+cu` tag, followed by `True`. Without one, the last value is `False`.

**If you already have an older `sam3-env`**, remove it before creating the new one:

```bash
conda deactivate
conda env remove -n sam3-env
```

## 3. Get the SAM3 weights (segmentation only)

The weights are not included in the repository and do not download automatically.

1. Sign in to Hugging Face and open https://huggingface.co/facebook/sam3
2. Request access and wait for approval.
3. Under **Files and versions**, download `sam3.pt`.
4. Put `sam3.pt` in the same folder as `semantic_segmentation_large_image.py`.

## 4. Run a script

Each script has a settings block near the top. Open the script, edit the settings, save it, then run it from the repository folder with `sam3-env` active.

Change the input and output paths every time. **An existing output file is overwritten.** On Windows, keep the `r` in front of the path, as in `r"C:\data\ortho.tif"`.

### Point cloud to image

```bash
python rasterize_point_cloud.py
```

| Setting | What to put there |
| --- | --- |
| `INPUT_LAS` | Path to your `.las` or `.laz` file. It must have RGB colors. |
| `OUTPUT_TIF` | Path for the output image |
| `RESOLUTION` | Pixel size, in the point cloud's horizontal units (default 0.075) |
| `CLASSES` | `None` for all points, or a list of classes such as `[2]` for ground only |
| `CRS` | Coordinate system of your point cloud. **The default, `"EPSG:9674"`, is specific to one project, so check it.** Use `None` to read it from the file. |

Each pixel gets the color of the highest point inside it. The output has four bands: red, green, blue, and alpha, which is transparent where there are no points.

### Image to mask

```bash
python semantic_segmentation_large_image.py
```

| Setting | What to put there |
| --- | --- |
| `INPUT_TIF` | Path to your orthomosaic |
| `OUTPUT_TIF` | Path for the output mask |
| `TEXT_PROMPTS` | What to detect. The default is a list of vegetation terms. For wood, use `["logs", "wood"]`. |
| `CONF` | Confidence threshold (default 0.25). Higher values give fewer detections. |
| `TILE_SIZE` | Tile width and height in pixels (default 1024) |
| `OVERLAP_FRACTION` | Overlap between tiles (default 0.15) |
| `RGB_BANDS` | Band numbers for red, green and blue (default `(1, 2, 3)`) |
| `MIN_VALID_FRACTION` | Tiles with less real data than this are skipped (default 0.25) |

To check the band order of your image:

```bash
python -c "import rasterio; print(rasterio.open(r'path/to/input.tif').colorinterp)"
```

The script cuts the image into overlapping tiles, runs SAM3 on each one, and stitches the results together. Near the start it prints a line naming the device in use: `CUDA:0` for the GPU, or `CPU`.

The output is a single-band GeoTIFF with the same size and georeferencing as the input: **255** where something matched your prompts and **0** elsewhere. The progress messages say "wood px" whatever prompts you use.

### Mask to polygons

```bash
python raster_mask_to_polygon.py
```

| Setting | What to put there |
| --- | --- |
| `INPUT_TIF` | Path to your mask |
| `OUTPUT_FILE` | Path for the polygons, ending in `.shp` or `.gpkg` |
| `BAND` | Band to read (default 1) |
| `TARGET_VALUES` | `None` for every nonzero pixel, or a list such as `[255]`. With several values, each one gets its own polygons. |
| `MIN_AREA` | Drop polygons smaller than this, in squared CRS units (default 0, which keeps all) |
| `SIMPLIFY_TOL` | How much to smooth stair-step edges, in CRS units (default 0.05). Use 0 to turn it off. |

Each polygon has a `value` and an `area` field. If the mask's coordinate system is in degrees, `MIN_AREA`, `SIMPLIFY_TOL` and `area` are in degrees too, so a projected coordinate system works better.

## Troubleshooting

| Problem | What to try |
| --- | --- |
| `ModuleNotFoundError` | Run `conda activate sam3-env`. If it still fails, recreate the environment (step 2). |
| `sam3.pt` not found | Check that it is in the folder you are running from. |
| GPU check prints `False`, or the script reports `CPU` | Check that the versions printed in step 2 end in a `+cu` tag. If they do, update your NVIDIA driver. If not, recreate the environment. |
| Error mentioning `torchvision::nms` | `torch` and `torchvision` do not match. Recreate the environment from the current `sam3-environment.yml`. |
| Warning that your GPU is not compatible with this PyTorch | For an RTX 50-series card, switch to `cu130` (step 2) and recreate the environment. |
| GPU out of memory | Lower `TILE_SIZE`. |
| Error mentioning `clip` | `pip uninstall clip -y`, then `pip install git+https://github.com/ultralytics/CLIP.git` |
| DLL error mentioning `pyexpat` or `expat` (Windows) | Make `import pyexpat` the first import in the script. |
| "This point cloud has no RGB values" | The point cloud needs to be colored before it can be turned into an image. |
| Image from a point cloud has many gaps | Use a larger `RESOLUTION`. |
| "No mask pixels found" | Check `BAND` and `TARGET_VALUES`. |
| "All polygons were below MIN_AREA" | Lower `MIN_AREA`. |
