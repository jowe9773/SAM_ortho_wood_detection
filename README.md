# SAM_ortho_wood_detection

`semantic_segmentation_large_image.py` cuts a large orthomosaic GeoTIFF into overlapping tiles, runs SAM3 text-prompted segmentation on each one, and stitches the results into one georeferenced mask.

## Before you start

- [Miniforge](https://github.com/conda-forge/miniforge) or another conda installation
- [Git](https://git-scm.com/downloads)
- A Hugging Face account (for the model weights)
- An NVIDIA GPU is strongly recommended

On Windows, run the commands below in Miniforge Prompt.

## 1. Download the repository

```bash
git clone <REPOSITORY_URL> SAM_ortho_wood_detection
cd SAM_ortho_wood_detection
```

Replace `<REPOSITORY_URL>` with the address from the green **Code** button on the GitHub page. You can also choose **Download ZIP** there and unzip it.

## 2. Get the SAM3 weights

The weights are not included in the repository and do not download automatically.

1. Sign in to Hugging Face and open https://huggingface.co/facebook/sam3
2. Request access and wait for approval.
3. Under **Files and versions**, download `sam3.pt`.
4. Put `sam3.pt` in the same folder as `semantic_segmentation_large_image.py`.

## 3. Create the conda environment

From the folder that contains `sam3-environment.yml`:

```bash
conda env create -f sam3-environment.yml
conda activate sam3-env
```

Check that the GPU is visible:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

This should print `True`. On a machine without an NVIDIA GPU, before creating the environment, change `torch==2.14.1+cu126` to `torch` in `environment.yml` and delete the `--extra-index-url` line.

## 4. Edit the settings

Open `semantic_segmentation_large_image.py` and edit the `CONFIG` block near the top.

| Setting | What to put there |
| --- | --- |
| `INPUT_TIF` | Path to your orthomosaic |
| `OUTPUT_TIF` | Path for the output mask. An existing file is overwritten. |
| `TEXT_PROMPTS` | What to detect. For wood, use `["logs", "wood"]`. |
| `CONF` | Confidence threshold (default 0.25). Higher values give fewer detections. |
| `TILE_SIZE` | Tile width and height in pixels (default 1024) |
| `OVERLAP_FRACTION` | Overlap between tiles (default 0.15) |
| `RGB_BANDS` | Band numbers for red, green and blue (default `(1, 2, 3)`) |
| `MIN_VALID_FRACTION` | Tiles with less real data than this are skipped (default 0.25) |

To check the band order of your image:

```bash
python -c "import rasterio; print(rasterio.open(r'path/to/input.tif').colorinterp)"
```

## 5. Run the script

Run it from the folder that contains `sam3.pt`:

```bash
conda activate sam3-pip
python semantic_segmentation_large_image.py
```

Progress is printed for each tile. The output is a single-band GeoTIFF with the same size and georeferencing as the input: **255** where something matched your prompts and **0** elsewhere. The progress messages say "wood px" whatever prompts you use.

## Troubleshooting

| Problem | What to try |
| --- | --- |
| `sam3.pt` not found | Check that it is in the folder you are running from. |
| Error mentioning `clip` | `pip uninstall clip -y`, then `pip install git+https://github.com/ultralytics/CLIP.git` |
| DLL error mentioning `pyexpat` or `expat` (Windows) | Make `import pyexpat` the first import in the script. |
| GPU out of memory | Lower `TILE_SIZE`. |
| GPU check prints `False` | Update your NVIDIA driver, then recreate the environment. |
