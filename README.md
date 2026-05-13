# CycleGAN for Satellite Image to Digital Elevation Model (DEM) Translation

An original research project that applies **CycleGAN-based Image-to-Image Translation** to generate **Digital Elevation Models (DEMs)** from **RGB satellite imagery**. The trained generator can produce DEM outputs that preserve geospatial metadata (georeferencing, projection), making the results directly usable in GIS software for 3D terrain visualization.

---

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Dataset Structure](#dataset-structure)
- [Training](#training)
- [Inference](#inference)
- [Output Format](#output-format)
- [Project Structure](#project-structure)
- [Architecture](#architecture)
- [References](#references)

---

## Overview

Obtaining accurate DEMs requires dedicated instruments such as radar altimeters or LiDAR sensors, which are costly and not always available. This project explores whether a deep learning model can learn the mapping between the visual appearance of terrain in optical satellite imagery and its elevation profile.

**Domain A** → RGB satellite image (3-channel, 8-bit PNG)  
**Domain B** → DEM (1-channel, 16-bit TIFF, elevation values in meters)

The CycleGAN framework is used so that training does not require perfectly co-registered image–DEM pairs (unpaired learning is supported). The best-performing version uses a full bidirectional CycleGAN (A→B and B→A) with identity loss.

**Key features:**
- Handles 16-bit single-channel DEM TIFF inputs/outputs
- Preserves geospatial metadata (CRS, GeoTransform) in output TIFFs via GDAL
- Compatible with QGIS, ArcGIS, and other GIS platforms for 3D rendering
- Both Jupyter notebook (for experimentation) and standalone Python scripts (for inference) are provided

---

## Installation

Use **Anaconda** to create the environment:

```bash
conda create -n cyclegan-dem python=3.8
conda activate cyclegan-dem
```

Install PyTorch (adjust CUDA version as needed):

```bash
conda install pytorch torchvision torchaudio cudatoolkit=11.3 -c pytorch
```

Install remaining dependencies:

```bash
pip install numpy opencv-python Pillow matplotlib imageio tqdm gdal
```

> **GDAL note:** Installing GDAL via pip can be tricky. It is recommended to install it through conda:
> ```bash
> conda install -c conda-forge gdal
> ```

**Full environment (recommended):**

```bash
conda env create -f environment.yml
conda activate cyclegan-dem
```

---

## Dataset Structure

```
datasets/
└── 16_bit/
    ├── A/               # RGB satellite images (PNG, matched filenames)
    │   ├── tile_001.png
    │   ├── tile_002.png
    │   └── ...
    └── B/               # Corresponding DEM tiles (16-bit TIFF)
        ├── tile_001.tiff
        ├── tile_002.tiff
        └── ...
```

**Requirements:**
- Files in `A/` and `B/` must have matching base names (the loader matches them by filename).
- Satellite images: RGB PNG, 8-bit.
- DEMs: single-channel 16-bit TIFF, elevation in meters (expected range 0–5775 m by default; adjust normalization in code if needed).
- Training resolution: 512×512 px (images are loaded at full size; ensure tiles are this size or adjust `img_size` in the notebook).
- The dataset is automatically split 90% train / 5% validation / 5% test at load time.

---

## Training

### Using the Jupyter notebook (recommended for experimentation)

```bash
conda activate cyclegan-dem
jupyter notebook CycleGAN_DEM.ipynb
```

Run all cells. The notebook includes:
- Data loading and visualization
- Full CycleGAN training loop with cycle consistency loss and identity loss
- Loss curve plots
- Checkpoint saving every 10 epochs and at end of each epoch

**Key training parameters** (editable in the notebook):

| Parameter | Default | Description |
|---|---|---|
| `dataset_path` | `./CycleGAN_DEM/datasets/` | Path to dataset root |
| `save_name` | `CycleGAN_DEM/DEM` | Output directory for checkpoints and visuals |
| `n_epochs` | 300 | Total training epochs |
| `decay_epoch` | 50 | Epoch at which LR starts decaying |
| `img_size` | 512 | Training image resolution |
| `batchsize` | 2 | Batch size |
| `lr_init` | 2e-4 | Initial learning rate |
| `resume` | True | Resume from last checkpoint if available |

### Resume training

Set `resume = True` and `epoch = 0` to automatically resume from the latest checkpoint at `save_name/checkpoints/last.pth`.

To resume from a specific epoch:

```python
resume = True
epoch = 280  # will load epoch_280.pth
```

---

## Inference

Run inference on a satellite image (or folder) to generate a DEM:

```bash
conda activate cyclegan-dem
python test.py --data path/to/image_or_folder/
```

**Arguments:**

| Argument | Default | Description |
|---|---|---|
| `--data` | *(required)* | Path to a single `.tif/.png` image or a folder of images |
| `--model_path` | `./CycleGAN_DEM/DEM/` | Directory containing the `checkpoints/` folder |
| `--load` | 0 | Epoch number to load (0 = load `last.pth`) |
| `--save_path` | `./CycleGAN_DEM/DEM` | Where to save results |

**Example:**

```bash
python test.py \
    --data ./DEM/testing/Sat_133/Sat_133.tiff \
    --model_path ./DEM/ \
    --save_path ./DEM
```

Results are saved under `<save_path>/testing/<image_name>/`:
- `DEM_from_<image_name>.tiff` — predicted DEM (16-bit TIFF with geospatial metadata)
- `<image_name>.tiff` — input satellite image copy

---

## Output Format

The output DEM is saved as a **16-bit single-channel GeoTIFF**, with the original image's georeferencing (CRS and GeoTransform) transferred via GDAL. This allows direct loading in:

- **QGIS**: File → Open → select the `.tiff` → use it as a DEM layer or for 3D terrain rendering with the QGIS 3D Map View.
- **ArcGIS Pro**: Add Data → DEM raster → use Raster to TIN or 3D Analyst for visualization.

Elevation values are stored as unsigned 16-bit integers in the range [0, 5775], corresponding to the elevation range of the training data. Adjust the `5775` normalization constant in `utils.py` if your dataset covers a different elevation range.

---

## Project Structure

```
CycleGAN_DEM/
├── CycleGAN_DEM.ipynb                      # Main training notebook
├── CycleGAN_DEM_pixel_discriminator.ipynb  # Variant with pixel discriminator
├── test.ipynb                              # Interactive inference notebook
├── networks.py                             # Generator (ResNet) and Discriminator
├── utils.py                                # Data loading and image generation utilities
├── test.py                                 # Command-line inference script
├── environment.yml                         # Anaconda environment
└── DEM/
    ├── checkpoints/
    │   └── last.pth                        # Pre-trained checkpoint
    └── testing/
        └── Sat_133/
            ├── Sat_133.tiff                # Example input satellite image
            └── DEM_from_Sat_133.tiff       # Example output DEM
```

---

## Acknowledgements

Developed as part of research at the **Research and Development Centre in Aerospace Technologies** (Centro de Investigación y Desarrollo en Tecnologías Aeroespaciales - CITAE), Colombian Aerospace Force (*Fuerza Aeroespacial Colombiana*).

---

## Architecture

The model uses the standard **CycleGAN** architecture:

- **Generator** (`Gen` in `networks.py`): ResNet-based with 9 residual blocks, adapted to accept 3-channel RGB input and produce 1-channel DEM output (and vice versa for the reverse generator).
- **Discriminator** (`Dis` in `networks.py`): PatchGAN-based discriminator with average pooling.
- **Losses**: Adversarial loss (MSE), cycle consistency loss (L1), identity loss (L1 × 15).

The A→B generator maps RGB (3ch) → DEM (1ch).  
The B→A generator maps DEM (1ch) → RGB (3ch).

---

## References

1. Zhu, J. Y., Park, T., Isola, P., & Efros, A. A. (2017). *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks*. ICCV 2017. https://arxiv.org/abs/1703.10593

2. Isola, P., Zhu, J. Y., Zhou, T., & Efros, A. A. (2017). *Image-to-Image Translation with Conditional Adversarial Networks*. CVPR 2017. https://arxiv.org/abs/1611.07004
