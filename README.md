# FibreMorphNet

![FibreMorphNet desktop application showing diameter predictions overlaid on an example image](docs/images/image_preview.png)

FibreMorphNet is a deep-learning tool for automated quantitative analysis of fibre diameter and axial in-plane orientation in scanning electron microscopy (SEM) images. The desktop application provides local prediction maps, interactive quality control, pooled distributions, measurability-bias correction and numerical exports for further scientific analysis.

The method and its validation are described in the [published article in Polymer Testing](https://doi.org/10.1016/j.polymertesting.2026.109491).

## Install from PyPI

For a new installation, use the standard **64-bit Python 3.15** from [python.org](https://www.python.org/downloads/windows/). If you already have 64-bit Python 3.11–3.14, you can use it in a dedicated environment.

On Windows x64, open your installation folder in File Explorer. Press **Alt+D**, type `powershell`, and press **Enter**.

Run `python --version` to check your Python version. If it shows a supported version, run these commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install fibremorphnet
.\.venv\Scripts\python.exe -m fibremorphnet
```

For help finding the right Python version, see the [Windows installation guide](docs/installation.md#2-windows-recommended-setup).

The package includes the trained model, frozen GAM calibration and an example SEM image. Pip resolves and installs the required Python packages.

To reopen FibreMorphNet, run the last command again. If you prefer to launch it without a terminal, use **Settings → Create desktop shortcut** on Windows or **Settings → Create app launcher** on macOS. You can then double-click the FibreMorphNet icon on the Windows desktop or in the Applications folder on macOS.

For Linux and macOS instructions, see the [installation guide](docs/installation.md). To use an NVIDIA GPU, create the environment and select the matching PyTorch CUDA build using the [CUDA guide](docs/CUDA.md) before installing FibreMorphNet.

## Analyse your first images

1. Click **Example** to open the bundled example, or **Browse** to select a folder of SEM images. Crop away scale bars, information panels and annotations first.
2. Keep the recommended inference thresholds of **0.999** for measurability and **0.90** for centreline probability (the operating point selected in the accompanying article, Fig. 6a–b), then click **Run analysis**.
3. In **Image preview**, inspect each image and its prediction overlays. Exclude unsuitable images using **Exclude from pool**.
4. Open **Histograms**. Select **Diameter** or **Orientation**, set the pixel calibration and choose the desired binning. The diameter GAM correction is enabled by default when supported.
5. Click **Save results**, select the required formats and choose the output folder. Diameter and orientation statistics are saved automatically in separate CSV files.

Use representative fields of view with the **same pixel size** when combining images in a pooled analysis. Review the report of measurements above 250 px before interpreting the results.

**[Full desktop user guide](https://github.com/jmikule/FibreMorphNet/blob/main/docs/GUI.md)** — image preparation, quality control, calibration, diameter histograms, orientation rose diagrams, statistical parameters and export options.

## Requirements

- 64-bit Python 3.11–3.15 and a graphical desktop environment.
- **16 GB RAM recommended.** Memory use increases with image dimensions.
- Sufficient temporary disk space for input images and prediction maps.
- A compatible NVIDIA GPU is optional and recommended for large image sets, where it can substantially reduce processing time. Plan for **at least 3 GiB of available VRAM** for a 1024 × 1024 px image. Larger images need more VRAM.

In **Auto** mode, the GUI starts on the CPU if CUDA is unavailable or less than 3 GiB of GPU memory is available. If CUDA runs out of memory during a run, the GUI retries the affected image on the CPU and processes the remaining images on the CPU.

### Python dependencies

Pip installs the runtime dependencies declared in [`pyproject.toml`](https://github.com/jmikule/FibreMorphNet/blob/main/pyproject.toml).

| Package | Required version |
| --- | --- |
| `torch` | `>=2.10,<2.16` |
| `torchvision` | `>=0.25,<0.30` |
| `segmentation-models-pytorch` | `==0.5.0` |
| `timm` | `==1.0.15` on Python 3.11 · `==1.0.32` on Python 3.12–3.15 |
| `huggingface-hub` | `==0.30.2` |
| `safetensors` | `==0.5.3` |
| `numpy` | `>=1.26,<3` |
| `opencv-python-headless` | `>=4.9,<5` |
| `matplotlib` | `>=3.8,<4` |
| `pandas` | `>=2.3.3,<4` on Python 3.11–3.14 · `>=3,<4` on Python 3.15 |
| `scipy` | `>=1.15.2,<2` |
| `tqdm` | `>=4.66,<5` |
| `Pillow` | `>=10` |
| `PyQt6` | `>=6.5,<7` |

## Citation and resources

If you use FibreMorphNet to measure fibre morphology, please cite the published article.

J. Mikule, E. Chudobova, J. P. Perez Aguilera, S. Y. Ceyhan, D. Lukas and P. Marton (2026). [FibreMorphNet: automated measurement of nanofibre diameter and orientation in SEM images](https://doi.org/10.1016/j.polymertesting.2026.109491). *Polymer Testing*, 109491.

- [Companion research dataset (DOI 10.48700/ymtft-h9x88)](https://doi.org/10.48700/ymtft-h9x88)
- [Download trained model weights (`FibreMorphNet_v1.pt`)](https://github.com/jmikule/FibreMorphNet/releases/download/v1.1.2/FibreMorphNet_v1.pt)
- [Desktop user guide](https://github.com/jmikule/FibreMorphNet/blob/main/docs/GUI.md)
- [Installation](https://github.com/jmikule/FibreMorphNet/blob/main/docs/installation.md)
- [NVIDIA CUDA setup](https://github.com/jmikule/FibreMorphNet/blob/main/docs/CUDA.md)

To run from source, extract **Source code (zip)** from the GitHub release. Place `FibreMorphNet_v1.pt` in `src/fibremorphnet/`, next to `FibreMorphNet_GUI.py`. With the dependencies from `requirements.txt` installed, run `python -m fibremorphnet` from the `src` directory.

The source code and the FibreMorphNet team's contributions to the model weights are licensed under BSD-3-Clause. The bundled example data are licensed under CC BY 4.0.

See [LICENSE.txt](https://github.com/jmikule/FibreMorphNet/blob/main/LICENSE.txt), [DATA_LICENSE.txt](https://github.com/jmikule/FibreMorphNet/blob/main/DATA_LICENSE.txt) and [LICENSE_WEIGHTS.txt](https://github.com/jmikule/FibreMorphNet/blob/main/LICENSE_WEIGHTS.txt) for the applicable terms and attribution. Third-party dependencies are installed separately by pip and are subject to their own licences.
