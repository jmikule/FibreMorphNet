# NVIDIA GPU installation

FibreMorphNet uses CUDA on compatible NVIDIA graphics cards. GPU inference can substantially speed up the analysis of large image sets. Allow at least 3 GiB of available GPU memory for a 1024 × 1024 px image and more for larger images. The PyTorch wheels provide the CUDA runtime. Install a compatible NVIDIA driver before choosing the GPU installation. For standard CPU installation, see the [installation guide](installation.md).

## Identify your GPU

Open PowerShell on Windows or a terminal on Linux and run:

```text
nvidia-smi
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
```

The first command reports the driver's supported CUDA version. The second reports the GPU model and its compute capability. For example, `GeForce GTX 1060, 6.1` identifies a Pascal card. If the second query is unavailable, look up the model in [NVIDIA's GPU table](https://developer.nvidia.com/cuda/gpus), which also links to legacy models.

| NVIDIA GPU | PyTorch | torchvision | Wheel index |
| --- | --- | --- | --- |
| Turing or newer, such as RTX 20–50, with a driver supporting CUDA 13.2 | 2.15.0 | 0.29.2 | `cu132` |
| Maxwell, Pascal or Volta, such as GTX 1060, with a driver supporting CUDA 12.6 | 2.14.1 | 0.29.1 | `cu126` |

Use the row that matches your GPU architecture and driver. The commands below use 64-bit Python 3.15, and both pairs satisfy the [dependency ranges in the README](../README.md#python-dependencies). Check [PyTorch's release matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md) for GPU architecture coverage and [previous versions](https://pytorch.org/get-started/previous-versions/) for earlier builds.

## Windows x64

Follow the [Windows setup](installation.md#2-windows-recommended-setup) to open PowerShell in your installation folder and [create a fresh environment](installation.md#create-the-virtual-environment) with Python 3.15. Then install the PyTorch build for your GPU using one of the commands below.

For the CUDA 13.2 profile, run:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
```

For the CUDA 12.6 profile, run:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
```

Then install FibreMorphNet from PyPI and launch it:

```powershell
.\.venv\Scripts\python.exe -m pip install fibremorphnet
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m fibremorphnet
```

## Linux x86-64

Use `python3.15 -m venv .venv` and replace `.\.venv\Scripts\python.exe` in the commands above with `.venv/bin/python`.

## Verify GPU inference

In **Settings**, choose **CUDA**. The **Computing device** line should show the NVIDIA GPU and the selected CUDA runtime. Click **Example**, run the analysis and export the results. This exercises the model on the GPU. Before each analysis, **Auto** mode checks available GPU memory and selects the CPU when CUDA is unavailable or less than 3 GiB is available.

If CUDA runs out of memory, the GUI retries the affected image on the CPU and continues on the CPU for the rest of that run.

If CUDA is unavailable, check the installed PyTorch build using the same environment that launches the application.

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

On Linux, use `.venv/bin/python` for the same check. Compare the detected GPU, driver and wheel index with the selected profile.
