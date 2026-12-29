# Installing FibreMorphNet

FibreMorphNet is distributed as a Python package through the Python Package Index (PyPI). It includes the PyQt6 desktop application, trained network weights, frozen GAM calibration and a demonstration SEM image. Python dependencies are installed automatically. No separate checkpoint download, source checkout or IDE is required.

## 1. Install Python

For a new installation, install standard **64-bit Python 3.15**. Python 3.11–3.14 can also be used. Select your installed Python version when creating the environment. The desktop application requires a graphical session.

- **Windows:** download Python from [python.org](https://www.python.org/downloads/). If the installer offers the option to add Python to PATH, enable it. Open PowerShell or Command Prompt after installation.
- **Linux:** install a supported Python version and its virtual environment (`venv`) support using your distribution's package manager.
- **macOS:** install a supported Python version from [python.org](https://www.python.org/downloads/) or your preferred Python distribution. Use an architecture for which compatible PyTorch and Qt wheels exist.

A dedicated environment is recommended so that the required PyTorch versions do not conflict with other Python software. If you already have a compatible Python environment, the basic installation is simply `python -m pip install fibremorphnet`, followed by `python -m fibremorphnet`.

The [README](../README.md#python-dependencies) lists the required Python packages and version ranges.

## 2. Windows (recommended setup)

### Open PowerShell in the installation folder

1. In File Explorer, create and open a folder for FibreMorphNet, for example `Documents\FibreMorphNet`. The virtual environment will be stored in this folder.
2. Press **Alt+D** to select the File Explorer address bar.
3. Type `powershell` and press **Enter**. PowerShell opens in the folder you were viewing.
4. Run `Get-Location` to check that PowerShell shows the same folder.

### Create the virtual environment

Check which Python version PowerShell is using.

```powershell
python --version
```

If this shows Python 3.15, or a supported version from 3.11 to 3.14 that you want to use, create the environment and verify its interpreter.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe --version
```

If you have several Python versions installed and want to select Python 3.15 with the Windows `py` launcher, use these commands.

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe --version
```

If `py -3.15` gives an error such as `Unknown option: -3`, check `python --version` again. If it reports the Python version you want, use `python -m venv .venv`. The `-3.15` option selects the interpreter when using the `py` launcher. If neither command gives you a supported version, install 64-bit Python 3.15 and reopen PowerShell.

### Standard installation

```powershell
.\.venv\Scripts\python.exe -m pip install fibremorphnet
```

### NVIDIA GPU installation

Follow the [CUDA installation guide](CUDA.md) to install a GPU-enabled PyTorch build before installing FibreMorphNet.

### Install from a local wheel

If you have a release ZIP containing the wheel, extract the `.whl` file into the installation folder. Run `dir *.whl` in PowerShell to check the filename. Use that filename in the install command, for example:

```powershell
.\.venv\Scripts\python.exe -m pip install ".\fibremorphnet-1.1.2-py3-none-any.whl"
```

### Launch the application

```powershell
.\.venv\Scripts\python.exe -m fibremorphnet
```

For subsequent sessions, open PowerShell in the same working folder and repeat only the launch command. Using the full path to the environment's Python executable avoids the need to activate the environment or change PowerShell execution policies.

To launch from the Windows desktop, open **Settings** in FibreMorphNet and click **Create desktop shortcut**. Then double-click **FibreMorphNet** on the desktop.

## 3. Linux

In your Python environment, run:

```bash
python -m pip install fibremorphnet
python -m fibremorphnet
```

For a CPU-only installation, install the [CPU builds of PyTorch and torchvision](https://pytorch.org/get-started/previous-versions/) first. For NVIDIA GPU inference, see the [CUDA installation guide](CUDA.md).

## 4. macOS

On a system with compatible PyTorch and PyQt6 wheels, create a dedicated environment and install from PyPI:

```bash
mkdir -p FibreMorphNet
cd FibreMorphNet
python3.15 -m venv .venv
.venv/bin/python -m pip install fibremorphnet
.venv/bin/python -m fibremorphnet
```

Use CPU inference on macOS. The application's GPU inference path uses NVIDIA CUDA, not Apple MPS. Wheel availability depends on the macOS version and processor architecture.

To launch without Terminal, open **Settings** in FibreMorphNet and click **Create app launcher**. Then open **Applications** in Finder and double-click **FibreMorphNet**. Creating the launcher requires write access to `/Applications`. The launcher uses the current Python environment, so keep that environment in its original location.

## 5. Verify the installation

When the application opens, check the **Computing device** line. It reports the selected CPU/GPU, PyTorch version, CUDA runtime and automatic inference precision. Auto uses the CPU when CUDA is unavailable or less than 3 GiB of GPU memory is available. An explicitly selected unavailable CUDA device cannot run inference.


1. Click **Example** to load the included demonstration image.
2. Open **Settings** and keep **Device** set to **Auto** (or select **CPU** for CPU-only inference).
3. Keep the recommended **Measurability threshold** of 0.999 and **Centreline threshold** of 0.90.
4. Click **Run analysis** and wait for processing to complete.
5. Open **Histograms** to view the diameter distribution and orientation rose diagram, then use **Save results** to test the export.

See the [desktop user guide](GUI.md) for a detailed explanation of the controls and results.

## 6. Run from source (optional)

1. Download and extract **Source code (zip)** from [GitHub Release v1.1.2](https://github.com/jmikule/FibreMorphNet/releases/tag/v1.1.2).
2. Download [`FibreMorphNet_v1.pt`](https://github.com/jmikule/FibreMorphNet/releases/download/v1.1.2/FibreMorphNet_v1.pt) and place it in `src/fibremorphnet/`, next to `FibreMorphNet_GUI.py`.
3. In any supported Python environment with the dependencies in [`requirements.txt`](../requirements.txt) installed, run these commands from the extracted repository root.

   ```text
   cd src
   python -m fibremorphnet
   ```

If you need to install the dependencies, run `python -m pip install -r requirements.txt` from the repository root using that environment's Python.

## Troubleshooting

| Problem | Suggested action |
| --- | --- |
| Python command not found | Check the Python installation and PATH, or use the full path to a supported interpreter. |
| No compatible package or wheel | Check Python version, 64-bit architecture and operating system. Try a fresh environment with a supported interpreter. |
| Permission error during installation | Install into a virtual environment in a user-writable folder. Administrator privileges are not normally needed. |
| Conflicting dependencies | Use a fresh environment for FibreMorphNet. |
| Application does not open | Run the module from a terminal to see the error message. On Linux, also check Qt system libraries and the desktop session. |
| GPU not detected | Follow the [CUDA guide](CUDA.md) and check CUDA availability using the same interpreter that launches the application. |
| Default model cannot be loaded | Check that the installation includes its packaged checkpoint and calibration assets. |

See the [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/) for CPU and CUDA build availability.
