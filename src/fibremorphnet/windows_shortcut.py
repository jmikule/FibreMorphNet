"""Create a Windows desktop shortcut for the running FibreMorphNet installation."""

from importlib.metadata import PackageNotFoundError, distribution
import os
from pathlib import Path
import subprocess
import sys


_CREATE_SHORTCUT = """
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
try {
    $path = $env:FIBREMORPHNET_SHORTCUT_PATH
    $target = $env:FIBREMORPHNET_SHORTCUT_TARGET
    $shell = New-Object -ComObject WScript.Shell
    $link = $shell.CreateShortcut($path)
    if ((Test-Path -LiteralPath $path) -and
        ([IO.Path]::GetFileName($link.TargetPath) -ine 'fibremorphnet.exe')) {
        throw 'A shortcut called FibreMorphNet already points to another program.'
    }
    $link.TargetPath = $target
    $link.Arguments = ''
    $link.WorkingDirectory = $env:FIBREMORPHNET_SHORTCUT_WORK_DIR
    $link.IconLocation = $env:FIBREMORPHNET_SHORTCUT_ICON + ',0'
    $link.Description = 'FibreMorphNet'
    $link.Save()
    if ($shell.CreateShortcut($path).TargetPath -ine $target) {
        throw 'Windows did not save the requested shortcut target.'
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
"""


def _installed_launcher(package_dir: Path) -> Path:
    missing = "Install FibreMorphNet with pip in the current Python environment to create a shortcut."
    try:
        package = distribution("fibremorphnet")
    except PackageNotFoundError as exc:
        raise RuntimeError(missing) from exc
    if Path(package.locate_file("fibremorphnet")).resolve() == package_dir:
        for file in package.files or ():
            if file.name.lower() == "fibremorphnet.exe":
                launcher = Path(file.locate()).resolve()
                if launcher.is_file():
                    return launcher
    raise RuntimeError(missing)


def create_desktop_shortcut(desktop: Path) -> Path:
    if sys.platform != "win32":
        raise RuntimeError("Desktop shortcut creation is available on Windows.")
    if not desktop.is_dir():
        raise RuntimeError("The Windows desktop folder is unavailable.")

    package_dir = Path(__file__).resolve().parent
    launcher = _installed_launcher(package_dir)
    shortcut = desktop / "FibreMorphNet.lnk"
    icon = package_dir / "FibreMorphNet.ico"
    windows = os.environ.get("SystemRoot")
    if not windows:
        raise RuntimeError("The Windows system directory is unavailable.")
    powershell = Path(windows) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    work_dir = Path(sys.prefix).parent if sys.prefix != sys.base_prefix else Path.home()
    environment = {
        **os.environ,
        "FIBREMORPHNET_SHORTCUT_PATH": str(shortcut),
        "FIBREMORPHNET_SHORTCUT_TARGET": str(launcher),
        "FIBREMORPHNET_SHORTCUT_ICON": str(icon),
        "FIBREMORPHNET_SHORTCUT_WORK_DIR": str(work_dir),
    }
    try:
        result = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command", _CREATE_SHORTCUT],
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=15,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Windows did not finish creating the shortcut in time.") from exc
    if result.returncode or not shortcut.is_file():
        raise RuntimeError(result.stderr.strip() or "Windows could not create the desktop shortcut.")
    return shortcut
