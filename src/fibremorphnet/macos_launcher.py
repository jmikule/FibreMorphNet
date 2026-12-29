"""Create a Finder application that launches the existing Python environment."""

import os
from pathlib import Path
import plistlib
from shlex import quote
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image

from . import __version__


APPLICATIONS = Path("/Applications")
BUNDLE_ID = "org.fibremorphnet.python-launcher"
LAUNCH_SCRIPT = "launch-fibremorphnet.sh"
APPLET_SCRIPT = """
on run
    set launcherPath to POSIX path of (path to resource "launch-fibremorphnet.sh")
    do shell script ("/bin/sh " & (quoted form of launcherPath))
end run
"""


def _run_mac_tool(*arguments):
    try:
        result = subprocess.run(arguments, capture_output=True, encoding="utf-8",
                                errors="replace", timeout=30)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"macOS did not finish running {Path(arguments[0]).name} in time.") from exc
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"Could not run {Path(arguments[0]).name}.")


def _matches_existing(app: Path, launch_script: str) -> bool:
    if app.is_symlink():
        return False
    contents = app / "Contents"
    try:
        with (contents / "Info.plist").open("rb") as file:
            info = plistlib.load(file)
        return (info.get("CFBundleIdentifier") == BUNDLE_ID
                and (contents / "Resources" / LAUNCH_SCRIPT).read_text(encoding="utf-8") == launch_script)
    except (OSError, ValueError, plistlib.InvalidFileException, AttributeError):
        return False


def create_macos_launcher() -> Path:
    if sys.platform != "darwin":
        raise RuntimeError("The Applications launcher is available on macOS.")
    if not sys.executable or not Path(sys.executable).is_file():
        raise RuntimeError("Could not locate the Python environment running FibreMorphNet.")

    # Keep the virtual environment path, including any symlink to its base interpreter.
    interpreter = quote(sys.executable)
    launch_script = (
        "#!/bin/sh\n"
        f"python={interpreter}\n"
        'if [ ! -x "$python" ]; then\n'
        "    printf '%s\\n' 'The Python environment for FibreMorphNet is unavailable.' >&2\n"
        "    exit 1\n"
        "fi\n"
        '"$python" -c "import fibremorphnet" || exit $?\n'
        '"$python" -m fibremorphnet </dev/null >/dev/null 2>&1 &\n'
    )
    destination = APPLICATIONS / "FibreMorphNet.app"
    if destination.exists() or destination.is_symlink():
        if _matches_existing(destination, launch_script):
            return destination
        raise RuntimeError("FibreMorphNet.app already exists in Applications. Move it before creating a new launcher.")

    try:
        # Stage a complete bundle in the destination directory before making it visible in Finder.
        with TemporaryDirectory(prefix=".fibremorphnet-launcher-", dir=APPLICATIONS) as tmp:
            bundle = Path(tmp) / destination.name
            _run_mac_tool("/usr/bin/osacompile", "-o", str(bundle), "-e", APPLET_SCRIPT)
            contents = bundle / "Contents"
            resources = contents / "Resources"
            (resources / LAUNCH_SCRIPT).write_text(launch_script, encoding="utf-8")
            with Image.open(Path(__file__).with_name("FibreMorphNet_256.png")) as image:
                image.save(resources / "FibreMorphNet.icns", format="ICNS")
            plist = contents / "Info.plist"
            with plist.open("rb") as file:
                info = plistlib.load(file)
            info.update(
                CFBundleIdentifier=BUNDLE_ID,
                CFBundleName="FibreMorphNet",
                CFBundleDisplayName="FibreMorphNet",
                CFBundleIconFile="FibreMorphNet.icns",
                CFBundleShortVersionString=__version__,
            )
            with plist.open("wb") as file:
                plistlib.dump(info, file)
            _run_mac_tool("/usr/bin/codesign", "--force", "--sign", "-", str(bundle))
            _run_mac_tool("/usr/bin/codesign", "--verify", "--strict", str(bundle))
            if destination.exists() or destination.is_symlink():
                raise RuntimeError("FibreMorphNet.app already exists in Applications.")
            bundle.rename(destination)
    except PermissionError as exc:
        raise RuntimeError("Creating FibreMorphNet.app requires write access to /Applications.") from exc
    return destination
