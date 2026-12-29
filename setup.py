from pathlib import Path

from setuptools import setup

checkpoint = Path(__file__).resolve().parent / "src" / "fibremorphnet" / "FibreMorphNet_v1.pt"
if not checkpoint.is_file():
    raise SystemExit(
        "The release checkpoint is required to build FibreMorphNet. "
        "Use python tools/build_release.py --checkpoint /path/to/FibreMorphNet_v1.pt. "
        "The checkpoint is available from the GitHub release."
    )

setup()
