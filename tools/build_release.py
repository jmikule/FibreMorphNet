"""Build a FibreMorphNet wheel with the published, bundled checkpoint."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("src/fibremorphnet")
CHECKPOINT = "FibreMorphNet_v1.pt"
CHECKPOINT_SHA256 = "fe530a3682f5496cd559e1bfd28c2efa7bbad39ba63b547e26c18c5a9403c29a"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--local-test", action="store_true", help="Append +local.1 to the version.")
    args = parser.parse_args()

    with args.checkpoint.open("rb") as checkpoint:
        checksum = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if checksum != CHECKPOINT_SHA256:
        parser.error("The checkpoint checksum differs from LICENSE_WEIGHTS.txt.")

    with tempfile.TemporaryDirectory(prefix="fibremorphnet-build-") as temp:
        stage = Path(temp) / "source"
        shutil.copytree(
            ROOT,
            stage,
            ignore=shutil.ignore_patterns(
                ".git", ".venv", ".venv-*", "__pycache__", "*.egg-info",
                ".pytest_cache", "dist", "build", CHECKPOINT,
            ),
        )
        shutil.copyfile(args.checkpoint, stage / PACKAGE / CHECKPOINT)
        shutil.copyfile(stage / "CITATION.txt", stage / PACKAGE / "CITATION.txt")
        if args.local_test:
            init = stage / PACKAGE / "__init__.py"
            source = init.read_text(encoding="utf-8")
            lines = source.splitlines(keepends=True)
            line_index = next(i for i, line in enumerate(lines) if line.startswith('__version__ = "'))
            public_version = lines[line_index].split('"')[1]
            lines[line_index] = f'__version__ = "{public_version}+local.1"\n'
            init.write_text("".join(lines), encoding="utf-8")

        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--outdir", str(args.out_dir.resolve()), str(stage)],
            check=True,
        )


if __name__ == "__main__":
    main()
