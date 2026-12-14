"""Stage the SDK only, then build both distributions offline using the selected Python."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "packages" / "nous-hermes-plugin-sdk"


def _stage(stage: Path) -> None:
    for name in ("pyproject.toml", "README.md"):
        shutil.copyfile(METADATA / name, stage / name)
    package = ROOT / "hermes_sdk"
    for path in sorted(package.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"unexpected link in SDK: {path.name}")
        if not path.is_file() or (
            path.suffix not in {".py", ".pyi"} and path.name != "py.typed"
        ):
            continue
        target = stage / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def build(out_dir: Path) -> tuple[Path, Path]:
    """Do not run the root setup script, write egg-info into the checkout, or resolve dependencies."""
    out_dir = out_dir.resolve()
    with TemporaryDirectory(prefix="hermes-sdk-build-") as directory:
        stage = Path(directory)
        _stage(stage)
        artifacts = stage / "dist"
        artifacts.mkdir()
        # Isolated mode excludes the working tree, user site and PYTHONPATH. Use
        # independent backend processes so that build command state cannot leak.
        for action in ("build_sdist", "build_wheel"):
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    f"from setuptools.build_meta import {action}; {action}('dist')",
                ],
                cwd=stage,
                check=True,
                timeout=120,
            )
        (wheel,) = artifacts.glob("*.whl")
        (sdist,) = artifacts.glob("*.tar.gz")
        out_dir.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy2(wheel, out_dir)), Path(shutil.copy2(sdist, out_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", "--outdir", "--out", "-o", type=Path, default=ROOT / "dist"
    )
    args = parser.parse_args()
    for path in build(args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
