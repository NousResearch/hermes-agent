"""Check the SDK in Agent's build_py output or an existing Agent package root."""

import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory


def check(root: Path) -> None:
    sys.path.insert(0, str(root))
    sdk = import_module("hermes_sdk")
    package = root / "hermes_sdk"
    if not (package / "__init__.py").samefile(sdk.__file__):
        raise SystemExit(f"Imported {sdk.__file__} instead of {package}")
    if not (package / "py.typed").is_file():
        raise SystemExit(f"Missing {package / 'py.typed'}")
    sdk.Plugin()
    api = json.loads((root / "hermes_cli/data/plugin_api.json").read_bytes())
    for group in api["groups"]:
        for entry in group["entries"]:
            if entry.startswith("hermes_sdk."):
                module = import_module(entry.partition(":")[0])
                if not module.__file__ or not Path(
                    module.__file__
                ).resolve().is_relative_to(package.resolve()):
                    raise SystemExit(
                        f"Expected {entry} in {package}, imported {module.__file__}"
                    )
    print(f"SDK imports and typing marker OK: {package}")


if __name__ == "__main__":
    if sys.argv[1:]:
        check(Path(sys.argv[1]).resolve())
    else:
        script = Path(__file__).resolve()
        with TemporaryDirectory() as stage:
            lib = Path(stage) / "lib"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "setup.py",
                    "-q",
                    "egg_info",
                    "--egg-base",
                    stage,
                    "build_py",
                    "--build-lib",
                    lib,
                ],
                cwd=script.parents[2],
                check=True,
                timeout=120,
            )
            subprocess.run(
                [sys.executable, "-IB", script, lib], cwd=stage, check=True, timeout=60
            )