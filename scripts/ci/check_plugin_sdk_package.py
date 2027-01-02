"""Check the SDK in Agent's build_py output or an existing Agent package root."""

import json
import subprocess
import sys
import tomllib
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


def build_python(root: Path) -> list[str]:
    """Keep build requirements out of the interpreter that checks the staged imports."""
    if find_spec("setuptools") is not None:
        return [sys.executable]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8-sig"))
    command = ["uv", "run", "--no-project", "--isolated", "--python", sys.executable]
    for dependency in project["build-system"]["requires"]:
        command.extend(("--with", dependency))
    return [*command, "python"]


def check(root: Path) -> None:
    sys.path.insert(0, str(root))
    sdk = import_module("hermes_sdk")
    package = root / "hermes_sdk"
    if not (package / "__init__.py").samefile(sdk.__file__):
        raise SystemExit(f"Imported {sdk.__file__} instead of {package}")
    if not (package / "py.typed").is_file():
        raise SystemExit(f"Missing {package / 'py.typed'}")
    sdk.Plugin()
    bindings = root / "hermes_cli" / "plugin_sdk"
    for name in (
        "activation",
        "adapters",
        "admission",
        "backends",
        "cli",
        "cron",
        "delivery",
        "facts",
        "http",
        "llm",
        "manifest",
        "model",
        "model_host",
        "model_publish",
        "platform",
        "policy",
        "runtime",
        "services",
        "sessions",
        "surface",
        "tasks",
    ):
        module = import_module(f"hermes_cli.plugin_sdk.{name}")
        if not module.__file__ or not (bindings / f"{name}.py").samefile(module.__file__):
            raise SystemExit(f"Expected {name} in {bindings}, imported {module.__file__}")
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
                    *build_python(script.parents[2]),
                    "-IB",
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