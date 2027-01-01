#!/usr/bin/env python3
"""Generate gateway wire models from the prose-free client OpenAPI document.

    python scripts/generate_gateway_wire.py tests/fixtures/gateway_client_openapi.json \\
        > tools/connectors/gateway/generated_wire.py

Uses the pinned ``datamodel-code-generator`` release via ``uvx`` (dev-only; zero runtime dependency).
"""

from pathlib import Path
import shutil
import subprocess
import sys

DATAMODEL_CODEGEN_SPEC = "datamodel-code-generator==0.117.0"
DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "gateway_client_openapi.json"


def generate(input_path: Path) -> str:
    uvx = shutil.which("uvx")
    if uvx is None:
        raise RuntimeError("uvx is required on PATH to run datamodel-code-generator")
    cmd = [
        uvx,
        "--from",
        DATAMODEL_CODEGEN_SPEC,
        "datamodel-codegen",
        "--input",
        str(input_path),
        "--input-file-type",
        "openapi",
        "--output-model-type",
        "pydantic_v2.BaseModel",
        "--target-python-version",
        "3.11",
        "--use-union-operator",
        "--use-standard-collections",
        "--disable-timestamp",
        "--disable-future-imports",
        "--snake-case-field",
        "--allow-population-by-field-name",
        "--extra-fields",
        "ignore",
        "--strict-nullable",
        "--formatters",
        "builtin",
        "--no-use-annotated",
        "--use-default-kwarg",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True, timeout=120)
    return result.stdout


def main(argv: list[str]) -> int:
    source = Path(argv[1]) if len(argv) > 1 and argv[1] != "-" else DEFAULT_INPUT
    sys.stdout.write(generate(source))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
