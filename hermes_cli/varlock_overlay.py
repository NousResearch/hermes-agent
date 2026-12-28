from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


def varlock_mode() -> str:
    return os.environ.get("HERMES_ENV_MODE", "classic").strip().lower()


def varlock_schema_path(home: Path) -> Path:
    custom = os.environ.get("HERMES_VARLOCK_SCHEMA", "").strip()
    if custom:
        return Path(custom)
    return Path(home) / ".env.schema"


def resolve_varlock_values(home: Path) -> dict[str, str]:
    mode = varlock_mode()
    if mode not in {"auto", "varlock"}:
        return {}

    schema = varlock_schema_path(home)
    if not schema.is_file():
        if mode == "varlock":
            raise FileNotFoundError(f"HERMES_ENV_MODE=varlock but schema not found: {schema}")
        return {}

    exe = shutil.which("varlock")
    if not exe:
        if mode == "varlock":
            raise RuntimeError("HERMES_ENV_MODE=varlock but 'varlock' CLI is not in PATH")
        return {}

    proc = subprocess.run(
        [exe, "load", "--path", str(schema.parent), "--format", "json"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        if mode == "varlock":
            raise RuntimeError(f"varlock load failed ({proc.returncode}): {msg}")
        return {}

    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        if mode == "varlock":
            raise RuntimeError(f"varlock output is not valid JSON: {exc}") from exc
        return {}

    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v is not None}
