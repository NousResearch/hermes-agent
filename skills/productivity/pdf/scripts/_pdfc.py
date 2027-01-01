"""Optional native `pdfc` backend dispatcher for the PDF skill helper scripts.

Looks for the `hermes-pdfc` Rust binary (built from `../native` or installed on PATH).
When unavailable — or when an input triggers a fallback-worthy runtime error — callers
transparently fall back to the pure-Python `pypdf`/`pdfplumber`/`reportlab` path.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

_BINARY_NAME = "hermes-pdfc.exe" if sys.platform == "win32" else "hermes-pdfc"
_LOCAL_BINARY = (
    Path(__file__).resolve().parent.parent
    / "native"
    / "target"
    / "release"
    / _BINARY_NAME
)
# Exit codes that represent intentional CLI/validation outcomes (success, bad args,
# encrypted input, out-of-range/missing option) rather than an internal fallback trigger.
_TERMINAL_CODES = frozenset({0, 2, 3, 4})


def find_binary() -> str | None:
    """Return the path to `hermes-pdfc` if available, else None."""
    if _LOCAL_BINARY.is_file():
        return str(_LOCAL_BINARY)
    return shutil.which("hermes-pdfc")


def try_run(subcommand: str, args: list[str]) -> int | None:
    """Run `hermes-pdfc <subcommand> <args...>` if available.

    Returns the process exit code when `hermes-pdfc` handled the request (including
    expected CLI errors 2/3/4), or `None` when the caller should fall back to Python.
    """
    binary = find_binary()
    if binary is None:
        return None
    try:
        proc = subprocess.run(
            [binary, subcommand, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError:
        return None
    if proc.returncode in _TERMINAL_CODES:
        if proc.stdout:
            sys.stdout.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        return proc.returncode
    return None
