"""Boot-time file identity for the gateway executable and the ``hermes_cli`` package.

``gateway_state.json`` stores this so Desktop can tell a deleted or in-place-replaced
install from a stale owner whose files are still the ones it booted from. Older
records without the field stay readable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def _stamp(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    try:
        resolved = str(Path(path).resolve())
        info = os.stat(resolved)
    except OSError:
        return {"path": path, "missing": True}
    return {
        "path": resolved,
        # Strings: nanosecond mtimes exceed JavaScript's safe integer range.
        "ino": str(int(info.st_ino)),
        "dev": str(int(info.st_dev)),
        "mtime_ns": str(int(info.st_mtime_ns)),
        "size": str(int(info.st_size)),
    }


def install_identity() -> dict[str, Any]:
    """Identity of this process's executable and ``hermes_cli`` package file."""
    import sys

    package = None
    try:
        import hermes_cli

        package = getattr(hermes_cli, "__file__", None)
    except (ImportError, AttributeError, OSError):
        package = None
    return {"executable": _stamp(sys.executable), "package": _stamp(package)}


def identity_replaced(recorded: Any) -> bool:
    """True when a recorded stamp no longer matches the file now at that path."""
    if not isinstance(recorded, dict):
        return False
    for key in ("executable", "package"):
        stamp = recorded.get(key)
        if not isinstance(stamp, dict) or not isinstance(stamp.get("path"), str):
            continue
        current = _stamp(stamp["path"])
        if current is None or current.get("missing"):
            return True
        for field in ("ino", "dev", "mtime_ns", "size"):
            if field in stamp and str(stamp.get(field)) != str(current.get(field)):
                return True
    return False
