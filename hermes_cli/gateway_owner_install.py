"""Whether the files a running gateway was started from still exist.

A Windows package update deletes the old package folder under a gateway that keeps running. Python
files are not locked, so every later lazy import or data-file read in that process fails and no turn
can finish (#168592). Its control socket still answers, so only the disk can tell.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def install_gone(root: Path) -> bool:
    """True only when both entry files of the tree at *root* are missing. Two of them, because a git
    checkout replaces files one at a time; an unreadable path proves nothing."""
    for name in ("hermes_bootstrap.py", os.path.join("hermes_cli", "main.py")):
        try:
            os.stat(root / name)
            return False
        except FileNotFoundError:
            continue
        except OSError:
            return False
    return True


def owner_install_gone(home: str | Path) -> bool:
    """:func:`install_gone` for the gateway whose ``gateway_state.json`` is in *home*. A record that does
    not name ``<root>/hermes_cli/main.py`` (an exe launcher, an unreadable file) proves nothing."""
    try:
        record = json.loads((Path(home) / "gateway_state.json").read_text(encoding="utf-8-sig"))
        entry = Path(record["argv"][0])
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return False
    if not entry.is_absolute() or entry.name != "main.py" or entry.parent.name != "hermes_cli":
        return False
    return install_gone(entry.parent.parent)
