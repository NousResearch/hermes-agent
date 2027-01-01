"""Where npm sits in a staged tree."""
from __future__ import annotations

from pathlib import Path

from pm.filesystem import remove_tree, retry_held

_POSIX = ("lib/node_modules/npm", "bin/npm", "bin/npx")
_WINDOWS = ("node_modules/npm", "npm", "npm.cmd", "npm.ps1", "npx", "npx.cmd", "npx.ps1")


def drop_bundled_npm(staged: Path, target: str, bionic_prefix: str) -> None:
    """Delete node's own npm, so the pinned npm package is the only one on any PATH.

    The bundled copy lags the pinned one and wins on a PATH that lists node's directory first.
    Termux's node deb keeps its tree under ``bionic_prefix``.
    """
    win = target.startswith("win32")
    root = staged / bionic_prefix if target == "linux-arm64-bionic" else staged
    for rel in _WINDOWS if win else _POSIX:
        path = root / rel
        if path.is_dir() and not path.is_symlink():
            remove_tree(path)
        else:
            retry_held(lambda: path.unlink(missing_ok=True))


def npm_global_root(prefix: Path, target: str) -> Path:
    """The global root npm installs into under ``--prefix``. npm resolves this path
    while building the ideal tree, before reify creates anything, so it has to
    exist when the self-install starts (npm >= 11.19 realpaths it and exits ENOENT
    lstat <prefix>/lib on a bare prefix tree)."""
    return prefix / "node_modules" if target.startswith("win32") else prefix / "lib" / "node_modules"
