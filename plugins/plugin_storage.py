"""Per-plugin persistent storage: ``<hermes home>/plugin-data/<name>/``.

Plugins must NOT park state in ``<hermes home>/plugins/<name>/`` (the install dir, deleted by
``remove`` and git-pulled by ``update``). Secrets are deliberately NOT part of this convention —
credential reads go through ``agent.secret_scope`` / ``.env``.
Usage: ``plugin_data_dir("my-plugin") / "state.json"``; ``plugin_db("my-plugin")`` → ``data.db``.
"""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pm.filesystem import lock_path, unlock_fd

__all__ = ["file_lock", "plugin_data_dir", "plugin_db"]

# Mirrors the plugin-name shape `hermes plugins install` accepts (no separators/traversal).
_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


def _validate_name(name: str) -> str:
    if not _NAME_RE.fullmatch(name) or ".." in name:
        raise ValueError(f"invalid plugin name for storage: {name!r}")
    return name


@contextmanager
def file_lock(path: str | Path, *, timeout: float | None = None) -> Iterator[None]:
    """Hold an exclusive process-shared lock, creating its file and parents if needed.

    ``None`` waits indefinitely; ``0`` tries once. Contention past the budget raises
    ``TimeoutError``; other filesystem errors propagate unchanged. The file remains
    after release so concurrent users keep locking the same file.
    """
    path = Path(path)
    fd = lock_path(path, create_dir=True, timeout=timeout)
    if fd is None:
        raise TimeoutError(f"Timed out waiting for file lock: {path}")
    try:
        yield
    finally:
        unlock_fd(fd)
        os.close(fd)


def plugin_data_dir(name: str) -> Path:
    """Return (and create) ``<hermes home>/plugin-data/<name>/``; resolves ``get_hermes_home()`` on
    every call so it follows the active profile — don't cache across profile switches.

    Raises ``FileNotFoundError`` when the active named profile was deleted or renamed (a session
    still bound to it) instead of recreating that profile's home."""
    from hermes_constants import get_hermes_home, mkdir_under_hermes_home
    return mkdir_under_hermes_home(get_hermes_home() / "plugin-data" / _validate_name(name))


def plugin_db(name: str, filename: str = "data.db") -> sqlite3.Connection:
    """Open ``<data dir>/<filename>``. WAL so a dashboard reader and a tool writer coexist;
    ``check_same_thread=False`` for the threaded FastAPI/tool env — caller owns transactions."""
    if Path(filename).name != filename or not filename:
        raise ValueError(f"invalid plugin db filename: {filename!r}")
    from hermes_cli.sqlite_util import open_db

    # WAL via the shared fallback helper: network filesystems degrade to DELETE and WAL-reset-bug
    # builds never enable it, instead of every plugin DB bypassing those rules with a raw PRAGMA.
    return open_db(plugin_data_dir(name) / filename, db_label=f"plugin-data/{name}/{filename}",
                   foreign_keys=True, row_factory=None, check_same_thread=False)
