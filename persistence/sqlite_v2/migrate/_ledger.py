"""The durable JSON markers of a migration (``MIGRATION.json``, ``SWITCH.json``, ``CHECKS.json``, ``ROLLBACK.json``)
and the fsync helpers every rename of the switch uses.

A marker is written by temp file, fsync, ``os.replace`` and a directory fsync, so after a kill it holds either its
previous or its new content, never a torn one.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

from utils.files import atomic_json_write, fsync_directory

__all__ = ["fsync_directory", "fsync_file", "read", "sha256_file", "write"]


def write(path: Path, data: dict[str, Any]) -> None:
    """Replace marker ``path`` with ``data`` durably."""
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, data, mode=0o600, fsync_dir=True)


def read(path: Path) -> Optional[dict[str, Any]]:
    """Marker ``path``'s content, None when it does not exist."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def fsync_file(path: Path) -> None:
    """fsync one file's content (O_RDWR: Windows refuses to flush a read-only descriptor; O_BINARY: opened as text for
    writing, Windows cuts a final 0x1A off the file)."""
    fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sha256_file(path: Path) -> str:
    """The sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
