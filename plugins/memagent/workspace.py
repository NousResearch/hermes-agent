"""Project identity and on-disk layout for the memagent plugin.

A project book is keyed by the nearest enclosing workspace root, not by the current
directory alone, so running Hermes from ``repo/`` or ``repo/src/`` reaches the same book.
Everything is stored under ``<hermes_home>/memagent/`` — plugins never write into the
user's repository or the core memory files.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

# A directory carrying one of these is treated as a workspace root. Ordered from the most
# specific to the most generic; the first marker found walking upward wins the same directory.
PROJECT_MARKERS: tuple[str, ...] = (
    ".git",
    ".hg",
    ".svn",
    "pyproject.toml",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "composer.json",
    "Gemfile",
)

# Upward scan stops here, so a stray marker next to the drive root cannot capture every home
# directory on the machine.
MAX_SCAN_DEPTH = 6

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def find_project_root(start: Path) -> Path:
    """Nearest ancestor of *start* carrying a project marker, else *start* itself."""
    try:
        current = start.resolve()
    except OSError:
        current = start.absolute()
    candidate = current
    for _ in range(MAX_SCAN_DEPTH):
        if any((candidate / marker).exists() for marker in PROJECT_MARKERS):
            return candidate
        if candidate.parent == candidate:
            break
        candidate = candidate.parent
    return current


def project_key(root: Path) -> str:
    """Directory-name slug plus a path digest: readable, stable and collision-free."""
    text = str(root).replace("\\", "/")
    if os.name == "nt":
        # Windows paths are case-insensitive; keep one book for C:\Repo and c:\repo.
        text = text.casefold()
    digest = hashlib.sha256(text.rstrip("/").encode("utf-8", "replace")).hexdigest()[:10]
    slug = _UNSAFE.sub("-", root.name or "project").strip("-.")[:40] or "project"
    return f"{slug.lower()}-{digest}"


def safe_name(value: str, *, fallback: str = "session") -> str:
    """Filesystem-safe component for session ids and similar opaque values."""
    cleaned = _UNSAFE.sub("-", value or "").strip("-.")
    return cleaned[:80] or fallback


def memagent_root(home: Path) -> Path:
    return Path(home) / "memagent"


def global_book_path(home: Path) -> Path:
    return memagent_root(home) / "global.json"


def project_dir(home: Path, key: str) -> Path:
    return memagent_root(home) / "projects" / safe_name(key, fallback="project")


def project_book_path(home: Path, key: str) -> Path:
    return project_dir(home, key) / "project.json"


def sessions_dir(home: Path, key: str) -> Path:
    return project_dir(home, key) / "sessions"


def session_task_path(home: Path, key: str, session_id: str) -> Path:
    return sessions_dir(home, key) / f"{safe_name(session_id)}.json"
