"""Effective project instructions for a Desktop project: what each of its folders loads, and an editor
for the folder's own ``.hermes.md``.

The preview reads through ``agent.context_file_sources.list_context_file_sources``, the same discovery walk
the system prompt uses, so it cannot drift from what a new chat started in that folder loads. Folders whose
loaded files differ are reported as a conflict: a new chat follows the rules of the folder it starts in.

A save writes only the folder's own ``.hermes.md`` (or an existing ``HERMES.md`` at the folder root) and
only when the caller's revision still matches the file on disk, so an edit made outside the app is never
overwritten. It refuses a symlinked target and a hosted scope (where this host's project files are not
loaded at all). Context files are read when a chat's system prompt is built, so a save changes new chats
only; a running chat keeps its prompt.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

_EDITABLE_NAMES = (".hermes.md", "HERMES.md")


class StaleRevision(Exception):
    """The instruction file changed since the caller read it."""

    def __init__(self, current: str):
        super().__init__("the instructions file changed on disk since it was opened")
        self.current = current


def revision_of(data: Optional[bytes]) -> str:
    """Revision token for a file's bytes; ``""`` for a file that does not exist."""
    return "" if data is None else hashlib.sha256(data).hexdigest()


def read_only_reason() -> Optional[str]:
    """``"hosted"`` when this host's project files are not loaded into prompts (the prompt builder's own
    gate), else ``None``."""
    from agent.safe_worker_policy import safe_worker_enabled
    from tools.context import host_feature_enabled

    return "hosted" if safe_worker_enabled() or not host_feature_enabled("context_files") else None


def _editable_path(folder: Path) -> Path:
    return next((folder / n for n in _EDITABLE_NAMES if (folder / n).is_file()), folder / _EDITABLE_NAMES[0])


def _read_bytes(path: Path) -> Optional[bytes]:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _editable(folder: Path) -> dict[str, Any]:
    path = _editable_path(folder)
    data = None if path.is_symlink() else _read_bytes(path)
    return {"path": str(path), "exists": data is not None, "symlink": path.is_symlink(),
            "content": "" if data is None else data.decode("utf-8-sig", errors="replace"),
            "revision": revision_of(data)}


def _fingerprint(sources: list[dict[str, Any]]) -> str:
    """Identity of what a chat in this folder loads: the loaded files' bytes, in load order."""
    digest = hashlib.sha256()
    for src in sources:
        if src["loaded"]:
            digest.update(revision_of(_read_bytes(Path(src["path"])) or b"").encode())
    return digest.hexdigest()


def folder_instructions(folder: str, *, primary: bool) -> dict[str, Any]:
    """One folder's context files in load priority order (``loaded`` / ``shadowed`` / ...), plus its own
    ``.hermes.md`` as the editable layer. Under a managed (hosted) scope nothing on this host is read:
    those prompts never load these files, so their content is not this caller's to see or edit."""
    from agent.context_file_sources import list_context_file_sources

    path = Path(folder).expanduser()
    readable = path.is_dir() and read_only_reason() is None
    sources = list_context_file_sources(cwd=str(path), skip_soul=True) if readable else []
    return {"path": str(path), "primary": primary, "exists": path.is_dir(),
            "sources": [{k: s[k] for k in ("label", "path", "status", "loaded", "est_tokens")} for s in sources],
            "editable": _editable(path) if readable else None, "_fingerprint": _fingerprint(sources)}


def project_instructions(folders: list[tuple[str, bool]]) -> dict[str, Any]:
    """Every folder of a project with what it loads. ``conflict`` is true when two folders load different
    rules, so a new chat's rules depend on the folder it starts in (the primary one by default)."""
    rows = [folder_instructions(path, primary=primary) for path, primary in folders]
    conflict = len({row.pop("_fingerprint") for row in rows if row["exists"]}) > 1
    return {"folders": rows, "conflict": conflict, "read_only_reason": read_only_reason()}


def save_instructions(folder: str, content: str, revision: str) -> dict[str, Any]:
    """Write ``content`` to the folder's own instruction file when ``revision`` matches the file on disk
    (``""`` = the caller saw no file). Answers the folder's refreshed editable layer."""
    if (reason := read_only_reason()) is not None:
        raise PermissionError(f"project instructions are read-only here ({reason})")
    path = Path(folder).expanduser()
    if not path.is_dir():
        raise ValueError(f"not a folder: {folder}")
    target = _editable_path(path)
    if target.is_symlink():
        raise PermissionError(f"{target.name} is a link; edit the file it points to instead")
    current = revision_of(_read_bytes(target))
    if current != revision:
        raise StaleRevision(current)
    body = content if content.endswith("\n") or not content else content + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(body)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return _editable(path)
