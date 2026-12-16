"""Effective project instructions for a Desktop project: what each of its folders loads, and an editor
for the folder's own ``.hermes.md``.

The preview reads through ``agent.context_file_sources.list_context_file_sources``, the same discovery walk
the system prompt uses, so it cannot drift from what a new chat started in that folder loads. Folders whose
rendered rules differ (what the prompt carries: frontmatter stripped, capped at the configured model's
context-file limit) are reported as a conflict: a new chat follows the rules of the folder it starts in. Every
file is read once, under the context-file read deadline.

A save writes only the folder's own ``.hermes.md`` (or an existing ``HERMES.md`` at the folder root) and
only after verifying both revision and file identity. The check and rename are separate operations;
an external editor can still win the gap between them. It refuses a symlinked target and a hosted scope (where this host's project files are not
loaded at all). Context files are read when a chat's system prompt is built, so a save changes new chats
only; a running chat keeps its prompt.
"""

from __future__ import annotations

import contextvars
import hashlib
import os
import threading
from pathlib import Path
from typing import Any, Optional

_EDITABLE_NAMES = (".hermes.md", "HERMES.md")
# An editable file that could not be read (timeout, permissions): matches no file's digest, so a save
# against it answers StaleRevision (or refuses while still unreadable), never overwriting unseen content.
_UNREADABLE_REVISION = "unreadable"
# App saves serialize their final check-and-replace, so two saves on the same revision cannot both win.
_SAVE_LOCK = threading.Lock()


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


def _current_revision(path: Path) -> str:
    """Revision of *path* on disk, read under the context-file deadline. A file that cannot be read (timeout,
    permissions) refuses the save: what is in it is unknown, so it is never overwritten."""
    from agent.prompt_builder import _read_with_timeout

    def read_revision() -> tuple[os.stat_result, str]:
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            data = stream.read()
        return opened, revision_of(data)

    try:
        result = _read_with_timeout(path, read_revision, None)
        if not isinstance(result, tuple):
            raise PermissionError("read timed out")
        opened, revision = result
        # An editor can replace the name while we hash the old inode. Also
        # reject in-place writes and a newly inserted symlink, without following it.
        current = path.lstat()
        if (not os.path.samestat(opened, current) or opened.st_size != current.st_size
                or opened.st_mtime_ns != current.st_mtime_ns or opened.st_ctime_ns != current.st_ctime_ns):
            raise StaleRevision(_UNREADABLE_REVISION)
        return revision
    except FileNotFoundError:
        return ""
    except OSError as exc:
        raise PermissionError(f"{path.name} could not be read: {exc}") from exc


def _editable(folder: Path, unreadable: frozenset[str] = frozenset()) -> dict[str, Any]:
    """The folder's own instruction file. A file discovery already found *unreadable* is not opened again."""
    from agent.prompt_builder import read_bytes_with_timeout

    path = _editable_path(folder)
    row = {"path": str(path), "exists": path.exists(), "symlink": path.is_symlink(), "content": "",
           "revision": ""}
    if row["symlink"] or not row["exists"]:
        return row
    try:
        data = None if str(path) in unreadable else read_bytes_with_timeout(path)
    except FileNotFoundError:
        return row | {"exists": False}
    except OSError:
        data = None
    if data is None:
        return row | {"revision": _UNREADABLE_REVISION}
    return row | {"content": data.decode("utf-8-sig", errors="replace"), "revision": revision_of(data)}


def _rules_fingerprint(path: Path, context_length: Optional[int], discovered: list) -> str:
    """Identity of the rules a new chat in *path* gets: the rendered project-context section (YAML frontmatter
    stripped, truncated at the same cap), from the discovery snapshot. Only the generated truncation marker
    names the folder (its read_file pointer), so only that pointer is masked and identical files in two folders
    match; the authored text is hashed as written. Rendered in a copied context with its own warning list:
    ``drain_truncation_warnings`` empties the caller's list in place, so a copy would otherwise append to it
    and queue the preview's truncation onto the caller's next chat."""
    from agent import prompt_builder as pb

    def render() -> str:
        pb._truncation_warnings.set(None)
        return pb.render_project_context(path, context_length, discovered)

    rendered = contextvars.copy_context().run(render)
    hint = pb.TRUNCATION_READ_HINT
    return hashlib.sha256(rendered.replace(hint + str(path), hint + "<folder>").encode()).hexdigest()


def folder_instructions(folder: str, *, primary: bool,
                        context_length: Optional[int] = None) -> tuple[dict[str, Any], Optional[str]]:
    """One folder's context files in load priority order (``loaded`` / ``shadowed`` / ...), plus its own
    ``.hermes.md`` as the editable layer, and the fingerprint of the rules it renders (None for a missing
    or unread folder). *context_length* is the window a new chat's model has (None = the flat floor).
    Under a managed (hosted) scope nothing on this host is read: those prompts never load these files, so
    their content is not this caller's to see or edit."""
    from agent import prompt_builder as pb
    from agent.context_file_sources import list_context_file_sources

    path = Path(folder).expanduser()
    row: dict[str, Any] = {"path": str(path), "primary": primary, "exists": path.is_dir(), "sources": [],
                           "editable": None}
    resolved = pb._context_cwd_path(str(path)) if row["exists"] and read_only_reason() is None else None
    if resolved is None:
        return row, None
    discovered = pb.discover_context_files(resolved)
    sources = list_context_file_sources(cwd=str(path), context_length=context_length, skip_soul=True,
                                        discovered=discovered)
    unreadable = frozenset(s["path"] for s in sources if s["status"] == "unreadable")
    row["sources"] = [{k: s[k] for k in ("label", "path", "status", "loaded", "est_tokens")} for s in sources]
    row["editable"] = _editable(path, unreadable)
    return row, _rules_fingerprint(resolved, context_length, discovered)


def project_instructions(folders: list[tuple[str, bool]], *, context_length: Optional[int] = None) -> dict[str, Any]:
    """Every folder of a project with what it loads. ``conflict`` is true when two folders render different
    rules, so a new chat's rules depend on the folder it starts in (the primary one by default)."""
    pairs = [folder_instructions(path, primary=primary, context_length=context_length) for path, primary in folders]
    conflict = len({fp for _row, fp in pairs if fp is not None}) > 1
    return {"folders": [row for row, _fp in pairs], "conflict": conflict, "read_only_reason": read_only_reason()}


def save_instructions(folder: str, content: str, revision: str) -> dict[str, Any]:
    """Write ``content`` to the folder's own instruction file when ``revision`` matches the file on disk
    (``""`` = the caller saw no file). The new content is staged first and the revision re-checked right
    before the rename, so an outside edit landing while the bytes are written is refused, not overwritten.
    The file keeps its permission bits and owner. Answers the folder's refreshed editable layer."""
    from utils.files import atomic_write_bytes

    if (reason := read_only_reason()) is not None:
        raise PermissionError(f"project instructions are read-only here ({reason})")
    path = Path(folder).expanduser()
    if not path.is_dir():
        raise ValueError(f"not a folder: {folder}")
    target = _editable_path(path)

    def check() -> None:
        if target.is_symlink():
            raise PermissionError(f"{target.name} is a link; edit the file it points to instead")
        if (current := _current_revision(target)) != revision:
            raise StaleRevision(current)

    body = content if content.endswith("\n") or not content else content + "\n"
    with _SAVE_LOCK:
        check()
        atomic_write_bytes(target, body.encode("utf-8"), tmp_prefix=f".{target.name}.", preserve_owner=True,
                           before_replace=check)
    return _editable(path)
