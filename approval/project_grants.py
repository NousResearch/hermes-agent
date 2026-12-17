"""Project-lifetime approval grants (``approvals.project_scope``, opt-in).

A ``project`` answer to a dangerous-command prompt approves that finding for one project on one
profile, instead of the whole profile (``always`` → ``command_allowlist``) or one conversation
(``session``). It exists only where the gate can check, right before the command runs, which
project the command runs in:

* Offered only on the terminal command gate for the ``local`` backend, where the terminal tool
  names the host directory the command starts in (:func:`command_workspace`). execute_code,
  plugin actions, file writes and remote/container backends never offer it.
* The project is the nearest enclosing git work tree of that directory after resolving symlinks
  (``.git`` directory or worktree/submodule ``.git`` file). A directory outside any work tree has
  no project, so the choice is not offered.
* A grant is bound to the profile home that made it, the canonical root path, and the root
  directory's device/inode, so a sibling repository, a nested repository, a folder linked in from
  elsewhere (it resolves to its own real path) and another profile never inherit it. The
  device/inode pair also catches a project moved or replaced by a different folder, but a folder
  deleted and recreated at the same path can reuse the inode; revoke grants when retiring a project.
* Every check re-reads the active project; nothing is cached across commands.

Grants live in ``<HERMES_HOME>/approvals/project_grants.json``. ``hermes approvals project``
lists and revokes them. Stricter policy always wins because the gate consults grants only after
the floors (hardline, ``approvals.deny``), and unattended contexts never read them.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import threading
import time
from typing import Iterable, Iterator

logger = logging.getLogger(__name__)

# The host directory the command being guarded starts in, set by the terminal tool for the local
# backend only. Unset everywhere else, which is what keeps every other gate from offering scope.
_COMMAND_WORKSPACE: ContextVar[str] = ContextVar("hermes_approval_command_workspace", default="")

_STORE_LOCK = threading.Lock()
_STORE_VERSION = 1


@dataclass(frozen=True)
class ProjectIdentity:
    """Canonical identity of one project as seen by one profile."""

    root: str      # realpath of the git work-tree root
    device: int
    inode: int
    profile: str   # hermes_home_key() of the profile that runs the command

    def matches(self, record: dict) -> bool:
        return (record.get("root") == self.root and record.get("device") == self.device
                and record.get("inode") == self.inode and record.get("profile") == self.profile)


def project_scope_enabled() -> bool:
    """``approvals.project_scope``: off unless the operator turned it on."""
    from approval import context as approval_context
    return approval_context._get_approval_config().get("project_scope") is True


@contextmanager
def command_workspace(path: str | None) -> Iterator[None]:
    """Name the host directory a local command starts in for the duration of its guard check."""
    token = _COMMAND_WORKSPACE.set(str(path or ""))
    try:
        yield
    finally:
        _COMMAND_WORKSPACE.reset(token)


def _work_tree_root(start: Path) -> Path | None:
    """Nearest ancestor (inclusive) holding a ``.git`` entry; ``start`` is already resolved."""
    for candidate in (start, *start.parents):
        marker = candidate / ".git"
        if marker.is_dir() or marker.is_file():
            return candidate
    return None


def active_project() -> ProjectIdentity | None:
    """The project the guarded command runs in, read from the filesystem now; None when the gate
    cannot name one (no local workspace in context, missing directory, or not in a work tree)."""
    raw = _COMMAND_WORKSPACE.get()
    if not raw:
        return None
    try:
        start = Path(os.path.realpath(os.path.expanduser(raw)))
        if not start.is_dir():
            return None
        root = _work_tree_root(start)
        if root is None:
            return None
        st = root.stat()
    except OSError:
        return None
    from hermes_constants import hermes_home_key
    return ProjectIdentity(root=str(root), device=st.st_dev, inode=st.st_ino, profile=hermes_home_key())


def _store_path() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "approvals" / "project_grants.json"


def _read_grants() -> list[dict]:
    from utils.files import read_json_or_empty
    grants = read_json_or_empty(_store_path()).get("grants")
    if not isinstance(grants, list):
        return []
    return [g for g in grants if isinstance(g, dict) and isinstance(g.get("pattern_key"), str)]


def _write_grants(grants: list[dict]) -> None:
    from utils.files import atomic_json_write
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, {"version": _STORE_VERSION, "grants": grants}, mode=0o600)


def project_grant_covers(aliases: Iterable[str]) -> bool:
    """True when the active project holds a grant for any of the finding's key *aliases*."""
    if not project_scope_enabled():
        return False
    project = active_project()
    if project is None:
        return False
    wanted = set(aliases)
    with _STORE_LOCK:
        grants = _read_grants()
    return any(project.matches(g) and g["pattern_key"] in wanted for g in grants)


def grant_project(project: ProjectIdentity, pattern_keys: list[str], *, source: str) -> None:
    """Record a human ``project`` answer for *pattern_keys* on *project* (the identity offered)."""
    now = time.time()
    with _STORE_LOCK:
        grants = _read_grants()
        for key in pattern_keys:
            if any(project.matches(g) and g["pattern_key"] == key for g in grants):
                continue
            grants.append({
                "pattern_key": key, "root": project.root, "device": project.device,
                "inode": project.inode, "profile": project.profile,
                "granted_at": now, "source": source,
            })
        _write_grants(grants)


def list_project_grants() -> list[dict]:
    """Every saved grant of the active profile (copies)."""
    with _STORE_LOCK:
        return [dict(g) for g in _read_grants()]


def revoke_project_grants(*, root: str | None = None, pattern_key: str | None = None) -> int:
    """Remove grants matching *root* (canonicalised) and/or *pattern_key*; both None removes all.
    Returns how many were removed."""
    if root is not None:
        root = os.path.realpath(os.path.expanduser(root))
    with _STORE_LOCK:
        grants = _read_grants()
        keep = [g for g in grants
                if not ((root is None or g.get("root") == root)
                        and (pattern_key is None or g.get("pattern_key") == pattern_key))]
        removed = len(grants) - len(keep)
        if removed:
            _write_grants(keep)
    return removed

