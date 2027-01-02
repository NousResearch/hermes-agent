"""Project identity recovery from canonical tasks on a shared Kanban board.

Worker profiles have their own projects.db while the Kanban DB is shared, so a child filed by
another profile recovers its parent's project from the parent card itself, without opening the
creator's store.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable, Optional


def same_dir_workspace(
    kind: Optional[str], path: Optional[str], other_kind: Optional[str], other_path: Optional[str],
) -> bool:
    """True when both workspaces are ``dir`` at absolute, canonically equal paths."""
    if not (kind == other_kind == "dir" and path and other_path):
        return False
    if not (os.path.isabs(str(path)) and os.path.isabs(str(other_path))):
        return False
    return _canonical(path) == _canonical(other_path)


def _canonical(path: str) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _slug_or_none(_pdb: Any, value: str) -> Optional[str]:
    with contextlib.suppress(ValueError):
        return _pdb.normalize_slug(value) or None
    return None


def project_from_source_task(
    source_task: Any, _pdb: Any, project_id: str,
    child_workspace_kind: Optional[str], child_workspace_path: Optional[str],
) -> tuple[Any, Optional[str]]:
    """``(Project, repo)`` recovered from *source_task*, or ``(None, None)`` when it is not a
    qualified project task for this child.

    A ``<repo>/.worktrees/<id>`` worktree source carries the repo + branch convention forward
    (never its literal worktree path). A ``dir`` source qualifies only a child that is itself a
    ``dir`` task in the same directory (:func:`same_dir_workspace`); the child keeps that dir, so
    ``repo`` is None and no worktree or branch is derived."""
    if source_task is None or source_task.project_id != project_id:
        return None, None
    if source_task.workspace_kind == "dir":
        slug = _slug_or_none(_pdb, project_id)
        if slug is None or not same_dir_workspace(
                source_task.workspace_kind, source_task.workspace_path,
                child_workspace_kind, child_workspace_path):
            return None, None
        return _pdb.Project(id=project_id, slug=slug, name=slug, created_at=0,
                            primary_path=str(source_task.workspace_path)), None
    if not (source_task.workspace_kind == "worktree" and source_task.workspace_path):
        return None, None
    source_path = Path(source_task.workspace_path)
    if not (source_path.is_absolute() and source_path.name == source_task.id
            and source_path.parent.name == ".worktrees"):
        return None, None
    slug = None
    if source_task.branch_name:
        prefix, separator, leaf = source_task.branch_name.partition("/")
        if separator and (leaf == source_task.id or leaf.startswith(f"{source_task.id}-")):
            slug = _slug_or_none(_pdb, prefix)
    slug = slug or _slug_or_none(_pdb, project_id)
    if slug is None:
        return None, None
    project_repo = str(source_path.parent.parent)
    return _pdb.Project(id=project_id, slug=slug, name=slug, created_at=0,
                        primary_path=project_repo), project_repo


def board_project_link(read_meta: Callable[[Optional[str]], dict], board: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """``(project_id, owning agent)`` a board scopes new tasks to; ``(None, None)`` when unscoped or
    its metadata is unreadable. The owner is None on boards made before it was recorded."""
    with contextlib.suppress(OSError, ValueError):
        meta = read_meta(board)
        project_id = (meta.get("project_id") or "").strip() or None
        return project_id, (project_id and (meta.get("project_profile") or "").strip()) or None
    return None, None


def board_task_link(read_meta: Callable[[Optional[str]], dict], board: Optional[str],
                    workspace_kind: Optional[str]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """``(project_id, owning agent, workspace kind)`` for a task about to be created on *board*.

    The project link is ``board_project_link``'s. The kind is *workspace_kind* when the caller
    passed one, else the kind the board declares for tasks born without one (#123288): it is read
    here, before the caller's project-inheritance check keys on ``!= "scratch"``, so a declared
    ``scratch`` is the same no-project opt-out as an explicit one (#106342). Unlike the project
    link this does not swallow an unreadable declaration: a board.json naming an unknown kind
    must fail the create loudly, not birth scratch tasks. None stays None (nothing pinned)."""
    meta: dict = {}
    with contextlib.suppress(OSError):
        meta = read_meta(board)  # ValueError (a garbage declaration) propagates
    if workspace_kind is None:
        workspace_kind = str(meta.get("default_workspace_kind") or "").strip() or None
    project_id = (meta.get("project_id") or "").strip() or None
    owner = (project_id and (meta.get("project_profile") or "").strip()) or None
    return project_id, owner, workspace_kind


class MissingProjectOwner(ValueError):
    """A board's recorded owner agent no longer holds its project (agent deleted, or the project
    archived or removed there). Refusing beats a task silently filed without the project."""

    def __init__(self, owner: str, project_id: str):
        super().__init__(
            f"this board's project {project_id!r} belongs to agent {owner!r}, which no longer has it; "
            "re-point the board's project in its settings")


def lookup_project(_pdb: Any, project_id: str, owner: Optional[str]) -> Any:
    """The Project for *project_id*: in the owning agent's store when the board recorded one (a
    task added while any agent is active keeps the board's project; :class:`MissingProjectOwner`
    when that agent no longer has it), else the requesting agent's."""
    if owner:
        project = _pdb.get_profile_project(owner, project_id)
        if project is None:
            raise MissingProjectOwner(owner, project_id)
        return project
    try:
        with _pdb.connect_closing() as conn:
            return _pdb.get_project(conn, project_id)
    except (sqlite3.Error, OSError):
        return None
