"""Project identity recovery from canonical tasks on a shared Kanban board.

Worker profiles have their own projects.db while the Kanban DB is shared, so a child filed by
another profile recovers its parent's project from the parent card itself, without opening the
creator's store.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any, Optional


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
