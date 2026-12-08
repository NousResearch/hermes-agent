"""Project links for new Kanban tasks: resolution, recovery, and the workspace anchor check.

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


def resolve_project_link(
    load_task: Callable[[str], Any], project_id: Optional[str], project_source_task_id: Optional[str],
    workspace_kind: str, workspace_path: Optional[str],
) -> tuple[Optional[str], Any, Optional[str], str]:
    """``(project_id, project_obj, project_repo, workspace_kind)`` for ``create_task``.

    A project-linked task is anchored to the project's primary repo as a
    worktree with a deterministic branch (slug + task id). Projects live in the
    creator's per-profile projects.db, but the stored repo path is absolute so
    the cross-profile dispatcher needs no projects.db access. ``project_repo``
    is set when the worktree path must still be derived from the new task id.
    ``load_task`` reads the source task from the Kanban DB by id.
    """
    project_id = (str(project_id).strip() or None) if project_id is not None else None
    if not project_id:
        return None, None, None, workspace_kind
    from hermes_cli import projects_db as _pdb

    project_repo: Optional[str] = None
    try:
        with _pdb.connect_closing() as _pconn:
            project_obj = _pdb.get_project(_pconn, project_id)
    except Exception:  # health: allow BLE001 -- moved unchanged from kanban_db; an unreadable store must not fail create
        project_obj = None
    if project_obj is None and project_source_task_id:
        project_obj, project_repo = project_from_source_task(
            load_task(str(project_source_task_id)), _pdb, project_id,
            workspace_kind, workspace_path)
        if project_obj is not None and workspace_kind == "scratch":
            workspace_kind = "worktree"
    if project_obj is None:
        # Unresolvable id/slug: drop the link (never a dangling reference,
        # never a crash). A dir/worktree task without another anchor is then
        # refused by :func:`require_workspace_anchor`.
        return None, None, None, workspace_kind
    # Canonicalise (a slug may have been passed) and anchor the worktree
    # under the project's primary repo.
    if workspace_kind == "scratch" and project_obj.primary_path:
        workspace_kind = "worktree"
    if workspace_kind == "worktree" and workspace_path is None and project_obj.primary_path:
        # Concrete path is deferred to the insert loop: a fresh
        # ``<repo>/.worktrees/<task-id>`` keyed on the new task id.
        project_repo = str(project_obj.primary_path)
    return project_obj.id, project_obj, project_repo, workspace_kind


def require_workspace_anchor(
    workspace_kind: str, workspace_path: Optional[str], project_repo: Optional[str],
    requested_project: Optional[str], project_obj: Any,
) -> None:
    """Refuse a ``dir``/``worktree`` task that has nothing to anchor its workspace.

    Without a path, a project repo or a board ``default_workdir`` the dispatcher
    cannot build the workspace: the card would fail ``spawn_failed`` on every
    attempt and then give up, which reads as a crash loop although no worker
    ever started (#159047). Nothing downstream can repair such a card, so the
    check runs at create time and the message names the fix. When a project was
    requested but did not resolve, say so: that silent drop is the usual cause.
    """
    if workspace_kind not in {"dir", "worktree"} or workspace_path or project_repo:
        return
    hint = ""
    if project_obj is not None:
        slug = getattr(project_obj, "slug", None) or requested_project
        hint = (f" Project {slug!r} has no primary folder "
                f"(hermes project add-folder {slug} <path> --primary).")
    elif requested_project:
        hint = (f" Project {requested_project!r} did not match a project id or slug "
                f"in this profile (known slugs: {_known_slugs()}).")
    raise ValueError(
        f"workspace_kind={workspace_kind!r} needs a workspace, and none could be "
        f"resolved.{hint} Pass an absolute workspace_path, link a project that has "
        "a primary folder, set the board's default_workdir "
        "(hermes kanban boards set-default-workdir <board> <repo>), or use "
        "workspace_kind='scratch'."
    )


def _known_slugs() -> str:
    from hermes_cli import projects_db as _pdb

    try:
        with _pdb.connect_closing() as _pconn:
            slugs = sorted(p.slug for p in _pdb.list_projects(_pconn))
    except (sqlite3.Error, OSError) as exc:
        return f"unavailable: {exc}"
    return ", ".join(slugs) or "none"
