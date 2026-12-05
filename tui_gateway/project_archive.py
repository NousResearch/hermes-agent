"""Archive / restore a project together with the chats it owns (sidebar group action).

Archiving only the project would drop its folders from the ownership index, so its chats would
resurface under an auto project keyed by the parent git repo. The chats go first; the ids taken are
recorded in ``projects.db`` so restoring the group returns exactly those and not chats the user
archived on their own."""

from __future__ import annotations

from typing import Callable, Iterable

from tui_gateway import project_tree


def _is_busy(row: dict, busy_keys: set[str]) -> bool:
    return bool(busy_keys & {row["id"], *(row.get("_lineage_ids") or ())})


def archive_group(
        pdb, conn, persistence, project_id: str, rows: list[dict], resolve: Callable,
        busy_keys: set[str], on_archived: Callable[[Iterable[str], str], None]) -> tuple[int, int]:
    """Archive the project's chats (running / awaiting-input ones are skipped), then the project.
    Returns ``(archived, skipped_running)``; any failure undoes the chats already archived."""
    projects = [p.to_dict() for p in pdb.list_projects(conn)]
    owned = project_tree.sessions_owned_by(project_id, projects, rows, resolve)
    todo = [r for r in owned if not _is_busy(r, busy_keys)]
    done: list[str] = []
    try:
        for row in todo:
            change = persistence.sessions.set_archived(row["id"], True)
            done.append(row["id"])
            on_archived(change.archived_ids, row["id"])
        pdb.record_archived_sessions(conn, project_id, done)
        pdb.archive_project(conn, project_id)
    except Exception:
        for sid in done:
            persistence.sessions.set_archived(sid, False)
        pdb.take_archived_sessions(conn, project_id)
        raise
    return len(done), len(owned) - len(todo)


def restore_group(pdb, conn, persistence, project_id: str) -> int:
    """Restore the project and the chats its archive recorded; returns how many chats came back."""
    pdb.restore_project(conn, project_id)
    ids = pdb.take_archived_sessions(conn, project_id)
    for sid in ids:
        persistence.sessions.set_archived(sid, False)
    return len(ids)
