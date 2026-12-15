"""Project-only recall: a project opted into it is a two-way boundary for everything an agent recalls.

A session filed in such a project (and started after it opted in) is *inside* it. Inside, the agent
recalls only that project's sessions and keeps its built-in memory in the project's own store; every
other session recalls none of the project's history. ``hermes_cli/projects_db.py`` holds the opt-in,
``persistence.conversation.search.ProjectRecallScope`` the rule, and the readers ask here which side
a session is on.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from hermes_cli.projects_db import recall_only_projects
from persistence.conversation.search import ProjectRecallScope

logger = logging.getLogger(__name__)

# A delegated child has no project of its own: it recalls as the session that spawned it.
_DELEGATED_SOURCE = "subagent"
_MAX_DELEGATION_DEPTH = 16


def _get(persistence, session_id: Optional[str]):
    return persistence.sessions.get(session_id) if session_id else None


def _judged_session(persistence, session_id: Optional[str]):
    """The row a session's recall is judged by: its own, or for a delegated child the spawning session's."""
    record = _get(persistence, session_id)
    for _ in range(_MAX_DELEGATION_DEPTH):
        if record is None or record.source != _DELEGATED_SOURCE or not record.parent_session_id:
            return record
        record = _get(persistence, record.parent_session_id)
    return record


def recall_scope(persistence, home: Path | str, session_id: Optional[str]) -> ProjectRecallScope:
    """The scope a reader in ``session_id`` of the store at ``home`` recalls under (no session: outside)."""
    protected = recall_only_projects(home)
    if not protected:
        return ProjectRecallScope(protected={})
    scope = ProjectRecallScope(protected=protected)
    record = _judged_session(persistence, session_id) if persistence is not None else None
    inside = scope.side_of(record.project_id, record.started_at) if record is not None else None
    return ProjectRecallScope(protected=protected, inside=inside)


def inside_project(persistence, home: Path | str, session_id: str) -> Optional[str]:
    """The project ``session_id`` is inside, else ``None``. Without a handle the home's store is read, so an agent
    built without one (a flush or side agent) is still judged; an absent store has no session inside anything."""
    if not recall_only_projects(home):
        return None
    if persistence is not None:
        return recall_scope(persistence, home, session_id).inside
    if not (Path(home) / "state.db").is_file():
        return None
    from persistence_assembly import open_persistence_reader
    with open_persistence_reader(Path(home)) as reader:
        reader.ready()
        return recall_scope(reader, home, session_id).inside


def outside_scope(home: Path | str) -> ProjectRecallScope:
    """The scope of a reader outside every project of the store at ``home`` (another profile's store)."""
    return ProjectRecallScope(protected=recall_only_projects(home))


def refuse_refile_across_boundary(store, session_id: str, membership) -> None:
    """Raise ``AuthorityRefusal`` when refiling ``session_id`` to ``membership`` would cross the boundary.

    A chat built outside would bring the shared memory and history it saw into the project, and a chat moved out
    would carry the project's history with it: start a new chat in the project instead. ``store`` is the session
    store of the profile at ``store.scope.profile_dir``; ``membership`` a ``ProjectMembership``."""
    from persistence.core.errors import AuthorityRefusal
    scope = outside_scope(store.scope.profile_dir)
    record = store.sessions.get(session_id) if scope.protected else None
    if record is None:
        return
    target = membership.project_id if membership.state == "assigned" else None
    if scope.side_of(record.project_id, record.started_at) != scope.side_of(target, record.started_at):
        raise AuthorityRefusal("invalid_project", field="project_id", detail=(
            "a chat cannot move into or out of a project with project-only recall; start a new chat there instead"))


def project_memory_dir(home: Path | str, project_id: str) -> Path:
    """Where an inside session keeps its built-in memory (``MEMORY.md`` / ``USER.md``)."""
    return Path(home) / "memories" / "projects" / project_id


def project_memory_side(agent, home: Path | str) -> tuple[Optional[Path], bool]:
    """``(memory_dir, known)`` for an agent being built: the project store of a chat inside a project-only recall
    project (``None`` outside every one), and ``known`` False when the boundary could not be read, so the caller
    loads no memory at all. A delegated child is built before its row exists: it is judged by its spawner."""
    judged = (agent._parent_session_id if getattr(agent, "platform", None) == _DELEGATED_SOURCE
              and getattr(agent, "_parent_session_id", None) else getattr(agent, "session_id", None))
    if not judged:
        return None, True
    try:
        inside = inside_project(getattr(agent, "persistence", None), home, judged)
    except Exception:  # health: allow BLE001 -- an unreadable boundary must not load memory across it
        logger.warning("Project recall boundary unreadable; memory is off for this session", exc_info=True)
        return None, False
    return (project_memory_dir(home, inside) if inside else None), True
