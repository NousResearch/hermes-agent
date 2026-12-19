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


def recall_membership(persistence, session_id: Optional[str]) -> Optional[tuple[Optional[str], Optional[float]]]:
    """``(project_id, started_at)`` a session's recall side is judged by; ``None`` when the session does not exist.

    The project is the session's own, or for a delegated child (filed nowhere) its spawner's. The start is the
    earliest along its parent chain: a compression continuation, ``/branch`` or delegated child carries its
    parent's context forward, so it stays on the side of the conversation it continues instead of looking newer.
    Lookup errors propagate, so every caller fails closed."""
    record = _get(persistence, session_id)
    if record is None:
        return None
    project, judged, started = None, False, record.started_at
    for _ in range(_MAX_DELEGATION_DEPTH):
        if not judged and record.source != _DELEGATED_SOURCE:
            project, judged = record.project_id, True
        if record.started_at is not None and (started is None or record.started_at < started):
            started = record.started_at
        parent = _get(persistence, record.parent_session_id)
        if parent is None:
            break
        record = parent
    return project, started


def recall_scope(persistence, home: Path | str, session_id: Optional[str]) -> ProjectRecallScope:
    """The scope a reader in ``session_id`` of the store at ``home`` recalls under (no session: outside).

    A session that cannot be judged (no store handle to read it from) raises: the caller refuses the read."""
    protected = recall_only_projects(home)
    if not protected:
        return ProjectRecallScope(protected={})
    scope = ProjectRecallScope(protected=protected)
    if session_id and persistence is None:
        raise LookupError("project recall: the calling session's store is unavailable")
    membership = recall_membership(persistence, session_id) if session_id else None
    inside = scope.side_of(*membership) if membership is not None else None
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
    current = recall_membership(store, session_id) if scope.protected else None
    if current is None:
        return
    # Judged at the conversation's earliest start: a refile moves the whole compression conversation, and every
    # row of it shares that start, so the requested row's side is the side of each row the refile changes.
    project, started = current
    target = membership.project_id if membership.state == "assigned" else None
    if _carries_nothing(store, session_id):
        # A new chat filed before its first prompt (Desktop's "New chat in <project>"): nothing was built from
        # either side yet, so it starts clean on the side it is filed to.
        return
    if scope.side_of(project, started) != scope.side_of(target, started):
        raise AuthorityRefusal("invalid_project", field="project_id", detail=(
            "a chat cannot move into or out of a project with project-only recall; start a new chat there instead"))


def _carries_nothing(store, session_id: str) -> bool:
    """True for a chat with no messages, no stored system prompt and no parent: no history or memory to carry."""
    record = _get(store, session_id)
    return (record is not None and not record.message_count and not record.system_prompt
            and not record.parent_session_id)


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
