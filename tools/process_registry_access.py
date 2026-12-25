"""Which caller may act on a ``process_manage`` session (poll/log/wait/kill/write/submit/close).

A session id is a routing handle, not a capability (SECURITY.md §2.6): another conversation that
learns a live id must not read, kill, or type into that process. The rule mirrors ``list_sessions``
and the retained-result loader so a process the caller can list is one it can act on.
"""

from __future__ import annotations

from contextlib import suppress

from hermes_constants import hermes_home_key


def caller_session_key() -> str:
    """The current gateway/CLI session key, or "" outside one (#29177)."""
    with suppress(Exception):
        from approval.context import get_current_session_key
        return get_current_session_key(default="") or ""
    return ""


def session_action_allowed(session, task_id: str, session_key: str) -> bool:
    """Whether the caller may poll/log/wait/kill/write/submit/close ``session``.

    Ownership is the raw spawning task (``owner_task_id``), not the potentially
    shared container ``task_id``, or the gateway ``session_key`` — a
    session-scoped process started by a sibling task is still this
    conversation's to manage (#29177), including through a compression resume.
    A caller carrying no identity at all is trusted internal plumbing rather
    than a model call (model calls always pass task_id); a session carrying no
    identity (unowned/detached) has no owner to violate.

    One gateway serves every profile from one registry, and an API client picks its own session
    id, so the same id can name a conversation in two profiles: the ids below only count within
    the profile that started the process. A process that recorded no profile (checkpointed by an
    older release) is judged by them alone.
    """
    # getattr: a gateway that updated in place may still hold the older ProcessSession class.
    home = getattr(session, "owner_home", "")
    if (task_id or session_key) and home and home != hermes_home_key():
        return False
    owner = session.owner_task_id or session.task_id
    if task_id and task_id == owner:
        return True
    if session_key and session_key == session.session_key:
        return True
    from terminal_backends.process_registry_results import _owns_result
    # Compression continuations: the CLI and TUI rotate the session key, /v1/runs the task id
    # (its session key is a fresh run id per run), so either lineage ties the caller to its process.
    if (task_id and _owns_result(task_id, owner)) or (session_key and _owns_result(session_key, session.session_key)):
        return True
    return not (task_id or session_key) or not (owner or session.session_key)


def resolve_actionable(session_id: str, task_id) -> tuple[bool, str]:
    """``(allowed, id_to_act_on)``. A session that exists but belongs to someone else is refused (the
    caller then answers with the same ``not_found`` shape as a miss, so foreign ids are not
    enumerable). An id that resolves to no session (missing, or an ambiguous prefix) is refused
    the same way, and an allowed session is acted on by its FULL id, so no prefix the check did
    not resolve can reach another conversation's process."""
    from terminal_backends.process_registry import process_registry
    session = process_registry.get(session_id)
    if session is None:
        return False, session_id
    if not session_action_allowed(session, str(task_id or ""), caller_session_key()):
        return False, session_id
    return True, session.id
