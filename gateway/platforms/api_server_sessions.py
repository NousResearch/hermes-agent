"""``/api/sessions`` row projection and the per-session working directory (#88185).

A client may anchor an API session to a project folder: ``POST`` and ``PATCH /api/sessions`` take an
optional ``cwd``, an absolute path to an existing directory on the API-server host, stored on the
session row. Every turn of that session then starts there (``gateway.session_api_turn``): the system
prompt's working directory and its context files (``AGENTS.md`` ...) resolve from it, and the
terminal and file tools start in it. A session without one keeps the shared ``terminal.cwd``.
"""
from __future__ import annotations

from contextlib import contextmanager
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)


def session_row(session, entry=None) -> dict[str, Any]:
    """The session row fields the adapter reads, from a session record and, for a listing row, its entry."""
    row = {key: getattr(session, key) for key in (
        "source", "user_id", "model", "title", "started_at", "ended_at", "end_reason", "message_count",
        "tool_call_count", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
        "reasoning_tokens", "estimated_cost_usd", "actual_cost_usd", "api_call_count", "parent_session_id", "pinned",
        "archived", "hidden", "system_prompt", "cwd", "project_id",
    )} | {"id": session.session_id, "model_config": dict(session.model_config)}
    if entry is not None:
        row.update(last_active=entry.last_active, preview=entry.preview)
        row.update({"_lineage_root_id": entry.lineage_root_id} if entry.lineage_root_id is not None else {})
    return row


def invalid_cwd(body: dict[str, Any]) -> Optional[str]:
    """Why the request's ``cwd`` is unusable, or None when it is absent or names an existing absolute
    directory. Never expanded (``~``) or resolved against the server's own cwd: the client names it."""
    if "cwd" not in body:
        return None
    cwd = body["cwd"]
    if isinstance(cwd, str) and os.path.isabs(cwd) and os.path.isdir(cwd):
        return None
    return "'cwd' must be an absolute path to an existing directory on the server"


def _one_spelling(cwd: str) -> str:
    """``/a/b/`` and ``/a/./b`` are one folder: the row keeps one spelling, the one the ``workspace``
    listing filter matches."""
    return os.path.normpath(cwd)


async def store_cwd(store, session_id: str, body: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Write the request's validated ``cwd`` onto the row and return the updated row, or None when
    the body carries none. A new cwd replaces the row's git metadata, so the session groups under the
    folder it moved to (the ``workspace`` listing filter)."""
    if "cwd" not in body:
        return None
    await store.aio.sessions.update_cwd(session_id, _one_spelling(body["cwd"]), replace_git_meta=True)
    row = await store.aio.sessions.get(session_id)
    return session_row(row) if row is not None else None


def stored_cwd(store, session_id: Optional[str]) -> str:
    """The working directory a turn of *session_id* runs in: the row's ``cwd`` while it is still a
    directory, else ``""`` (the shared ``terminal.cwd``)."""
    return stored_cwd_state(store, session_id)[0]


def stored_cwd_state(store, session_id: Optional[str]) -> tuple[str, bool]:
    """``(cwd, missing)`` for *session_id*: ``cwd`` while it is still a directory, else ``""``;
    ``missing`` is True when a recorded ``cwd`` no longer exists on disk."""
    return _usable_cwd_state(store.sessions.get(session_id) if store is not None and session_id else None, session_id)


async def stored_cwd_async(store, session_id: Optional[str]) -> str:
    """:func:`stored_cwd` for a request handler (the row read off the loop)."""
    record = await store.aio.sessions.get(session_id) if store is not None and session_id else None
    return _usable_cwd_state(record, session_id)[0]


def _usable_cwd_state(record, session_id: Optional[str]) -> tuple[str, bool]:
    """A folder removed since it was set is logged and skipped, the same fallback
    ``agent.runtime_cwd`` applies to a missing ``terminal.cwd``."""
    cwd = (getattr(record, "cwd", None) or "").strip()
    if not cwd or os.path.isdir(cwd):
        return cwd, False
    logger.warning("API session %s: its working directory no longer exists; using the default", session_id)
    return "", True


def sync_turn_cwd(session_key: Optional[str], cwd: str, *, policy=None, clear_stale: bool = False) -> None:
    """Seed or clear *session_key*'s local-backend tool cwd via public seams. Non-local backends
    (SSH, containers) keep their own cwd."""
    if not session_key:
        return
    from gateway.session_terminal_cwd import is_local_backend
    if not is_local_backend(policy):
        return
    from terminal_backends.lifecycle import sync_local_session_cwd
    from tools.terminal_tool import get_session_cwd
    if cwd:
        sync_local_session_cwd(session_key, cwd)
        return
    existing = get_session_cwd(session_key)
    if not clear_stale and (not existing or os.path.isdir(existing)):
        return
    from agent.runtime_cwd import resolve_agent_cwd
    sync_local_session_cwd(session_key, "", fallback_cwd=str(resolve_agent_cwd()))


@contextmanager
def cwd_scope(cwd: str):
    """Bind *cwd* into ``agent.runtime_cwd`` around legacy agent construction when non-empty."""
    if not cwd:
        yield
        return
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd
    tok = set_session_cwd(cwd)
    try:
        yield
    finally:
        reset_session_cwd(tok)
