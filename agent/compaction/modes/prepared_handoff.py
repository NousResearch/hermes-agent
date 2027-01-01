"""A prepared summary that outlives its agent: who owns a running pass, and reading a saved result back.

Loaded at call time: a process updated in place may hold an older copy of every module that existed before this one.
The registry and the state itself stay in ``agent.compaction.modes.prepared``.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from agent.compaction.modes.prepared import (
        PreparedCompaction, _Miss, _PendingPass, _PlannedIdentity, _Prepared,
    )

logger = logging.getLogger("agent.compaction.modes.prepared")


def matches_stamped_replay(msg: dict[str, Any], identity: _PlannedIdentity) -> bool:
    """Gateway replay can render the row's timestamp in front of the clean text. Remove only that exact stamp."""
    content = msg.get("content")
    if len(identity) != 4 or not isinstance(content, str) or not msg.get("timestamp"):
        return False
    from agent.compaction.modes.prepared import _message_identity
    from gateway.message_timestamps import format_message_timestamp
    from hermes_time import get_timezone

    stamp = format_message_timestamp(msg["timestamp"], tz=get_timezone())
    clean = content.removeprefix(f"{stamp} ") if stamp else content
    return clean != content and _message_identity({**msg, "content": clean})[2] == identity[3]


def followed_model(compressor: Any) -> Optional[tuple[str, str]]:
    """The main model a text pass runs on, when no summary model of its own is pinned."""
    from agent.auxiliary_task_config import _get_auxiliary_task_config

    config = _get_auxiliary_task_config("compression")
    model = compressor.summary_model or config.get("model")
    pinned = any(str(v or "").strip().lower() not in ("", "auto") for v in (config.get("provider"), model))
    pinned = pinned or bool(str(config.get("base_url") or "").strip())
    return None if pinned and not compressor._summary_model_fallen_back else (compressor.provider, compressor.model)


def _for_new_owner(entry: _Prepared) -> _Prepared:
    """*entry* for the agent that took its pass over: it keeps its own summary model, but still says that one failed."""
    from agent.compaction.modes.prepared import PreparedSummary

    if not isinstance(entry, PreparedSummary) or not entry.call_state:
        return entry
    state = {name: value for name, value in entry.call_state.items() if name != "summary_model"}
    return replace(entry, call_state=state)


def leave_for_next_agent(agent: Any) -> None:
    """Soft release: the registry already owns the pass, even if eviction preceded its start."""
    from agent.compaction.modes.prepared import (
        PreparedCompaction, _agent_prepared, _handoffs, _key, _survives_replacement,
    )

    compressor, state = _agent_prepared(agent)
    if state is None:
        return
    if not _survives_replacement(state):
        state.save(compressor, "agent released", "agent_released")
        return
    with _handoffs:
        if state._pending is not None and _key(compressor._persistence, compressor._session_id) is not None:
            compressor.prepared_compaction = PreparedCompaction()
        else:
            state.discard("agent released", "agent_released")
            return
    logger.info("prepared compaction: left session=%s", compressor._session_id)


def hand_over(source: Any, target: Any) -> None:
    """A detached compaction of the same session (gateway hygiene) takes over what the live agent *source*
    prepared: *target*'s compressor gets the state, a running pass included, so its compaction splices or
    waits for it under the rules of ``take``, and *target*'s release (not *source*'s eviction) discards
    what is left. If eviction won the race, take from the session instead."""
    from agent.compaction.modes.prepared import (
        PreparedCompaction, _agent_prepared, _for_a_fork, _handoffs, _survives_replacement,
    )

    (live, state), (detached, target_state) = _agent_prepared(source), _agent_prepared(target)
    if target_state is None or _for_a_fork(target_state):
        return
    with _handoffs:
        if state is not None and live.prepared_compaction is state and not _for_a_fork(state):
            detached.prepared_compaction, live.prepared_compaction = state, PreparedCompaction()
            if _survives_replacement(state):
                live.prepared_compaction._host, state._host = state._host, target_state._host
            return
    if _survives_replacement(target_state):
        target_state.acquire_left(detached)


def _load_saved(row: Any, session_id: str) -> _Prepared | _Miss:
    from agent.compaction.modes.prepared import _from_saved_row, _Miss

    entry = _from_saved_row(row)
    if entry is None:
        return _Miss("shape_changed", "saved summary unreadable")
    if entry.session_id != session_id:
        return _Miss("other_session", "saved for another session")  # a rotation copied the parent's row
    return entry


def acquire_left(state: PreparedCompaction, compressor: Any) -> None:
    """Transfer a running pass, including the thread's publication destination."""
    from agent.compaction.modes.prepared import _for_a_fork, _key, _sessions

    if _for_a_fork(state):
        return
    sid = compressor._session_id
    with state._lock:
        token = state._pending or _sessions.get(_key(compressor._persistence, sid))
        if token is None or token.cancelled.is_set() or state._entry is not None:
            return
        held = token is state._pending
        # Detached /compress can spell the resident's model differently. Trust its direct handover.
        follows = None if held and state._host is None else token.window.follows
        if not token.writing and follows and follows != (compressor.provider, compressor.model):
            token.cancel("superseded")
            token.owner._pending = None
            return
        if held:
            return
        old = token.owner
        old._pending, state._pending, token.owner = None, token, state
        state._checkpoint_spent, state._unchecked = old._checkpoint_spent, True
    logger.info("prepared compaction: taken over session=%s", sid)


def restore(state: PreparedCompaction, compressor: Any, *, store: Any = None) -> None:
    """Read without consuming. Never cache an empty lookup across a publication."""
    from agent.compaction.modes.prepared import SAVED_SUMMARY_KEY, _for_a_fork, _key, _Miss, _record, _sessions, _write

    if _for_a_fork(state):
        return
    if store is not None:  # detached /compress must not bind its summariser to the store
        state._row = copy.copy(compressor)
        state._row._session_db = state._row._persistence = store
    elif compressor._session_db is not None or state._row is None:
        state._row = compressor
    session_id = compressor._session_id
    acquire_left(state, state._row)
    with state._lock:
        if (not session_id or state._entry is not None or state._pending is not None
                or _key(state._row._persistence, session_id) in _sessions):
            return
    _, row = state._row._durable_read(
        "get_session_model_config_value", "prepared summary", None, None, SAVED_SUMMARY_KEY,
    )
    if row is None:
        return
    saved = _load_saved(row, session_id)
    with state._lock:
        if not isinstance(saved, _Miss):
            if state._entry is None and state._pending is None:
                state._entry, state._unchecked, state._saved = saved, True, True
            else:
                saved = _Miss("superseded", "a newer summary is held")
    if isinstance(saved, _Miss):
        _write(state._row, None)
        _record("discarded", reason=saved.code, origin="restored")
        logger.info("prepared compaction: saved summary dropped session=%s reason=%s", session_id, saved)
        return
    logger.info("prepared compaction: restored session=%s window=%d-%d", session_id, saved.compress_start,
                saved.compress_end)


def hand_result(
    state: PreparedCompaction, token: _PendingPass, entry: Optional[_Prepared], retry_after: float, origin: str, *,
    saved: bool,
) -> bool:
    """Give *entry* to the pass's current owner, or back that owner off when there is none. True when nobody holds the
    pass any more; what a cancelled one wrote is taken off the row again."""
    from agent.compaction.modes.prepared import _FAILED_PASS_BACKOFF_SECONDS, _handoffs, _record, _write

    with _handoffs:
        owner, cancelled = token.owner, token.cancelled.is_set()
        held = owner._pending is token
        if held:
            owner._pending = None
        if held and entry is not None and not cancelled:
            owner._entry, owner._saved = entry if owner is state else _for_new_owner(entry), saved
        elif held:
            owner._retry_after = max(retry_after, time.monotonic() + _FAILED_PASS_BACKOFF_SECONDS)
        undo = saved and cancelled
        if not undo:
            token.unregister()
    if undo:
        _write(token.row, None)  # cancellation raced the write
        with _handoffs:
            token.unregister()
    elif saved:
        _record("saved", origin=origin)
    return cancelled or not held
