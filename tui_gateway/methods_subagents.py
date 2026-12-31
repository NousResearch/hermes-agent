"""Session-scoped roster and bounded live transcript snapshots for shared clients.

Async projection adapted from JoaoMarcos44's PR #70899; controls reuse the
existing subagent.steer RPC rather than introducing a second steering runtime.
"""

from pathlib import Path
from typing import TYPE_CHECKING

from .method_ctx import HandlerRegistry, bind_module

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    # Installed by bind_module against the owning server namespace.
    _session_home_scope: Callable[..., AbstractContextManager]
    _profile_home: Callable[[str | None], Path | None]
    _hermes_home: Path
    _ok: Callable[..., dict]
    _err: Callable[..., dict]
    _current_session_steer_authority: Callable[[str], tuple[object | None, dict | None]]

_registry = HandlerRegistry()
method = _registry.method

_SUBAGENT_SNAPSHOT_FIELDS = (
    "subagent_id", "parent_id", "depth", "goal", "delegation_id", "task_index", "model",
    "started_at", "status", "tool_count", "last_tool", "accepting_steer",
)
_SUBAGENT_TAIL_BYTES = 16384


def _owned_subagent_record(session_id, transport, owner, subagent_id):
    from agent.subagents.registry import _active_subagents, _active_subagents_lock, _subagent_transport_matches

    with _active_subagents_lock:
        return next((dict(r) for r in _active_subagents.values()
                     if r.get("subagent_id") == subagent_id
                     and r.get("owner_session_id") == session_id
                     and _subagent_transport_matches(r, transport)
                     and r.get("owner_session_record") is owner), None)


def _visible_subagent_records(session_id, transport, owner):
    """Read-only roster for ``subagent.list``: the exact-owner records PLUS children whose durable
    conversation lineage (``owner_agent_session_id`` resolved to its compression tip) is this
    session's agent — the same spine ``delegate_task(action="list")`` walks in-process.

    Spawn freezes ``owner_session_id`` to the UI session id of that moment; a Desktop reconnect /
    resume remints the id and rebuilds the session record, and compression rotates the durable key,
    so the exact match alone hid every still-running child from the panel for good (#114909).
    Control RPCs (steer / interrupt / tail) keep the exact generation authority."""
    from types import SimpleNamespace

    from agent.subagents.registry import (
        _active_subagents, _active_subagents_lock, _owns_subagent_record, _subagent_transport_matches,
    )

    with _active_subagents_lock:
        records = [dict(r) for r in _active_subagents.values()]
    agent = owner.get("agent") or SimpleNamespace(session_id=_conversation_id(owner))
    # Lineage resolution may read the session DB — evaluated outside the registry lock.
    return [r for r in records
            if (r.get("owner_session_id") == session_id
                and _subagent_transport_matches(r, transport)
                and r.get("owner_session_record") is owner)
            or _owns_subagent_record(r, agent)]


def _conversation_id(owner):
    """The durable conversation a live session record serves: its agent's session id, else the stored key.
    A Desktop reload remounts an idle chat through a deferred / lazy resume that builds no agent until the
    next turn, so reading the agent alone left an idle reloaded chat with no conversation and every
    finished fan-out task vanished from its card (#171421). Both follow compression rotation."""
    return str(getattr(owner.get("agent"), "session_id", "") or owner.get("session_key") or "")


@method("subagent.list")
def _(rid, params):
    session_id = _str_param(params, "session_id")
    transport, owner = _current_session_steer_authority(session_id)
    if transport is None or owner is None:
        return _err(rid, 4001, "session not found or not owned by this transport")
    from agent.subagents.registry import snapshot_started_at
    live = _visible_subagent_records(session_id, transport, owner)
    failed, outcomes = _finished_delegations(session_id, owner)
    return _ok(rid, {
        "subagents": [{**{key: r.get(key) for key in _SUBAGENT_SNAPSHOT_FIELDS}, "started_at": snapshot_started_at(r),
                       "child_session_id": _child_session_id(r)} for r in live],
        "delegations": failed,
        "outcomes": outcomes,
    })


def _child_session_id(record):
    """The child's own stored session (its transcript), as the shared owner's rows name it."""
    child = getattr(record.get("agent"), "session_id", None)
    return child if isinstance(child, str) and child else None


def _live_work_snapshot():
    """Immutable snapshot of live top-level children and running background processes in this process.
    Children carry their stamped ``owner_profile_home`` and ``goal_preview`` (computed at registration
    outside the registry lock); background processes carry ``(parent_session_id, session_key)``."""
    from agent.subagents.registry import _active_subagents, _active_subagents_lock, snapshot_started_at
    from terminal_backends.process_registry import process_registry

    with _active_subagents_lock:
        children = [
            (
                str(r.get("owner_agent_session_id") or ""),
                r.get("owner_profile_home") if isinstance(r.get("owner_profile_home"), str) else None,
                str(r.get("subagent_id") or sid),
                r.get("goal_preview") if isinstance(r.get("goal_preview"), str) else "",
                r.get("status"),
                snapshot_started_at(r),
            )
            for sid, r in _active_subagents.items()
            if not r.get("depth")
        ]
    processes = []
    for entry in process_registry.list_sessions():
        proc = process_registry.get(entry.get("session_id"))
        if proc is not None and not getattr(proc, "exited", True):
            processes.append((
                str(getattr(proc, "parent_session_id", "") or ""),
                str(getattr(proc, "session_key", "") or ""),
            ))
    return children, processes


def _route_namespaces(profile_home):
    """Session-key namespaces (the ``agent:<ns>`` segment) a route of the requested profile can carry.
    Multiplexed routes are namespaced per profile; ``agent:main`` is also every unmultiplexed and legacy
    route, so it is trusted for a named profile only when that profile is the sole one this process hosts."""
    from gateway.session import _session_key_namespace
    from gateway.session_authorities import served_profile_name

    own = _session_key_namespace(served_profile_name(profile_home or _hermes_home)).split(":", 1)[1]
    sole = profile_home is None and not _served_profile_homes
    return {own, "main"} if sole else {own}


def _stored_owner(db, owner_ids, namespaces):
    """The conversation in ``db`` (the storage handle on the requested profile's state.db) that owns a piece of
    work; "" when none
    is ours. A stored id (child lineage, process ``parent_session_id``) is authoritative: present here or
    not ours. Only a process without one falls back to its route key, fenced to this profile's namespaces,
    since an identical route (a legacy ``agent:main`` key, the same DM in two profiles) can sit in another
    profile's store."""
    stored_id, route = owner_ids
    if stored_id:
        return stored_id if db.sessions.get(stored_id) is not None else ""
    parts = route.split(":")
    if len(parts) < 3 or parts[0] != "agent" or parts[1] not in namespaces:
        return ""
    found = db.routing.latest_session_for_peer(source=parts[2], session_key=route)
    return str(found.session.session_id) if found is not None and found.session.session_id else ""


@method("subagent.roster")
def _(rid, params):
    """App-wide sidebar feed: which conversations still have children or background processes running, or a
    /loop waiting for its next run.
    ``subagent.list`` needs the conversation's live, transport-attached session record, so it cannot answer
    for a row that is not open or for any row right after a renderer reload; this read needs neither. One
    process hosts several profiles, so only conversations stored in the requested profile's state.db (and
    children positively owned by that profile's home) are returned — a caller never learns another profile's
    session ids or task labels."""
    from persistence.core.answering import answering_client

    # One stored-session read per child and process: Desktop's sidebar waits for the answer, so none of them
    # waits for queued token totals (each could take the 5 s flush budget).
    with answering_client():
        return _roster(rid, params)


def _roster(rid, params):
    scope = params if isinstance(params, dict) else {}
    if not str(scope.get("profile") or "").strip():
        # A legacy-fallback socket ticketed to a non-launch profile answers for that profile only.
        from tui_gateway.ws_legacy_fallback import connection_profile_home
        if home := connection_profile_home():
            scope = {"profile": Path(home).name}
    from gateway.run_idle_gates import watched_loop_ids

    profile_home = _profile_home(scope.get("profile"))
    rows = _live_work_rows(scope, profile_home)
    loops = watched_loop_ids(profile_home or _hermes_home)
    for sid in loops or ():
        rows.setdefault(sid, _roster_row())["loop"] = True
    return _ok(rid, {"sessions": [{"session_id": sid, **row} for sid, row in rows.items()], "loops": loops is not None})


def _roster_row():
    return {"subagents": 0, "background": 0, "tasks": []}


def _live_work_rows(scope, profile_home):
    """``{session id: roster row}`` of the requested profile's conversations with children or processes running."""
    from persistence_assembly import profile_scope, store_home_key

    children, processes = _live_work_snapshot()
    if not children and not processes:
        return {}
    counts = {}
    if profile_home is not None and not processes:
        # Desktop asks once per profile. A child names its owner's home, so a profile that owns none is answered
        # without opening its store; a background process names no home, so only the store can place it.
        home_key = profile_scope(home=profile_home).hermes_home_key  # ``store_home_key`` of the store opened below
        if not any(owner_home == home_key for _sid, owner_home, *_rest in children):
            return {}
    namespaces = _route_namespaces(profile_home)
    with _profile_db(scope) as db:
        if db is None:
            return {}
        target_key = store_home_key(db)
        if target_key is not None:
            for owner_sid, owner_home, sub_id, goal_preview, status, started_at in children:
                if not owner_home or owner_home != target_key:
                    continue
                if sid := _stored_owner(db, (owner_sid, ""), namespaces):
                    row = counts.setdefault(sid, _roster_row())
                    row["subagents"] += 1
                    row["tasks"].append({
                        "subagent_id": sub_id,
                        "goal": goal_preview,
                        "status": status,
                        "started_at": started_at,
                    })
        for owner_ids in processes:
            if sid := _stored_owner(db, owner_ids, namespaces):
                row = counts.setdefault(sid, _roster_row())
                row["background"] += 1
    for row in counts.values():
        row["tasks"].sort(key=lambda t: (t["started_at"] is None, t["started_at"], t["subagent_id"]))
    return counts


def _finished_delegations(session_id, owner):
    """``(failed, outcomes)`` for this session's async delegations from the durable store (the live
    roster forgets ended children and dies with a renderer or process reload, #97202): recently failed
    tasks, and every finished task's compact outcome. Read under the session's profile home, where its
    delegations were persisted; a store error degrades to no rows."""
    from agent.subagents.background import delegation_outcomes_for_session

    try:
        with _session_home_scope(owner):
            return delegation_outcomes_for_session(session_id, _conversation_id(owner))
    except Exception:
        logger.debug("subagent.list: finished-delegation read failed for %s", session_id, exc_info=True)
        return [], []


@method("subagent.interrupt")
def _(rid, params):
    from agent.subagents.registry import interrupt_child

    subagent_id = _str_param(params, "subagent_id")
    if not subagent_id:
        return _err(rid, 4000, "subagent_id required")
    session_id = _str_param(params, "session_id")
    transport, owner = _current_session_steer_authority(session_id)
    if transport is None or owner is None:
        return _err(rid, 4001, "session not found or not owned by this transport")
    record = _owned_subagent_record(session_id, transport, owner, subagent_id)
    if record is None:  # not live yet: this session's own continue may hold it between its claim and its start
        from agent.subagents.auto_resume import stop_unregistered_continue
        with _session_home_scope(owner):
            recorded = stop_unregistered_continue(owner.get("agent"), subagent_id)
        current_transport, current_owner = _current_session_steer_authority(session_id)
        if current_owner is not owner or current_transport is not transport:
            return _err(rid, 4001, "session not found or not owned by this transport")
        if recorded:
            return _ok(rid, {"found": True, "subagent_id": subagent_id})
        record = _owned_subagent_record(session_id, transport, owner, subagent_id)
        if record is None and recorded is None:
            return _err(rid, 5001, "storage_unavailable")
    agent = record.get("agent") if record else None
    # Interrupt the authorized object, never re-resolve a globally recyclable id.
    found = interrupt_child(agent, subagent_id)
    return _ok(rid, {"found": found, "subagent_id": subagent_id})


@method("subagent.tail")
def _(rid, params):
    session_id = _str_param(params, "session_id")
    subagent_id = _str_param(params, "subagent_id")
    if not subagent_id:
        return _err(rid, 4000, "subagent_id required")
    transport, owner = _current_session_steer_authority(session_id)
    if transport is None or owner is None:
        return _err(rid, 4001, "session not found or not owned by this transport")
    result = {"subagent_id": subagent_id, "available": False, "text": "", "truncated": False}
    record = _owned_subagent_record(session_id, transport, owner, subagent_id)
    path = getattr(record.get("agent"), "_live_transcript_path", None) if record else None
    if not path:
        return _ok(rid, result)
    try:
        with open(path, "rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - _SUBAGENT_TAIL_BYTES))
            text = stream.read(_SUBAGENT_TAIL_BYTES).decode("utf-8", errors="ignore")
    except OSError:
        # Creation/cleanup races are normal while a child starts or ends.
        return _ok(rid, result)
    return _ok(rid, {**result, "available": True, "text": text, "truncated": size > _SUBAGENT_TAIL_BYTES})


def register(server):
    bind_module(globals(), server)
