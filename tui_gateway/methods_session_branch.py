"""Branch (session.branch / session.branch_whole) helpers (``methods_session`` split).

Moved verbatim from ``tui_gateway/methods_session.py`` (file-line ratchet, #66663 CI repair):
the bodies close over server.py globals through ``method_ctx.bind_module`` exactly as before —
publication still runs from the parent's ``register()``.
"""

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()

# ── session.branch ───────────────────────────────────────────────────
def _branch_title(db, parent_key: str) -> str:
    """Next title in the parent's lineage (mirrors the TUI /branch naming)."""
    with _persistence_for(db) as persistence:
        current = persistence.sessions.get_title(parent_key) or "branch"
        return persistence.sessions.next_title_in_lineage(current)


def _visible_branch_history(messages) -> list:
    """user/assistant rows with visible text, as FULL copies (reasoning + timeline-marker tags survive)."""
    return [dict(message) for message in messages or []
            if isinstance(message, dict) and message.get("role") in {"user", "assistant"}
            and _coerce_message_text(message.get("content")).strip()]


def _build_branch_agent(session: dict, new_sid: str, new_key: str, history: list, source: str):
    """Build + register the branched agent in the parent's profile; the DEDICATED db handle is ours until
    ``_transfer_db_to_agent`` (released here on failure)."""
    parent_home = session.get("profile_home")
    parent_user_id = _session_auth_user_id(session)
    branch_db, branch_owns_db = _profile_session_db(parent_home) if parent_home else (None, False)
    branch_persistence = _persistence_beside(branch_db)
    try:
        with _profile_build_scope(parent_home):
            agent = _make_agent_in_context(new_sid, new_key, session_db=branch_db, persistence=branch_persistence,
                                           platform_override=source,
                                           cwd_override=_session_cwd(session),
                                           context_cwd_is_launch_artifact=_context_cwd_is_launch_artifact(session),
                                           auth_user_id=parent_user_id)
            _init_session(new_sid, new_key, agent, list(history), cols=session.get("cols", 80),
                          cwd=_session_cwd(session), session_db=branch_db, source=source, profile_home=parent_home,
                          explicit_cwd=bool(session.get("explicit_cwd")))
            _transfer_db_to_agent(agent, branch_db)
            branch_owns_db, branch_persistence = False, None
        if new_sid in _sessions:
            _sessions[new_sid]["active_session_lease"] = None  # claimed lazily on the first turn
            _sessions[new_sid]["auth_user_id"] = parent_user_id
            # The parent's STORED key: the idempotent-hit reply for a retried
            # session.branch answers the same ``parent`` as the fresh path, and
            # later readers (lineage, retry) get the linkage from the runtime.
            _sessions[new_sid]["parent_session_id"] = session.get("session_key")
        return agent
    finally:
        if branch_owns_db and branch_db is not None:
            _release_db(branch_db)
        _release_persistence(branch_persistence)


_BRANCH_COPY_FIELDS = (
    "reasoning", "reasoning_content", "reasoning_details", "codex_reasoning_items", "codex_message_items",
    # Timeline markers ride as role=user; untagged they become bare user turns after a restart, corrupting
    # the truncate ordinal address space.
    "display_kind", "display_metadata",
    # Branch copies are history, not new activity: keep the parent's timestamps.
    "timestamp")


# Stop-gate reasons that stamp an answer the same turn continued past (``_append_interim_answer``,
# the kanban guard): such a row is an interim reply, not the turn's last one.
_INTERIM_FINISH_REASONS = frozenset({
    "incomplete", "verification_required", "background_completion_pending", "verify_hook_continue",
    "kanban_terminal_required"})


def _completed_turn(message: dict) -> bool:
    """Whether *message* ends a completed turn: an assistant reply nothing continues past, or a
    standalone compaction summary (``role=user``, hidden, no live merged user turn), which is the whole
    transcript a freshly compressed continuation starts with. Any other hidden row is model-facing
    scaffolding (a held or rewritten answer) and never a boundary."""
    if message.get("display_kind") == "hidden":
        return message.get("role") == "user" and bool(message.get("_compressed_summary"))
    return (message.get("role") == "assistant" and not message.get("tool_calls")
            and message.get("finish_reason") not in _INTERIM_FINISH_REASONS)


def _completed_turn_prefix(history: list) -> list:
    """*history* through its last completed turn, or empty when no turn has completed: an in-flight
    turn is not part of a whole-session branch."""
    for index in range(len(history) - 1, -1, -1):
        if _completed_turn(history[index]):
            return history[:index + 1]
    return []


def _parent_turn_live(parent_session_id: str, persistence) -> bool:
    """Whether a branch's parent has a turn in flight: a session this process is running, or a turn
    lease its store holds (a session another process runs). The lease lives on the conversation's
    compression ROOT, so a compressed tip's own id alone does not see it."""
    ids = {str(parent_session_id)}
    if persistence is not None:
        with contextlib.suppress(Exception):  # ty: ignore[unresolved-reference]
            root = persistence.lineage.conversation_root(parent_session_id)
            if root:
                ids.add(str(root))
    with _sessions_lock:  # ty: ignore[unresolved-reference]
        if any(record.get("session_key") in ids and record.get("running")
               for record in _sessions.values()):  # ty: ignore[unresolved-reference]
            return True
    if persistence is None:
        return False
    try:
        return bool(ids & {str(sid) for sid in persistence.coordination.list_active_turn_lease_ids()})
    except Exception:  # health: allow BLE001 -- a lease read must not fail the branch (the unleased copy is complete)
        return False


def _branch_parent_history(display_history: list, parent_session_id: str, persistence) -> list:
    """The parent's rows a stored whole-session branch copies. A live parent's turn is still writing, so
    the child stops at its last completed turn (HADESK-1042), the rollback the canonical branch boundary
    applies: it never seeds an in-flight prompt, a held answer or an interim answer."""
    history = _visible_branch_history(display_history)
    return _completed_turn_prefix(history) if _parent_turn_live(parent_session_id, persistence) else history


def _branch_source_history(db, session: dict, old_key: str) -> list:
    """Rows a branch copies: the persisted DISPLAY projection reconciled with live memory (live history is
    the MODEL projection — post-compaction summary + tail — the child would lose every archived turn)."""
    with session["history_lock"]:
        in_memory_history = [
            dict(msg) for msg in list(session.get("display_history_prefix") or []) + list(session.get("history", []))
            if isinstance(msg, dict)]
    history = None
    with _persistence_for(db) as persistence:
        if persistence is not None:
            try:
                display_history = [m.as_openai_message()
                                   for m in persistence.messages.read_resume_conversations(old_key).display]
                history = _visible_branch_history(_reconcile_display_with_live(display_history, in_memory_history))
            except Exception:
                logger.debug("branch display projection read failed", exc_info=True)
    return history or _visible_branch_history(in_memory_history)


def _seed_branch_todo_state(session: dict, agent) -> None:
    """Carry the parent's todo list into the branch child.

    Branch history is the visible user/assistant projection (tool rows are dropped), so the
    child's ``_hydrate_todo_store`` finds no todo result and its store starts empty while the
    UI still shows the parent's list (#136606). Seed from the parent's authoritative snapshot:
    the live/cached runtime state first, then the persisted cold-resume projection.
    """
    state = _session_todo_state(session) or session.get("_branch_todo_state")
    if not state or not state.get("todos"):
        return
    restore = getattr(getattr(agent, "_todo_store", None), "restore", None)
    if not callable(restore):
        return
    try:
        restore(state["todos"], revision=state.get("revision") or 0)
    except Exception:
        logger.debug("branch todo seeding failed", exc_info=True)


def _branch_live(rid, params: dict, session: dict, *, omit_messages: bool = False) -> dict:
    # Idempotency (#65410, same registry as session.create): a client retrying a
    # branch whose first response was lost gets the SAME child, not a duplicate.
    idem_key = _str_param(params, "idempotency_key") or None
    if idem_key is not None:
        with _sessions_lock:
            now_gc = time.time()
            existing_sid, ts = _idempotency_keys.get(idem_key, (None, 0.0))
            if existing_sid is not None and existing_sid in _sessions:
                if now_gc - ts <= _IDEMPOTENCY_KEY_TTL:
                    # Refresh the TTL so back-to-back retries don't age out mid-flight.
                    _idempotency_keys[idem_key] = (existing_sid, now_gc)
                    return _ok(rid, _branch_idempotent_hit(existing_sid, _sessions[existing_sid], omit_messages))
                _idempotency_keys.pop(idem_key, None)
            # Stale key (child closed) or first attempt: fall through to a fresh
            # branch, which re-registers the key below.
    # Write into the parent's profile-scoped state.db; the launch handle would orphan rows.
    with _session_db(session) as db:
        if db is None:
            return _db_unavailable_error(rid, code=5008)
        old_key = session["session_key"]
        session["_branch_todo_state"] = _todo_state_from_db(db, old_key)
        history = _branch_source_history(db, session, old_key)
        if params.get("count") is None:
            # Whole-session branch of a live turn: copy through the last completed assistant reply,
            # the same rollback the canonical branch boundary applies (HADESK-1042). The turn can be
            # leased by ANOTHER process on this conversation's compression root, so the runtime's
            # `running` flag alone is not enough.
            with _persistence_for(db) as persistence:  # ty: ignore[unresolved-reference]
                if session.get("running") or _parent_turn_live(old_key, persistence):
                    history = _completed_turn_prefix(history)
        if not history:
            return _err(rid, 4008, "nothing to branch — send a message first")
        if isinstance(count := params.get("count"), int) and count > 0:
            history = history[:count]
        new_key, new_sid, source = _new_session_key(), uuid.uuid4().hex[:8], _session_source(session)
        try:
            title = params.get("name", "") or _branch_title(db, old_key)
            home = session.get("profile_home")
            _persist_branch(db, new_key, old_key, title, history, source=source,
                            cwd=None if _is_remote_launch_cwd(session) else _session_cwd(session),
                            profile_name=profile_name_for_home(home) or _current_profile_name(),
                            model=_session_default_route(session)[0], copy_fields=_BRANCH_COPY_FIELDS,
                            title_source="user" if params.get("name") else "derived",
                            user_id=_session_auth_user_id(session))
        except Exception as e:
            return _err(rid, 5008, f"branch failed: {e}")
    try:
        agent = _build_branch_agent(session, new_sid, new_key, history, source)
    except Exception as e:
        return _err(rid, 5000, f"agent init failed on branch: {e}")
    _seed_branch_todo_state(session, agent)
    session.pop("_branch_todo_state", None)
    if idem_key is not None:
        with _sessions_lock:
            _idempotency_keys[idem_key] = (new_sid, time.time())
            # The fresh reply's title, so an idempotent hit answers the SAME one
            # without a DB round-trip.
            if new_sid in _sessions:
                _sessions[new_sid]["branch_title"] = title
    response = {"session_id": new_sid, "stored_session_id": new_key, "title": title, "parent": old_key,
                "message_count": len(history), "info": _session_info(agent, _sessions.get(new_sid))}
    if omit_messages:
        response["messages_omitted"] = True
    else:
        response["messages"] = _history_to_messages(history, profile_home=session.get("profile_home"))
    return _ok(rid, response)


def _branch_idempotent_hit(existing_sid: str, session: dict, omit_messages: bool) -> dict:
    """The SAME result shape a fresh ``_branch_live`` returns for the existing child."""
    history = session.get("history") or []
    key = session.get("session_key") or ""
    response = {"session_id": existing_sid, "stored_session_id": key,
                "title": session.get("branch_title") or _branch_title_for(session),
                "parent": session.get("parent_session_id"), "message_count": len(history),
                "info": _fallback_session_info(session)}
    if omit_messages:
        response["messages_omitted"] = True
    else:
        response["messages"] = _history_to_messages(history, profile_home=session.get("profile_home"))
    return response


def _branch_title_for(session: dict) -> str:
    """The child's persisted title from its stored row, best-effort."""
    with contextlib.suppress(Exception):
        with _session_db(session) as db, _persistence_for(db) as persistence:
            if persistence is not None:
                return persistence.sessions.get_title(session.get("session_key") or "") or ""
    return ""


def register(server) -> None:
    """Publish this module's helpers onto ``server`` (rebound to its globals)."""
    bind_module(globals(), server, skip=("_",))
