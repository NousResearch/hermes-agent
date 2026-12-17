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


def _build_branch_agent(session: dict, new_sid: str, new_key: str, history: list, source: str,
                        cwd: str | None = None):
    """Build + register the branched agent in the parent's profile; the DEDICATED db handle is ours until
    ``_transfer_db_to_agent`` (released here on failure). *cwd*: a fork's own checkout (explicit)."""
    explicit_cwd = bool(cwd) or bool(session.get("explicit_cwd"))
    cwd = cwd or _session_cwd(session)  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
    parent_home = session.get("profile_home")
    parent_user_id = _session_auth_user_id(session)
    branch_db, branch_owns_db = _profile_session_db(parent_home) if parent_home else (None, False)
    branch_persistence = _persistence_beside(branch_db)
    try:
        with _profile_build_scope(parent_home):
            agent = _make_agent_in_context(new_sid, new_key, session_db=branch_db, persistence=branch_persistence,
                                           platform_override=source,
                                           cwd_override=cwd,
                                           context_cwd_is_launch_artifact=(not explicit_cwd
                                                                           and _context_cwd_is_launch_artifact(session)),
                                           auth_user_id=parent_user_id)
            _init_session(new_sid, new_key, agent, list(history), cols=session.get("cols", 80),
                          cwd=cwd, session_db=branch_db, source=source, profile_home=parent_home,
                          explicit_cwd=explicit_cwd)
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
        history = _branch_source_history(db, session, old_key)
        if not history:
            return _err(rid, 4008, "nothing to branch — send a message first")
        if isinstance(count := params.get("count"), int) and count > 0:
            history = history[:count]
        new_key, new_sid, source = _new_session_key(), uuid.uuid4().hex[:8], _session_source(session)
        fork = None
        if params.get("worktree"):
            fork, err = _branch_fork_worktree(rid, session, new_sid)
            if err:
                return err
        try:
            title = params.get("name", "") or _branch_title(db, old_key)
            home = session.get("profile_home")
            _persist_branch(db, new_key, old_key, title, history, source=source,
                            cwd=fork["cwd"] if fork else None if _is_remote_launch_cwd(session) else _session_cwd(session),
                            profile_name=profile_name_for_home(home) or _current_profile_name(),
                            model=_session_default_route(session)[0], copy_fields=_BRANCH_COPY_FIELDS,
                            title_source="user" if params.get("name") else "derived",
                            user_id=_session_auth_user_id(session))
        except Exception as e:
            _drop_fork_worktree(fork)
            return _err(rid, 5008, f"branch failed: {e}")
    try:
        agent = _build_branch_agent(session, new_sid, new_key, history, source, cwd=fork and fork["cwd"])
    except Exception as e:
        # The stored row is already written with the fork's checkout as its cwd: keep that tree so a
        # resume of the row opens there, never in the parent's folder.
        return _err(rid, 5000, f"agent init failed on branch: {e}")
    if fork and new_sid in _sessions:  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
        _sessions[new_sid]["fork_worktree"] = fork  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
    if idem_key is not None:
        with _sessions_lock:
            _idempotency_keys[idem_key] = (new_sid, time.time())
            # The fresh reply's title, so an idempotent hit answers the SAME one
            # without a DB round-trip.
            if new_sid in _sessions:
                _sessions[new_sid]["branch_title"] = title
    response = {"session_id": new_sid, "stored_session_id": new_key, "title": title, "parent": old_key,
                "message_count": len(history), "info": _session_info(agent, _sessions.get(new_sid))}
    if fork:
        response["worktree"] = _fork_worktree_info(fork)
    if omit_messages:
        response["messages_omitted"] = True
    else:
        response["messages"] = _history_to_messages(history, profile_home=session.get("profile_home"))
    return _ok(rid, response)


def _branch_fork_worktree(rid, session: dict, new_sid: str):
    """The fork's own checkout of the parent's exact commit -> ``(fork, None)``, or ``(None, error)`` BEFORE any
    child exists: a fork that cannot get its checkout is refused, never created writing in the parent's folder."""
    if _session_uses_compute_host(session) or _is_remote_launch_cwd(session):  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
        return None, _err(rid, 4095, "this chat's folder is not on this computer, so it can't be forked into a worktree")  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
    from hermes_cli.worktree_ops import fork_worktree_at
    try:
        return fork_worktree_at(_session_cwd(session), f"fork-{new_sid}"), None  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
    except (RuntimeError, OSError) as e:
        return None, _err(rid, 4095, f"couldn't create a worktree, so no fork was made: {e}")  # ty: ignore[unresolved-reference]  # method_ctx binds server globals


def _drop_fork_worktree(fork: dict | None) -> None:
    if fork:
        from hermes_cli.worktree_ops import remove_fork_worktree
        remove_fork_worktree(fork)


def _fork_worktree_info(fork: dict) -> dict:
    return {key: fork[key] for key in ("path", "cwd", "branch", "base_sha", "source_branch", "dirty")}


def _branch_idempotent_hit(existing_sid: str, session: dict, omit_messages: bool) -> dict:
    """The SAME result shape a fresh ``_branch_live`` returns for the existing child."""
    history = session.get("history") or []
    key = session.get("session_key") or ""
    response = {"session_id": existing_sid, "stored_session_id": key,
                "title": session.get("branch_title") or _branch_title_for(session),
                "parent": session.get("parent_session_id"), "message_count": len(history),
                "info": _fallback_session_info(session)}
    if fork := session.get("fork_worktree"):
        response["worktree"] = _fork_worktree_info(fork)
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
