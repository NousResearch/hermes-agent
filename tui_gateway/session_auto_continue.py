"""Auto-continue: resume a turn killed by a process/machine death, plus queued-prompt drain and
busy-submit handling. Bodies are rebound onto server.py's globals at install time
(method_ctx.bind_module), so they reference server.py globals bare."""

from __future__ import annotations

import contextlib
import os
from typing import Any

from .method_ctx import bind_module

# Supplied by server.py when bind_module installs these functions.
_persist_submit_user_row: Any
_notif_take_for_turn: Any

# A concluded turn (success, handled error, interrupt) clears its durable marker (turn_marker.py) in _run_prompt_submit's
# finally; only a process death leaves it behind, so a marker at session.resume proves the turn never finished AND the
# client never saw a terminal frame. Fresh: re-submit automatically (as the messaging gateway does). Stale: clear it
# and let the partial transcript speak.
# If the interruption is fresh, re-submit the interrupted prompt automatically (the messaging gateway has
# done this for restart-interrupted sessions since #27856); if it's stale, clear the marker and let the
# recovered partial transcript speak for itself — the user can ask to continue manually.
_AUTO_CONTINUE_FRESHNESS_MINUTES_DEFAULT = 15


def _auto_continue_config() -> tuple[bool, float, int]:
    """(enabled, freshness window in seconds, max attempts) from ``desktop.auto_continue`` in config.yaml."""
    desktop = _load_cfg().get("desktop")
    cfg = desktop.get("auto_continue") if isinstance(desktop, dict) else None
    cfg = cfg if isinstance(cfg, dict) else {}
    try:
        minutes = float(cfg.get("freshness_minutes", _AUTO_CONTINUE_FRESHNESS_MINUTES_DEFAULT))
    except (TypeError, ValueError):
        minutes = float(_AUTO_CONTINUE_FRESHNESS_MINUTES_DEFAULT)
    return (is_truthy_value(cfg.get("enabled"), default=True), max(0.0, minutes) * 60.0,
            _coerce_int_config_value(cfg.get("max_attempts"), 2, min_value=0))


def _session_home(session: dict) -> Path:
    """The HERMES_HOME the session's durable state lives in (profile-aware)."""
    return Path(session.get("profile_home") or _hermes_home)


def _retire_turn_marker(session: dict, *keys: str) -> None:
    """Drop the crash marker right before the terminal frame (not at turn-thread end: post-turn work outlives the
    client's answer, and quitting in that window would leave a marker that re-runs a finished turn). Extra ``keys``
    cover a session_key that compression rotated mid-turn."""
    home = _session_home(session)
    for key in dict.fromkeys((*keys, str(session.get("session_key") or ""))):
        if key:
            clear_turn_marker(home, key)


def _auto_continue_note(prompt: str) -> str:
    # Same opening as the gateway's recovery notes (transcript tooling recognizes both). The prompt is embedded: a hard
    # crash persists nothing else of the turn.
    return (f"{_AUTO_CONTINUE_NOTE_PREFIX} — the app or its backend process stopped before the turn could finish. "
            "Some of the work may already be complete; check the current state before redoing anything, then "
            f"finish the task. The interrupted request was:]\n\n{prompt}")


def _maybe_schedule_auto_continue(sid: str, session: dict, session_key: str) -> dict | None:
    """Kick off a continuation turn for a crash-interrupted session (session.resume cold paths). Returns a descriptor
    for the resume payload when scheduled, else None. The turn runs on a background thread after the deferred agent
    build via _run_prompt_submit, so the client that just resumed streams it."""
    # Hosted room turns are recovered by their durable task/lease state machine; generic auto-continue would bypass
    # its execution generation and duplicate work.
    if session.get("source") == "bot_room":
        return None
    home = _session_home(session)
    if (marker := read_turn_marker(home, session_key)) is None:
        return None
    if not marker.get("auto_continue", True):
        return None  # The mailbox owns recovery and receipt identity for imported turns.
    # Ownership, not forensics: a sibling backend sharing this HERMES_HOME can be mid-turn on this very session, so
    # its live marker says "someone is working on it", never "someone crashed". Leave the marker for its writer —
    # clearing it would cancel the live turn's own account of itself. See #94778.
    writer_state = marker_writer_state(marker)
    if writer_state == "alive" and marker.get("writer_pid") != os.getpid():
        logger.info("auto-continue for %s held back: marker writer pid %s is still alive (reader pid %s); the "
                    "marker is ownership evidence and the owner clears it", session_key,
                    marker.get("writer_pid"), os.getpid())
        return None
    enabled, freshness_secs, max_attempts = _auto_continue_config()
    age = time.time() - marker["started_at"]
    if not enabled or age > freshness_secs or marker["attempts"] >= max_attempts:
        clear_turn_marker(home, session_key)  # stale/disabled/crash-looping: a manual message continues
        return None
    if session.get("_auto_continue_scheduled"):
        return None
    session["_auto_continue_scheduled"] = True
    attempt, text = marker["attempts"] + 1, _auto_continue_note(marker["prompt"])

    def kickoff() -> None:
        rid = f"__auto_continue__{int(time.time() * 1000)}"
        try:
            _start_agent_build(sid, session)
            err = _wait_agent(session, rid, timeout=120.0)
        except Exception:
            logger.warning("auto-continue agent build failed for %s", sid, exc_info=True)
            err = {"error": {"message": "agent build failed"}}
        if err:  # leave the marker: the next resume retries (bounded by attempts)
            session["_auto_continue_scheduled"] = False
            return
        with session["history_lock"]:
            if session.get("running") or session.get("_turn_cancel_requested") or session.get("_finalized"):
                session["_auto_continue_scheduled"] = False  # a real user prompt beat us; it clears the marker
                return
            session["running"] = True
            session["_notif_turn_claim"] = claim = object()  # the exception release below frees only this claim
            session["last_active"] = time.time()
        # Ownership admission BEFORE message.start: a sibling backend sharing this HERMES_HOME may have written the
        # marker and still be mid-turn. Leave the marker so a later resume retries.
        # Running the continuation anyway would be the double-writer this fence exists to prevent. See
        # #94778.
        if _ensure_active_session_slot(sid, session) is not None:
            logger.info("auto-continue for %s refused: session has another live owner", session_key)
            with session["history_lock"]:
                session["running"] = False
                session["_auto_continue_scheduled"] = False
            return
        with session["history_lock"]:
            # Marker inputs read back by _run_prompt_submit: attempt count (crash breaker) and the ORIGINAL prompt (no
            # nested notes). Set here, not at schedule time, so a bail above leaves nothing for a racing user turn.
            session["_auto_continue_attempt"], session["_auto_continue_prompt"] = attempt, marker["prompt"]
        try:
            from gateway.warning_notifications import render_notification
            diagnostic = marker.get("notification_category") == "diagnostic"
            with _session_profile_runtime_scope(session):
                def announce():
                    _emit("status.update", sid, {"kind": "process", "text": "Resuming interrupted turn…"})
                    _emit("message.start", sid)
                render_notification(announce, platform="tui", diagnostic=diagnostic)
                _run_prompt_submit(rid, sid, session, text, display_kind="auto_continue",
                    **({"display_metadata": {"notification_category": "diagnostic"}} if diagnostic else {}))
        except Exception as exc:
            _notif_log_failure("auto-continue dispatch failed", exc)
            _notif_release_claim(session, claim)  # a user turn admitted after a refusal keeps its ``running``
    if _start_session_work(kickoff, name=f"auto-continue-{sid}") is None:
        session["_auto_continue_scheduled"] = False
        return None
    logger.info("auto-continue scheduled for session %s (attempt %d, interrupted %.0fs ago, writer pid %s: %s, "
                "reader pid %s)", session_key, attempt, age, marker.get("writer_pid"), writer_state, os.getpid())
    return {"attempt": attempt, "interrupted_at": marker["started_at"]}


def _ac_inflight_original(session: dict) -> str:
    turn = session.get("inflight_turn")
    return str(turn.get("user") or "").strip() if isinstance(turn, dict) else ""


def _has_reply_target(display_metadata: object) -> bool:
    """Whether a submission's display metadata carries a quote target: text equality with the live
    turn no longer means the same message, so the self-duplicate filters must leave it in the queue."""
    from agent.reply_quote import REPLY_METADATA_KEY
    return isinstance(display_metadata, dict) and bool(display_metadata.get(REPLY_METADATA_KEY))


def _enqueue_prompt(session: dict, text: Any, transport: Any, image_paths: list[str] | None = None,
                    turn_author: dict | None = None,
                    display_metadata: dict | None = None, automatic: bool = False,
                    goal_resume: str | None = None, hud_turn: bool = False) -> dict | None:
    """Queue a message for the next turn. Text-only arrivals share a slot and merge losslessly (like the
    consecutive-user merge in ``repair_message_sequence``); image-bearing, authored and quote-reply ones stay
    separate envelopes so attachment chronology, the sender and the reply target survive, as do HUD and app prompts. ``transport`` is
    pinned so the drained turn streams to its sender. Returns the envelope dict the text landed in (the
    merged head on a merge) so the caller can attach durable state to it; None when the text was dropped as
    a duplicate."""
    image_paths = list(image_paths or [])
    # Scrub live-turn self-duplicates first so the text merge below can't glue "{original}\n\n{later}" and re-fire the
    # original after a correction settles.
    # See #84417.
    _drop_queued_duplicates_of_inflight_user(session)
    text_only = not image_paths and isinstance(text, str)
    # A text-only self-copy of the live prompt would restart it on drain; an authored copy is another sender's message.
    if (text_only and not turn_author and not goal_resume and not _has_reply_target(display_metadata)
            and text.strip() == _ac_inflight_original(session) != ""):
        return None
    queued = {"text": text, "transport": transport, **({"image_paths": image_paths} if image_paths else {}),
              **({"_automatic": True} if automatic else {}),
              **({"goal_resume": goal_resume} if goal_resume else {}),
              **({"_hud_turn": True} if hud_turn else {}),
              **({"turn_author": turn_author} if turn_author else {}),
              **({"_queued_display_metadata": dict(display_metadata)} if display_metadata else {})}
    existing = session.get("queued_prompt")
    if (existing and text_only and not turn_author and not display_metadata
            and not goal_resume and not existing.get("goal_resume")
            and bool(existing.get("_automatic")) == automatic
            and bool(existing.get("_hud_turn")) == hud_turn
            and not existing.get("_queued_display_metadata")
            and isinstance(existing.get("text"), str)
            and not existing.get("image_paths") and not existing.get("turn_author")
            and not session.get("queued_prompts")):
        prev = existing["text"]
        existing["text"] = f"{prev}\n\n{text}" if prev and text else (prev or text)
        return existing
    if existing:
        session.setdefault("queued_prompts", []).append(queued)
    else:
        session["queued_prompt"] = queued
    return queued


def _sanitize_queued_entry_vs_inflight_user(entry: Any, original: str) -> dict | None:
    """Drop (``None``) a text-only self-duplicate of the live user text, or rewrite a merged slot
    ``"{original}\\n\\n{later}"`` to ``later`` so the correction survives without re-firing the original. Image-bearing
    and authored envelopes are left alone: chronology and the sender's own words are kept.

    Returns ``None`` to drop the envelope, or a (possibly rewritten) dict to keep. A merged slot
    ``"{original}\\n\\n{later}"`` (from ``_enqueue_prompt``'s consecutive text merge) is rewritten to just
    ``later`` so a later correction is not lost and the original is not re-fired (#84417). A
    quote-bearing envelope is another message even at identical text, so it is left alone too.
    """
    if not isinstance(entry, dict):
        return None
    text = entry.get("text")
    if (not original or entry.get("image_paths") or entry.get("turn_author") or entry.get("goal_resume")
            or _has_reply_target(entry.get("_queued_display_metadata")) or not isinstance(text, str)):
        return entry
    # A lossless text-merge may have glued the live original onto a later follow-up: keep the remainder.
    rest = next((text[len(original + sep):] for sep in ("\n\n", "\n") if text.startswith(original + sep)), text).strip()
    if not rest or rest == original:
        return None
    if rest == text.strip():
        return entry
    # Never let the removed self-copy survive in the independent answer projection.
    cleaned = {**entry, "text": rest}
    if "_goal_replies" in entry:
        replies = entry["_goal_replies"]
        cleaned["_goal_replies"] = replies[1:] if replies and replies[0][1] == original else []
    return cleaned


def _drop_queued_duplicates_of_inflight_user(session: dict) -> None:
    """Remove server-queue copies of the live turn's original user text: a mid-turn ``prompt.submit`` of the same text
    queued while redirect was unavailable must not drain and restart the original.

    A mid-turn ``prompt.submit`` of the same text can land in ``queued_prompt`` when redirect is not yet
    available (model not active, build window, tool boundary). If the user then corrects the turn with a
    different prompt via redirect, that stale self-duplicate must not ``_drain_queued_prompt`` after the
    redirected turn completes — otherwise the original prompt restarts as a fresh agent turn (#84417).
    """
    if not (original := _ac_inflight_original(session)):
        return
    entries = _queued_envelopes(session)
    cleaned = [_sanitize_queued_entry_vs_inflight_user(e, original) for e in entries]
    _retire_queued_user_rows(session, [e for e, c in zip(entries, cleaned) if c is None])
    _ac_set_queue(session, [c for c in cleaned if c is not None])


def _queued_envelopes(session: dict) -> list:
    """Every queued envelope, head first."""
    head = session.get("queued_prompt")
    return ([head] if head else []) + list(session.get("queued_prompts") or [])


def _retire_queued_user_rows(session: dict, envelopes: list) -> None:
    """Deactivate the accept-time rows of queued prompts that will never run: Stop, an agent reset, or
    the #84417 self-duplicate scrub dropping them. ``_persist_queued_user_row`` makes a queued prompt
    durable at accept and only the drain retired that row, so a discarded prompt stayed ACTIVE ahead of
    the live turn's reply; on the next resume ``repair_alternation`` glued it into the user's previous
    message and the model read a prompt the user had cancelled. Kept inactive, never deleted (the same
    marking the drain's re-placement uses). Caller holds ``history_lock``."""
    rows = [row for envelope in envelopes
            if isinstance(envelope, dict) and isinstance(row := envelope.get("_submit_user_row"), dict)
            and isinstance(row.get("_row_id"), int)]
    if not rows:
        return
    with _session_db(session) as db:
        if db is None:
            return
        for row in rows:
            try:
                # As in the drain: the row lives under the session it was written in, and an in-place
                # compaction may have re-sequenced it to a new id. Retire the row that is live NOW, or
                # its clone stays active (#123675).
                key = _submit_row_owner_key(row, session)
                live_id = db.resolve_active_row_id(key, row["_row_id"])
                if live_id is not None:
                    db.deactivate_message(key, live_id)
            except Exception:
                logger.debug("discarded queued-prompt row deactivate failed", exc_info=True)


def _ac_set_queue(session: dict, entries: list) -> None:
    """Write ``entries`` back as queued_prompt (head) + queued_prompts (rest)."""
    session["queued_prompt"] = entries[0] if entries else None
    if len(entries) > 1:
        session["queued_prompts"] = entries[1:]
    else:
        session.pop("queued_prompts", None)


def _interrupt_busy_session(sid: str, session: dict, agent: Any) -> None:
    """Interrupt a busy turn on a worker thread, never under ``history_lock`` (some providers can't apply ``interrupt()``
    until a blocking call returns; inline it stalled ``session.resume``). At most one interrupt worker per session so
    repeated steering can't leak threads."""
    use_agent = agent is not None and hasattr(agent, "interrupt")
    if not use_agent and not _session_uses_compute_host(session):
        return
    with session["history_lock"]:
        if session.get("_busy_interrupt_pending"):
            return
        session["_busy_interrupt_pending"] = True

    def interrupt() -> None:
        try:
            with contextlib.suppress(Exception):
                agent.interrupt() if use_agent else _get_compute_host_supervisor().interrupt(sid)
        finally:
            with session["history_lock"]:
                session["_busy_interrupt_pending"] = False
    threading.Thread(target=interrupt, daemon=True, name=f"busy-interrupt-{sid}").start()


def _ac_try_correction(rid, session: dict, agent: Any, method: str, plain_text: str, status: str) -> dict | None:
    """Apply ``agent.<method>(plain_text)`` (steer/redirect); on acceptance record the correction, scrub stale
    self-duplicates so the live turn's original text is not re-fired after settle, and return the ``status`` reply.
    None → caller falls through to the queue path."""
    try:
        if not getattr(agent, method)(plain_text):
            return None
    except Exception:
        return None
    with session["history_lock"]:
        _record_inflight_correction(session, plain_text)
        _drop_queued_duplicates_of_inflight_user(session)
        session["last_active"] = time.time()
    return _ok(rid, {"status": status})


def _session_compression_in_flight(session: dict) -> bool:
    """True when a compression lock is held for this session's durable id.

    Context compression is interrupt-protected (#23975), but a correction that reaches the
    provider mid-compression still aborts it with ``explicit_interrupt`` — the user's
    follow-up kills the very turn that would answer it (#61042). The channel-side busy
    path demotes interrupt→queue for the same reason (gateway/run_busy.py
    ``_session_has_compression_in_flight``, #56391); this is the local-RPC twin. Both
    blocking reads run off the event loop so a large state.db never freezes the dispatcher.
    """
    if session.get("_manual_compress_active"):  # held before/after the DB lock row exists (#133504)
        return True
    agent = session.get("agent")
    sid = str(getattr(agent, "session_id", "") or "") or str(session.get("session_key") or "")
    if not sid:
        return False
    try:
        with _session_db(session) as db, _persistence_for(db) as persistence:
            if persistence is None:
                return False
            holder = persistence.coordination.get_compression_lock_holder(session_id=sid)
    except Exception:
        logger.debug("compression in-flight check failed for session %s", sid, exc_info=True)
        return False
    # Production returns Optional[str]. Reject non-strings so a MagicMock auto-attr cannot
    # look like a held lock and needlessly demote every submit (see #96953).
    return isinstance(holder, str) and bool(holder)


def _persist_queued_user_row(session: dict, envelope: dict, display_kind: str | None) -> None:
    """Make a queued prompt durable the moment it is accepted. Writes the user row through the same
    #111868 machinery as an idle submit (so a cold ``session.resume`` sees it and a restart cannot lose
    it) and attaches the durable dict to the QUEUE ENVELOPE — never ``session["_submit_user_row"]``, the
    shared slot a possibly-still-staged in-flight turn owns. A text-only merge into an existing envelope
    rewrites the already-written row (and the staged dict) to the merged text in place, so cold readers
    see the merged text and the drained turn's ``_adopt_submit_user_row`` content match keeps working.
    A failed write stages nothing on the envelope; the drained turn then writes its own row as before.
    Caller holds ``history_lock`` (the durable row, the envelope text and the queue must move together —
    a drain cannot claim between the merge and the write)."""
    # The queue path bypasses prompt.submit's lazy row creation: the first message of a draft session can
    # be a queued one, and the message insert needs its sessions row.
    # Isolated compute-host turns are EXCLUDED exactly as prompt.submit excludes them (an isolated
    # dispatch returns before ``_persist_session_row_for_submit``): the worker process owns that turn's
    # persistence, and a local accept-time row would double it on drain.
    if _session_uses_compute_host(session):
        return
    _ensure_session_db_row(session)
    staged = envelope.get("_submit_user_row")
    if isinstance(staged, dict) and isinstance(staged.get("_row_id"), int):
        # Merge sync: the envelope text grew; the already-written row must not lag it.
        if staged.get("content") != envelope.get("text"):
            with _session_db(session) as db, _persistence_for(db) as persistence:
                if persistence is None:
                    return
                try:
                    # The staged dict records the session its row was written under; a rotated-away
                    # ``session_key`` misses that row's session_id and the merge update no-ops. An
                    # in-place compaction of the live turn may also have re-sequenced the row to a
                    # new id (the original was deactivated and cloned): follow it or the update
                    # no-ops against the dead original (#123675).
                    key = _submit_row_owner_key(staged, session)
                    live_id = persistence.messages.resolve_active_row_id(key, staged["_row_id"])
                    updated = live_id is not None and bool(
                        persistence.messages.set_user_message_content(key, live_id, envelope["text"]))
                except Exception:
                    logger.debug("queued-prompt row merge update failed", exc_info=True)
                    return
            if not updated:
                # No live row carries the prompt any more (compaction re-sequenced it away):
                # drop the staged row so the drained turn writes its own, rather than letting
                # the envelope claim a durable row that no longer exists.
                envelope.pop("_submit_user_row", None)
                return
            staged["_row_id"], staged["content"] = live_id, envelope["text"]
        return
    # ``display_metadata`` marker: ``reopen_session`` retires still-marked rows after a restart
    # discarded the in-memory queue (#125577); the drain's replacement row is unmarked.
    from persistence.conversation.messages import QUEUED_PROMPT_METADATA_KEY
    staged = _write_submit_user_row(
        session, envelope.get("text"), display_kind,
        accept_metadata={QUEUED_PROMPT_METADATA_KEY: True},
        display_metadata=envelope.get("_queued_display_metadata"))
    if staged is not None:
        envelope["_submit_user_row"] = staged
        if display_kind:
            envelope["_queued_display_kind"] = display_kind


def _replace_queued_user_row_for_turn(session: dict, queued: dict, is_dispatching: bool = False) -> dict | None:
    """Re-place a queued prompt's accept-time row at the transcript END before dispatching its turn.

    The accept-time write lands BEFORE the in-flight turn's assistant rows (raw ``[uA, uB, aA]``), and
    ``repair_alternation`` would glue the two user turns into one. So on drain: write an identical row
    with a fresh timestamp at the end via the normal ``_persist_submit_user_row`` — it slots
    ``session["_submit_user_row"]``, so the turn's ``_adopt_submit_user_row`` adopts it and the flush
    writes no second row (the exact existing contract) — then deactivate the early row (durable
    history, never deleted). Steady-state raw order: ``[uA, aA, uB, aB]``. Caller holds
    ``history_lock`` so a concurrent submit cannot interleave its own row between the two writes.
    """
    early = queued.get("_submit_user_row")
    if not (isinstance(early, dict) and isinstance(early.get("_row_id"), int)):
        return None  # no accept-time row (write failed / pre-feature envelope): the turn persists as before
    # Append the replacement FIRST: if that write fails nothing is deactivated, the accept-time row
    # stays active (the message stays visible) and the turn's crash persist persists it as before.
    # The DISPATCHING envelope's replacement carries no marker (its turn adopts the row immediately);
    # still-queued envelopes keep the never-drained marker (#125577) so a restart between drains
    # retires the row rather than gluing the never-run prompt into the previous turn.
    if is_dispatching:
        _persist_submit_user_row(session, queued.get("text"), queued.get("_queued_display_kind"),
                                 display_metadata=queued.get("_queued_display_metadata"))
    else:
        from persistence.conversation.messages import QUEUED_PROMPT_METADATA_KEY
        _persist_submit_user_row(session, queued.get("text"), queued.get("_queued_display_kind"),
                                 accept_metadata={QUEUED_PROMPT_METADATA_KEY: True},
                                 display_metadata=queued.get("_queued_display_metadata"))
    fresh = session.get("_submit_user_row")
    if not (isinstance(fresh, dict) and isinstance(fresh.get("_row_id"), int)):
        return None  # re-append wrote nothing: keep the accept-time row active
    queued["_submit_user_row"] = fresh  # the envelope follows the live row (a retry drains cleanly)
    _deactivate_accept_time_row(session, early)
    return fresh


def _deactivate_accept_time_row(session: dict, early: dict) -> None:
    """Retire a queued envelope's accept-time row once its replacement is written (never deleted)."""
    with _session_db(session) as db, _persistence_for(db) as persistence:
        if persistence is None:
            return
        try:
            # The accept-time dict records the session its row was written under; a rotated-away
            # ``session_key`` would miss it and leave that row ACTIVE beside its replacement in the
            # continuation — the [uA, uB, aA] shape this function exists to prevent. An in-place
            # compaction of the live turn may also have re-sequenced the row to a new id: deactivate
            # the row that is live NOW, or the clone stays active beside its replacement and the
            # queued prompt is active twice after the drain (#123675).
            key = _submit_row_owner_key(early, session)
            live_id = persistence.messages.resolve_active_row_id(key, early["_row_id"])
            if live_id is not None:
                persistence.messages.deactivate_message(key, live_id)
        except Exception:
            # Both rows briefly active merges in projection but never loses the message; deleting or
            # losing text would be worse.
            logger.debug("queued-prompt row re-placement deactivate failed", exc_info=True)


def _ac_claim_batch(session: dict) -> list[dict]:
    """Pop every waiting envelope from the queue head, FIFO, up to the first one from a different
    author or window (HUD or app), or carrying a quote target: one drained turn answers the whole backlog, but a turn runs as
    exactly one sender (``turn_author`` drives bot-chain hops and attribution) and one reply envelope
    (the batch's display metadata would otherwise land on an unrelated prompt), so either change ends
    the batch and the rest stays queued for the next pop. Caller holds turn admission."""
    entries = [e for e in ([session.get("queued_prompt")] + list(session.get("queued_prompts") or [])) if e]
    if entries and _has_reply_target(entries[0].get("_queued_display_metadata")):
        batch = entries[:1]
    else:
        author, hud = (entries[0].get("turn_author"), entries[0].get("_hud_turn")) if entries else (None, None)
        cut = next((i for i, e in enumerate(entries)
                    if e.get("turn_author") != author or e.get("_hud_turn") != hud
                    or _has_reply_target(e.get("_queued_display_metadata"))), len(entries))
        batch = entries[:cut]
    _ac_set_queue(session, entries[len(batch):])
    return batch


def _resolved_resume_text(session: dict, text: Any, token: str | None, *, media: bool = False) -> Any:
    """Resolve a locally parked Desktop resume here, including a drain that raced another turn."""
    if not token or not isinstance(text, str):
        return text
    from hermes_cli.goal_command import refresh_resume
    from hermes_cli.goals import GoalManager
    with _session_profile_runtime_scope(session):  # ty: ignore[unresolved-reference]  # server globals
        return refresh_resume(GoalManager(session["session_key"]), text, token, media=media)


def _ac_resolve_batch(session, batch):
    """Retire stale generated rows without combining them with adjacent user submissions."""
    kept, texts = [], []
    for envelope in batch:
        text = _resolved_resume_text(session, envelope.get("text"), envelope.get("goal_resume"),
                                     media=bool(envelope.get("image_paths")))
        if text is None and envelope.get("goal_resume"):
            early = envelope.get("_submit_user_row")
            if isinstance(early, dict) and isinstance(early.get("_row_id"), int):
                with session["history_lock"]:
                    _deactivate_accept_time_row(session, early)
            continue
        if envelope.get("goal_resume") and text != envelope.get("text"):
            # An edited resume or leftover attachment must not replay stale text as a goal reply.
            envelope.pop("_goal_replies", None)
        kept.append(envelope)
        texts.append(text)
    return kept, texts


def _ac_batch_text(texts: list) -> Any:
    """Join batched prompts in arrival order. Plain strings join with a blank line (the same shape as
    ``_enqueue_prompt``'s text merge); any structured payload turns the whole batch into one parts list."""
    if len(texts) == 1:
        return texts[0]
    if all(isinstance(t, str) for t in texts):
        return "\n\n".join(t for t in texts if t)
    parts: list = []
    for t in texts:
        chunk = (list(t) if isinstance(t, list) else [t] if isinstance(t, dict)
                 else [{"type": "text", "text": str(t)}] if t not in (None, "") else [])
        if parts and chunk:
            parts.append({"type": "text", "text": "\n\n"})
        parts.extend(chunk)
    return parts


def _replace_batch_user_rows(session: dict, batch: list[dict], text: Any, display_kind: str | None,
                             display_metadata: dict | None = None) -> dict | None:
    """Durable half of a batched drain: ONE unmarked row carrying the combined text at the end,
    then each accept-time row is retired. No early rows (compute-host sessions, non-text payload,
    failed write) leave them active so nothing is lost. ``display_metadata`` re-attaches the
    dispatching batch's quote target when a note rewrote the text. Caller holds ``history_lock``."""
    if len(batch) == 1 and text == batch[0].get("text"):
        return _replace_queued_user_row_for_turn(session, batch[0], is_dispatching=True)
    early = [r for e in batch if isinstance(r := e.get("_submit_user_row"), dict) and isinstance(r.get("_row_id"), int)]
    if not early:
        return None
    _persist_submit_user_row(session, text, display_kind, display_metadata=display_metadata)
    fresh = session.get("_submit_user_row")
    if not (isinstance(fresh, dict) and isinstance(fresh.get("_row_id"), int)):
        return None
    for row in early:
        _deactivate_accept_time_row(session, row)
    return fresh


def _handle_busy_submit(rid, sid: str, session: dict, text: Any, transport: Any, queued: bool = False,
                        turn_author: dict | None = None, display_kind: str | None = None,
                        display_metadata: dict | None = None, goal_resume: str | None = None,
                        hud_turn: bool = False) -> dict | None:
    """Apply ``display.busy_input_mode`` to a mid-turn prompt instead of rejecting it (rejection made clients busy-retry
    and drop sends): ``interrupt`` (default) → redirect, falling back to hard interrupt + queue; ``queue`` → queue only;
    ``steer`` → inject after the current atomic action. ``queued=True`` (client queue drain) forces queue mode: a "run
    after" message must NEVER become a live correction."""
    from agent.reply_quote import REPLY_METADATA_KEY
    submitted_at = time.time()  # ty: ignore[unresolved-reference]  # server globals
    mode = "queue" if queued or goal_resume else _load_busy_input_mode()
    # A quote reply cannot ride a correction: the steer/redirect path carries no display metadata,
    # so queue it as the next turn instead of silently dropping its reply target.
    if mode in ("steer", "interrupt") and (display_metadata or {}).get(REPLY_METADATA_KEY):
        mode = "queue"
    agent = session.get("agent")
    # Compression in flight demotes steer/interrupt to queue: a correction delivered
    # mid-compression aborts the compression instead of waiting for it (#61042). The
    # follow-up drains when compression finishes — the Discord-gateway contract.
    if mode in ("steer", "interrupt") and _session_compression_in_flight(session):
        mode = "queue"
    with session["history_lock"]:
        if not session.get("running"):
            return None  # turn ended since prompt.submit's busy check; caller retries on the idle session
        # Typed while the turn ran, in any busy mode: the running turn no longer counts as unattended.
        session["_turn_user_input"] = True
        # Claim images AND staged audio/video together so a later paste isn't consumed when the turn yields
        # and a clip never stays pending for the next, unrelated prompt.
        claimed_images = list(session.get("attached_images") or [])
        claimed_media = list(session.get("attached_media") or [])
        image_paths = claimed_images + claimed_media
        if claimed_images:
            session["attached_images"] = []
        if claimed_media:
            session["attached_media"] = []
    plain_text = _coerce_message_text(text).strip() if not image_paths and _is_text_only_busy_payload(text) else ""
    # Text-only corrections steer/redirect in place when supported; media payloads and older agents fall through to
    # the proven interrupt + queue path.
    if plain_text and agent is not None:
        supported = {
            "steer": hasattr(agent, "steer"),
            "interrupt": getattr(agent, "_supports_active_turn_redirect", False) is True and hasattr(agent, "redirect")}
        method, status = {"steer": ("steer", "steered"), "interrupt": ("redirect", "redirected")}.get(mode, (None, None))
        if (method and supported[mode]
                and (resp := _ac_try_correction(rid, session, agent, method, plain_text, status)) is not None):
            return resp
    # Queue before asking the live turn to stop. Never call a provider/compute-host method under history_lock: an
    # interrupt can wait behind the op it cancels.
    with session["history_lock"]:
        if not session.get("running"):
            if claimed_images:
                session["attached_images"] = claimed_images + list(session.get("attached_images") or [])
            if claimed_media:
                session["attached_media"] = claimed_media + list(session.get("attached_media") or [])
            return None
        envelope = _enqueue_prompt(session, text, transport, image_paths=image_paths, turn_author=turn_author,
                                   display_metadata=display_metadata, automatic=bool(display_kind), goal_resume=goal_resume,
                                   hud_turn=hud_turn)
        # Durable AT ACCEPT (not when the turn runs): a cold resume sees the queued message and a
        # backend restart cannot lose it. Lives on the envelope, never the shared session slot.
        if envelope is not None:
            if not (turn_author or display_kind):
                # One merged text slot can straddle a question. Keep its original submissions.
                envelope.setdefault("_goal_replies", []).append((submitted_at, text))
            _persist_queued_user_row(session, envelope, display_kind)
        session["last_active"] = time.time()
    # Attachments need their own model invocation: queue without cancelling so the user gets both results in order.
    # ``steer`` must NEVER escalate to a hard interrupt: it would kill the live turn AND drop ``AIAgent._pending_steer``
    # (earlier accepted steers); steer fall-throughs stay FIFO-queued.
    # A burst of user messages while the agent is busy can land as a mix of accepted steers (stashed in
    # ``AIAgent._pending_steer``) and fall-through queue envelopes (payload not steerable, ``steer()``
    # rejected/raised). A hard interrupt here kills the live turn AND ``AIAgent.interrupt()`` drops the
    # pending steer buffer — silently destroying the earlier messages of the burst. See #86134.
    if mode == "interrupt" and not image_paths:
        _interrupt_busy_session(sid, session, agent)
    return _ok(rid, {"status": "queued"})


def _drain_queued_prompt(rid, sid: str, session: dict) -> bool:
    """Fire every queued next-turn prompt as ONE turn if any is waiting and the session is idle (FIFO, split only
    at a sender change). True when dispatched: the caller skips lower-priority follow-ups this cycle (the user's
    message wins)."""
    with _session_turn_admission(session) as admitted:
        if not admitted or session.get("_closing") or not session.get("queued_prompt") or session.get("running"):
            return False
        queue_generation = int(session.get("_queued_prompt_generation", 0))
        batch = _ac_claim_batch(session)
        session["running"] = True
        session["_notif_turn_claim"] = claim = object()  # the exception release below frees only this claim
        # Each queuer's transport is pinned so the drained turn reaches every client that sent part of it — but
        # ATTACHED, not rebound: a mid-turn prompt from a second client used to silence the first for the
        # whole drained turn. A peer that disconnected while its prompt sat in the queue is skipped: the
        # prompt still runs, only the dead pin is dropped.
        for envelope in batch:
            queued_transport = envelope.get("transport")
            if queued_transport is not None and not _transport_is_dead(queued_transport):
                _attach_session_transport(session, queued_transport)
    use_compute_host = _session_uses_compute_host(session)
    with session["history_lock"]:
        if int(session.get("_queued_prompt_generation", 0)) != queue_generation:
            # Generation bump cancelled the claim (Stop, compress re-anchor, …): don't dispatch, but restore the
            # claimed batch ahead of whatever advanced into the slot so a legitimate follow-up isn't dropped.
            # See #84417.
            advanced = session.get("queued_prompt")
            _ac_set_queue(session, [*batch, *([advanced] if advanced else []), *(session.get("queued_prompts") or [])])
            session["running"] = False
            return True
    batch, texts = _ac_resolve_batch(session, batch)
    if not batch:
        _notif_release_claim(session, claim)  # ty: ignore[unresolved-reference]  # server globals
        return _drain_queued_prompt(rid, sid, session)  # a different sender may still be queued
    text = _ac_batch_text(texts)
    human_text = text
    # Results that arrived while the user waited ride the same turn, labelled as the messaging gateway labels a
    # mixed batch. Not into a bot sender's turn (``turn_author``) nor a compute host (its registry is remote).
    notes, settle_notes = (None, None) if use_compute_host or batch[0].get("turn_author") else _notif_take_for_turn(
        sid, session)
    if notes is not None:
        user = f"[User message]\n{text}" if isinstance(text, str) else _ac_batch_text(["[User message]", text])
        text = _ac_batch_text([user, f"[Internal notification, not user input]\n{notes}"])
    kinds = {e.get("_queued_display_kind") for e in batch}
    display_kind = kinds.pop() if len(kinds) == 1 else None
    kwargs: dict = {"queued_prompt_generation": queue_generation}
    if display_kind:
        kwargs["display_kind"] = display_kind
    # Mixed batches keep every item in the model input, but only user text can answer a paused goal.
    kwargs["goal_reply"] = tuple(part for e in batch for part in e.get("_goal_replies", ()))
    if image_paths := [p for e in batch for p in (e.get("image_paths") or [])]:
        kwargs["image_paths"] = image_paths
    from session_rules.voice_transcripts import merged_batch_display_metadata
    if metadata := merged_batch_display_metadata([e.get("_queued_display_metadata") for e in batch]):
        kwargs["display_metadata"] = metadata
    # Re-place the accept-time rows (if any) at the transcript END before the turn's rows follow
    # them, and slot the dispatching batch's fresh row for adoption. EVERY still-queued envelope is
    # re-placed in acceptance order: a later-accepted prompt's row must never sit behind while an
    # earlier one heals past it, or a crash between drains would permanently render the later
    # prompt before the earlier one. Under history_lock so a concurrent submit can't interleave
    # its own row write between the re-append and the deactivation.
    with session["history_lock"]:
        session["hud_turn"] = bool(batch[0].get("_hud_turn"))  # one batch, one window
        dispatch_row = _replace_batch_user_rows(session, batch, text, display_kind,
                                                kwargs.get("display_metadata"))
        still_queued = (([session["queued_prompt"]] if session.get("queued_prompt") else [])
                        + list(session.get("queued_prompts") or []))
        for envelope in still_queued:
            _replace_queued_user_row_for_turn(session, envelope)
        # The single adoption slot must hold the DISPATCHING batch's row (the loop above leaves
        # the last processed one there) or the turn would adopt the wrong prompt's row.
        if dispatch_row is not None:
            session["_submit_user_row"] = dispatch_row
        else:
            session.pop("_submit_user_row", None)
    # The compute-host frame has no author field, so only the inline runner receives it.
    author_kwargs = {"turn_author": batch[0]["turn_author"]} if batch[0].get("turn_author") else {}
    dispatch_failed = accepted = False
    try:
        if not use_compute_host:
            if notes is not None:
                session["_start_user_text"] = human_text
            try:
                accepted = _run_prompt_submit(rid, sid, session, text, **kwargs, **author_kwargs)
            finally:
                session.pop("_start_user_text", None)
        elif (resp := _submit_prompt_to_compute_host(rid, sid, session, text, **kwargs)).get("error"):
            with session["history_lock"]:
                session["running"] = False
                _clear_inflight_turn(session)
            _emit("error", sid, {"message": str((resp.get("error") or {}).get("message") or "queued prompt failed")})
            dispatch_failed = True
    except Exception as exc:
        _notif_log_failure("queued prompt dispatch failed", exc)
        _notif_release_claim(session, claim)
        dispatch_failed = True
    if settle_notes is not None:
        settle_notes(bool(accepted))  # a refused or failed turn hands the results back to the poller
    if dispatch_failed:
        with session["history_lock"]:
            drain_next = bool(session.get("queued_prompt")) and not session.get("_turn_cancel_requested")
        if drain_next:
            _drain_queued_prompt(rid, sid, session)
    return True


def _inflight_snapshot(session: dict) -> dict | None:
    turn = session.get("inflight_turn")
    if not isinstance(turn, dict):
        return None
    user, assistant = str(turn.get("user") or "").strip(), str(turn.get("assistant") or "")
    streaming, error = bool(turn.get("streaming")), str(turn.get("error") or "").strip()
    if not (user or assistant or streaming or error):
        return None
    snapshot = {"assistant": assistant, "streaming": streaming, "user": user}
    if isinstance(display_kind := turn.get("display_kind"), str) and display_kind:
        snapshot["display_kind"] = display_kind
    if isinstance(display_metadata := turn.get("display_metadata"), dict):
        from tui_gateway.display_bounds import bounded_display_metadata  # model-only speech stays off resume
        snapshot["display_metadata"] = bounded_display_metadata(display_metadata)
    raw_offsets = turn.get("correction_offsets") or []
    correction_pairs = [(str(c), raw_offsets[i] if i < len(raw_offsets) else None)
                        for i, c in enumerate(turn.get("corrections") or []) if str(c).strip()]
    if correction_pairs:
        # Mid-turn redirects alongside (not over) the original prompt so resume can rebuild every user bubble; offsets
        # only when every correction has one so clients can trust the pairing.
        snapshot["corrections"] = [c for c, _ in correction_pairs]
        if all(isinstance(offset, int) and offset >= 0 for _, offset in correction_pairs):
            snapshot["correction_offsets"] = [int(offset) for _, offset in correction_pairs]  # type: ignore[arg-type]
    if error:
        # Retained failed turn (_fail_inflight_turn): a resuming client must rebuild the failed bubble, not render the
        # partial text as a healthy reply.
        snapshot.update(error=error, status=str(turn.get("status") or "error"), recoverable=bool(turn.get("recoverable")))
        if isinstance(surface := turn.get("error_surface"), dict) and surface:
            snapshot["error_surface"] = surface
    return snapshot


def _emit_terminal_turn_error(
    sid: str, session: dict, error: Any, error_surface: Optional[dict] = None, *, retire_marker: bool = True) -> None:
    """Close a failed turn with the same ``status: "error"`` ``message.complete`` frame as the returned-error path,
    retaining the turn so a client that missed the frame recovers it from ``session.resume``'s ``inflight``.
    ``error_surface`` ({layer, code, retryable}) is classified from an exception if absent."""
    agent = session.get("agent")
    if error_surface is None and isinstance(error, BaseException):
        with contextlib.suppress(Exception):
            from agent.error_surface import build_error_surface_from_exception
            error_surface = build_error_surface_from_exception(
                error, provider=str(getattr(agent, "provider", "") or ""), model=str(getattr(agent, "model", "") or ""),
                api_key=getattr(agent, "api_key", None))
    with session["history_lock"]:
        _fail_inflight_turn(session, error, error_surface=error_surface)
        turn = session.get("inflight_turn") or {}
        message, partial = str(turn.get("error") or "turn failed"), str(turn.get("assistant") or "")
        cols = int(session.get("cols", 80))
    text = partial or turn_error_text(message, error_surface)
    rendered = ""
    with contextlib.suppress(Exception):
        rendered = render_message(text, cols)
    payload = {"text": text, "usage": _get_usage(agent) if agent is not None else {}, "status": "error",
               "error": message, "recoverable": True, **({"error_surface": error_surface} if error_surface else {}),
               **({"partial": True} if partial else {}), **({"rendered": rendered} if rendered else {})}
    if retire_marker:
        _retire_turn_marker(session)
    _emit("message.complete", sid, payload)


def _restore_agent_history_after_turn_error(session: dict, agent) -> bool:
    """Keep a failed turn's working transcript: ``AIAgent`` persists its messages independently, so after a raise the
    next prompt must see them, not the pre-turn snapshot."""
    agent_messages = getattr(agent, "_session_messages", None)
    if not isinstance(agent_messages, list):
        return False
    with session["history_lock"]:
        session["history"] = list(agent_messages)
        session["history_version"] = int(session.get("history_version", 0)) + 1
    return True


def _queued_prompt_snapshot(session: dict) -> dict | None:
    """The accepted next-turn prompt without its transport handle, for the live-session projection (Desktop may
    reconnect while it is still queued)."""
    queued = session.get("queued_prompt")
    user = _inflight_text(queued.get("text")) if isinstance(queued, dict) else ""
    return {"user": user} if user else None


def register(server) -> None:
    """Publish this module's helpers + handlers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))
