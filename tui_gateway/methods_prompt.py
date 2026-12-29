"""Prompt / attachment / respond JSON-RPC handlers.

Bodies are rebound onto server.py's globals at install time (see
method_ctx.bind_module), so they reference server.py globals bare.
"""

from typing import TYPE_CHECKING, Any
import contextlib

from tui_gateway import user_device_sidecar

from .method_ctx import HandlerRegistry, bind_module

if TYPE_CHECKING:
    # Installed by bind_module against the owning server namespace, not imported at runtime.
    from collections.abc import Callable
    import logging

    _ok: Callable[[Any, dict], dict]
    _err: Callable[..., dict]
    _sess: Callable[[dict, Any], tuple[Any, Any]]
    _sessions: dict[str, dict]
    _methods: dict[str, Callable[..., Any]]
    _create_session: Callable[..., dict]
    logger: logging.Logger

_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped


_STALE_TARGET_MSG = "target user message is no longer in session history"
_GROUP_PROBE_FAILED_MSG = "Could not verify this group. Try again after the gateway recovers."


def _history_user_indices(history: list) -> list:
    """Indices of canonical live-user turns, including composite carriers."""
    from session_rules.turns import user_originated_turn_view
    return [i for i, m in enumerate(history) if user_originated_turn_view(m) is not None]


def _message_row_id(msg: dict):
    """Durable SQLite row id from a history entry (``_row_id`` else ``row_id``), or None."""
    raw = msg.get("_row_id")
    if raw is None:
        raw = msg.get("row_id")
    with contextlib.suppress(TypeError, ValueError):
        return None if raw is None else int(raw)
    return None


def _mem_db_pair_agrees(mem, db_msg) -> bool:
    """True when a live-memory entry plausibly corresponds to a durable row: roles and
    display-marker status must match (a marker shifts every later position) and an
    addressable user turn must show the same text (multimodal: role/marker suffice)."""
    if not isinstance(mem, dict) or not isinstance(db_msg, dict):
        return False
    if mem.get("role") != db_msg.get("role"):
        return False
    if mem.get("role") == "user":
        from session_rules.turns import user_originated_turn_view, sanitize_context
        mem_view = user_originated_turn_view(mem)
        db_view = user_originated_turn_view(db_msg)
        if (mem_view is None) != (db_view is None):
            return False
        if mem_view is None:
            return bool(mem.get("display_kind")) == bool(db_msg.get("display_kind"))
        mem_content = mem_view.get("content")
        db_content = db_view.get("content")
        if isinstance(mem_content, str) and isinstance(db_content, str):
            return sanitize_context(mem_content).strip() == sanitize_context(db_content).strip()
        return True
    return bool(mem.get("display_kind")) == bool(db_msg.get("display_kind"))


def _find_user_turn_by_row_id(history: list, target_row_id: int):
    """``(user_ordinal, history_index)`` for ``target_row_id``, or None.

    Exact ``_row_id`` matches only. An id absorbed into a merge carrier must NOT
    resolve here: the carrier's own index cuts the whole merged pair away, but a
    rewind aimed at the absorbed row has to retain the carrier's earlier half —
    that mapping is `_resolve_truncate_row_id`'s durable-prefix path.
    """
    return next(
        ((u_ord, h_idx) for u_ord, h_idx in enumerate(_history_user_indices(history))
         if _message_row_id(history[h_idx]) == target_row_id), None)


def _load_durable_truncation_history(
    session: dict, fallback_sid: str = "", repair_alternation: bool = True):
    """Load the durable live-replay transcript, or None when it cannot be proven safe."""
    # Same stale-key hazard as the submit row and the out-of-band probe: a compression rotation moves the
    # live tip off session_key, and this is the load every adoption path replays from — reading the parent
    # returns a transcript without the continuation (#123545).
    session_key = _submit_row_target_key(session) or str(fallback_sid or "")
    if not session_key:
        return []
    from persistence.conversation.messages import ConversationRequest
    try:
        with _session_db(session) as db, _persistence_for(db) as persistence:
            if persistence is None:
                return None
            return [message.as_openai_message() for message in persistence.messages.read_conversation(
                session_key, ConversationRequest(repair_alternation=repair_alternation, include_row_ids=True))]
    except Exception:
        logger.debug(
            "prompt.submit: failed loading durable history for session %s", session_key,
            exc_info=True)
        return None


def _resolve_truncate_row_id(session: dict, history: list, target_row_id: int):
    """Resolve ``truncate_before_row_id`` against the live list: a
    ``(user_ordinal, history_index)`` pair, or — when the target is a durable
    row absorbed into a repaired live carrier — a triple appending the
    physical ``durable_prefix`` to cut from. None refuses (fail closed);
    a client-supplied ordinal is never trusted as a fallback.

    Prefer in-memory ``_row_id`` / ``row_id`` stamps. When a live turn rewrote ``session["history"]``
    without stamps (provider-format messages), load the session's durable transcript with
    ``include_row_ids=True`` and map the matched user-turn ordinal onto the live list. See #82959.

    A cold resume/reload materializes the live history with ``repair_alternation=True``, so the
    live list is the REPAIRED projection of the physical rows: a user;user run is merged into
    its first row and the absorbed rows' ids have no live ordinal. When the physical target row
    lives inside such a merged carrier, resolving to the carrier's own index would cut the whole
    pair (losing the unanswered earlier half); instead the durable prefix — the physical rows
    strictly before the target — is returned so the cut keeps the inner row boundary (#94486).
    """
    if (hit := _find_user_turn_by_row_id(history, target_row_id)) is not None:
        return hit
    # Identity lookups read the UN-REPAIRED transcript: repair merges any user;user run
    # into its first row (a model-switch marker run, or an interrupted turn that persisted
    # no assistant row followed by a resend), and the merged row keeps only the first
    # row's _row_id — the absorbed rows' ids vanish from the repaired view, so resolving
    # against it fails closed on rows that are physically present (#94486's live-session
    # shape). Resolution must read the physical rows, the same discipline the rebind path
    # applies below for the active-id set.
    db_history = _load_durable_truncation_history(session, repair_alternation=False)
    if db_history is None:
        return None
    # Heal missing stamps only when EVERY pair agrees: the live list can carry
    # optimistic/marker rows while the durable copy is physical, and the two can coincide
    # in length while position-shifted; a stamp on a misaligned pair is sticky (re-aims
    # every later rewind at the wrong durable row).
    if len(db_history) == len(history) and all(
            _mem_db_pair_agrees(mem, db_msg) for mem, db_msg in zip(history, db_history)):
        for mem, db_msg in zip(history, db_history):
            if (db_rid := _message_row_id(db_msg)) is not None and _message_row_id(mem) is None:
                mem["_row_id"] = db_rid
        if (hit := _find_user_turn_by_row_id(history, target_row_id)) is not None:
            return hit
    if (db_hit := _find_user_turn_by_row_id(db_history, target_row_id)) is None:
        return None
    db_ord, db_idx = db_hit
    mem_user_indices = _history_user_indices(history)
    if db_ord < len(mem_user_indices) and _mem_db_pair_agrees(
            history[mem_user_indices[db_ord]], db_history[db_idx]):
        # Same-ordinal mapping across aligned lists: the live turn at that user
        # ordinal shows the same content as the durable target.
        return db_ord, mem_user_indices[db_ord]
    # The live list can be the REPAIRED projection of these physical rows (a cold
    # resume/reload materializes session["history"] with repair_alternation=True):
    # the user;user run ending in the target row is merged into its FIRST row, so
    # every user ordinal after the run shifts down and the target has no live
    # ordinal of its own. Map the durable row onto the merge survivor that owns it
    # — the carrier whose own or absorbed id names the target — gated on the
    # carrier holding the durable target's text (repair folds a run with a
    # "\n\n" join, so the target's sanitized text is a whole part of the carrier).
    # The returned index keeps the merged pair: the prefix cut below carves the
    # durable target's own boundary out of it instead of dropping both rows.
    for u_ord, h_idx in enumerate(mem_user_indices):
        carrier = history[h_idx]
        absorbed_ids = [rid for rid in (carrier.get("_absorbed_row_ids") or ())
                        if isinstance(rid, int)]
        if target_row_id != _message_row_id(carrier) and target_row_id not in absorbed_ids:
            continue
        if not _merge_carrier_holds_target_text(carrier, db_history[db_idx]):
            continue
        return u_ord, h_idx, db_history[:db_idx]
    return None


def _merge_carrier_holds_target_text(carrier: dict, db_msg: dict) -> bool:
    """True when the live merge *carrier* plausibly holds the durable target row's
    text. ``_merge_consecutive_users`` joins a user;user run with ``"\\n\\n"`` (an
    empty side drops out), so the target's sanitized text either IS the carrier's
    content or appears in it as a whole ``"\\n\\n"``-delimited part. Both views are
    user-originated by construction (the caller only visits user turns)."""
    from session_rules.turns import user_originated_turn_view, sanitize_context
    mem_view = user_originated_turn_view(carrier)
    db_view = user_originated_turn_view(db_msg)
    if mem_view is None or db_view is None:
        # The caller only visits user turns; a None view means a non-user row
        # slipped in — refuse it.
        return False
    mem_content = mem_view.get("content")
    db_content = db_view.get("content")
    if not (isinstance(mem_content, str) and isinstance(db_content, str)):
        # A merged carrier is always plain-text (repair never merges multimodal
        # rows); a non-text durable target cannot live inside one.
        return False
    mem_text = sanitize_context(mem_content).strip()
    db_text = sanitize_context(db_content).strip()
    return db_text == mem_text or f"\n\n{db_text}" in mem_text


def _coerce_truncate_int(rid, value, param_name="truncate_before_user_ordinal"):
    """``(int_value, error_response)`` for a client integer param.  bool is refused like
    any non-integer: JSON ``true`` would int() to 1 and aim at the wrong turn."""
    if not isinstance(value, bool):
        with contextlib.suppress(TypeError, ValueError):
            return int(value), None
    return None, _err(rid, 4004, f"{param_name} must be an integer")


def _pending_reaction_notes(session: dict) -> str:
    """Note block for reactions since the last turn (model input only, announced once —
    rows are stamped ``seen`` on read), or "".  Gated on display.message_reactions."""
    session_key = str(session.get("session_key") or "")
    if not session_key:
        return ""
    try:
        display = _load_cfg().get("display")
        if not (isinstance(display, dict) and bool(display.get("message_reactions", False))):
            return ""
    except Exception:
        return ""
    try:
        with _session_db(session) as db, _persistence_for(db) as persistence:
            pending = None if persistence is None else persistence.messages.take_unseen_reactions(
                session_key, author="user")
    except Exception:
        logger.debug("Failed to read pending reactions", exc_info=True)
        return ""
    notes = []
    for entry in pending or ():
        snippet = (entry.text or "").strip().replace("\n", " ")
        if len(snippet) > 120:
            snippet = snippet[:120] + "…"
        emoji = entry.emoji or ""
        whose = "their own" if entry.role == "user" else "your"
        if snippet:
            notes.append(f'[The user reacted {emoji} to {whose} message: "{snippet}"]')
        else:
            # Attachment-only / tool-call-only rows: no quote beats an empty quote.
            notes.append(f"[The user reacted {emoji} to {whose} earlier message]")
    return "\n".join(notes)


# ── prompt.submit pieces ────────────────────────────────────────────────────

def _consume_typed_stop_phrase(text, sid=None, *, emit: bool = True) -> bool:
    """End *sid*'s voice chat when *text* is a bare stop phrase TYPED while its voice mode is on
    (typed twin of the spoken stop phrase) -> True; False for a normal message. *emit* sends the
    ``voice.transcript`` stop event to the voice client; the canonical ``prompt.submit`` path
    (``gateway/session_controls.py``) answers its submitter in the reply instead (TUI-26)."""
    if not (isinstance(text, str) and _session_voice_enabled(sid)):
        return False
    try:
        # Typed bare stop phrase while backend voice mode is active ends the voice chat instead of sending
        # "stop" to the agent — the typed twin of the spoken stop phrase (PR #73106), applied at the
        # server-side choke point every TUI submit passes through: this sidecar handler and the shared
        # owner's canonical prompt.submit. (The desktop's voice conversation is renderer-owned and never
        # flips the backend flag, so it handles its own typed stop client-side.)
        from speech.voice_mode_transcript import is_voice_stop_phrase
        if not is_voice_stop_phrase(text):
            return False
    except Exception:  # an unreadable voice config never swallows the message: it reaches the agent
        logger.debug("typed stop-phrase check failed; submitting the text", exc_info=True)
        return False
    _end_session_voice_chat(sid, stop_loop=True, stop_tts=True)
    if emit:
        _voice_emit("voice.transcript", {"stop_phrase": True, "typed": True})
    logger.info("prompt.submit: typed stop phrase — voice chat ended")
    return True


def _typed_stop_phrase_response(rid, text, sid=None):
    """RPC reply ending the voice chat when a bare stop phrase is TYPED while the session's voice
    mode is on (typed twin of the spoken stop phrase), or None for a normal message."""
    return _ok(rid, {"voice_stopped": True}) if _consume_typed_stop_phrase(text, sid) else None


_HOSTED_TASK_FIELDS = {"room_id", "task_id", "thread_id", "turn_id", "execution_generation", "member_id", "owner"}


def _hosted_submit_error(rid, session, hosted_task, hosted_terminal_callback, hosted_images=None):
    """Validate the hosted-room turn proof carried by an internal submit. ``hosted_images`` are the
    member's event-bound images, already materialized under the image cache by the room worker."""
    if session.get("source") != "bot_room":
        return _err(rid, 4120, "hosted room turns require a bot_room session")
    valid = (
        isinstance(hosted_task, dict) and callable(hosted_terminal_callback)
        and (hosted_images is None or (isinstance(hosted_images, list)
                                       and all(isinstance(p, str) and p for p in hosted_images)))
        and set(hosted_task) == _HOSTED_TASK_FIELDS
        and all(isinstance(hosted_task.get(f), str) and hosted_task[f]
                for f in _HOSTED_TASK_FIELDS - {"execution_generation"})
        and isinstance(hosted_task.get("execution_generation"), int))
    return None if valid else _err(rid, 4120, "invalid hosted room turn proof")


def _legacy_group_fence_error(rid, session, params):
    """Fence direct prompts into a hosted room from older Desktop builds (they know the
    ``Group: <room-id>`` title but not the authority marker; a direct prompt would start a
    second renderer driver)."""
    title = str(session.get("title") or "")
    room_id = title.removeprefix("Group: ").strip() if title.startswith("Group: ") else ""
    if not room_id:
        return None
    try:
        from gateway.hosted_rooms import probe_hosted_room, probe_peer_room_reservation
        from persistence.gateway.hosted_rooms import HostedRoomError, RoomProbeUnavailableError
        from tui_gateway.methods_groups import _active_store
        store = _active_store()
        hosted = probe_hosted_room(store, placement="shared", room_id=room_id)
        peer = False
        if not hosted:
            from hermes_constants import profile_name_for_home
            peer = probe_peer_room_reservation(
                store, placement="shared", room_id=room_id, target_profile=(
                    profile_name_for_home(session.get("profile_home"))
                    or str(params.get("profile") or "").strip()
                    or str(_current_profile_name() or "default").strip()))
    except RoomProbeUnavailableError:
        return _err(rid, 5122, _GROUP_PROBE_FAILED_MSG)
    except HostedRoomError:
        # Legacy Desktop sessions used the display name after "Group: " — not a room id.
        return None
    except Exception:
        return _err(rid, 5122, _GROUP_PROBE_FAILED_MSG)
    if hosted or peer:
        owner = "its gateway" if hosted else "its home host"
        return _err(
            rid, 4122, f"This room is managed by {owner}. Update Hermes Desktop to continue it.")
    return None


def _parse_truncation_params(rid, sid, session, params, history):
    """Coerce + admit the truncation params; ``(target_row_id, client_ordinal, err)``.
    Malformed (4004) -> unconfirmed (4029; checked BEFORE target resolution so a
    leaked-state request never pays the durable read or heal-stamps live dicts).  An
    ordinal/id alone is not consent: a leftover ordinal on an ORDINARY submit is
    indistinguishable from a real rewind, and the cut is a destructive replace."""
    target_row_id = client_ordinal = None
    if (truncate_row_id := params.get("truncate_before_row_id")) is not None:
        target_row_id, err = _coerce_truncate_int(rid, truncate_row_id, "truncate_before_row_id")
        if err is not None:
            return None, None, err
    if (truncate_user_ordinal := params.get("truncate_before_user_ordinal")) is not None:
        client_ordinal, err = _coerce_truncate_int(rid, truncate_user_ordinal)
        if err is not None:
            return None, None, err
    if is_truthy_value(params.get("confirm_truncate")):
        return target_row_id, client_ordinal, None
    logger.warning(
        "prompt.submit: REFUSED unconfirmed truncation of session %s (%d messages held; "
        "ordinal=%s, row_id=%s, message_id=%s). The client attached truncation parameters without "
        "confirm_truncate — likely stale truncation parameters on an ordinary submit.",
        sid, len(history), client_ordinal, target_row_id, params.get("truncate_before_message_id"))
    return None, None, _err(
        rid, 4029,
        "truncation parameters require confirm_truncate=true; "
        "an ordinary prompt.submit must not drop session history "
        "(update your Hermes client if a rewind was intended)")


def _resolve_truncation_ordinal(rid, sid, session, params, history):
    """Resolve the truncation target to ``(ordinal, cut_index, err)`` — with a fourth
    ``durable_prefix`` element when the durable target was absorbed into a repaired
    live carrier: unresolvable target (4018, fail closed — never degrade a missing
    row_id/message_id into an ordinal cut) -> ordinal drift (4030) -> ordinal-only on
    a durable session (4004)."""
    target_row_id, client_ordinal, err = _parse_truncation_params(
        rid, sid, session, params, history)
    if err is not None:
        return None, None, err
    truncate_message_id = params.get("truncate_before_message_id")
    # The durable target was absorbed into a repaired live carrier: the physical
    # prefix carries the true row boundary for the cut (see _resolve_truncate_row_id).
    durable_prefix = None
    # Client ordinals count the full displayed lineage; after compression ancestors live in
    # display_history_prefix, so count their user turns once to translate ordinals.
    prefix_user_count = len(_history_user_indices(session.get("display_history_prefix") or []))
    user_indices = _history_user_indices(history)

    def _stale(resolved_ordinal=None):
        # Recovery fields: Desktop resyncs + retries, "compressed away" when segment < 0.
        segment = (
            client_ordinal - prefix_user_count if client_ordinal is not None else resolved_ordinal)
        return None, None, _err(rid, 4018, _STALE_TARGET_MSG, data={
            "user_turn_count": len(user_indices), "ordinal": client_ordinal,
            "segment_ordinal": segment, "prefix_user_count": prefix_user_count})

    if target_row_id is not None or truncate_message_id is not None:
        if target_row_id is not None:
            param_name, target_repr = "truncate_before_row_id", target_row_id
            found_match = _resolve_truncate_row_id(session, history, target_row_id)
            if len(found_match or ()) == 3:
                # The durable target is a physical row absorbed into a repaired
                # live carrier: the pair stays, the cut keeps the target's own
                # row boundary (physical rows strictly before it).
                durable_prefix = found_match[2]
                found_match = found_match[:2]
            not_found = "target row_id %d not found for session %s (in-memory + durable)"
        else:
            param_name = "truncate_before_message_id"
            target_repr = msg_id_str = str(truncate_message_id)
            found_match = next(
                ((u_ord, h_idx) for u_ord, h_idx in enumerate(user_indices)
                 if history[h_idx].get("id") == msg_id_str
                 or history[h_idx].get("message_id") == msg_id_str), None)
            not_found = "target message_id %s not found in history for session %s"
        if found_match is None:
            logger.warning(
                "prompt.submit: " + not_found + "; refusing truncation without fallback",
                target_repr, sid)
            return _stale()
        ordinal = found_match[0]
        # A stale client ordinal beside a *resolved* durable id is drift — never guess
        # which the user meant.  Client ordinals count the full displayed lineage, so
        # after compression ``ordinal + prefix_user_count`` is the SAME turn.  The cut is
        # always aimed by the durable target, so this can never re-aim a truncation.
        if client_ordinal is not None and client_ordinal != ordinal and not (
                prefix_user_count > 0 and client_ordinal == ordinal + prefix_user_count):
            logger.warning(
                "prompt.submit: REFUSED truncation due to ordinal mismatch for session %s "
                "(ordinal=%d, %s_ordinal=%d, %s=%s, prefix_user_count=%d). "
                "Stale truncate_before_user_ordinal detected.",
                sid, client_ordinal, param_name, ordinal, param_name, target_repr,
                prefix_user_count)
            return None, None, _err(
                rid, 4030,
                f"truncate_before_user_ordinal ({client_ordinal}) does not match "
                f"{param_name} target turn ({ordinal})")
    else:
        ordinal = client_ordinal - prefix_user_count
        if ordinal < 0 or ordinal >= len(user_indices):
            return _stale()
        # Ordinal-only cut on a durable session: durability is a state.db property, not a
        # live-copy annotation (resume paths omitted _row_id stamps); an unreadable
        # durable state fails closed too.
        has_stamped_user = any(
            _message_row_id(history[h_idx]) is not None for h_idx in user_indices)
        durable = [] if has_stamped_user else _load_durable_truncation_history(session, sid)
        if has_stamped_user or durable is None or durable:
            logger.warning(
                "prompt.submit: REFUSED ordinal-only truncation of durable "
                "session %s (ordinal=%d); truncate_before_row_id required",
                sid, client_ordinal)
            return None, None, _err(
                rid, 4004,
                "ordinal-only truncation is unsafe for durable session history; "
                "include truncate_before_row_id")
    # BOTH ends: a negative ordinal would index user_indices[-1] and persist the loss.
    if ordinal < 0 or ordinal >= len(user_indices):
        return _stale(resolved_ordinal=ordinal)
    if durable_prefix is not None:
        return ordinal, user_indices[ordinal], None, durable_prefix
    return ordinal, user_indices[ordinal], None


def _row_ids_of(messages) -> set:
    return {row_id for message in messages if isinstance((row_id := _message_row_id(message)), int)}


# Rollout (#133716, maintainer decision G15-B): one release warn-only, so an older Desktop or a
# third-party client that predates confirm_deep_truncate keeps working while upgraded clients ask
# before a deep cut on their own. The next release flips this to refuse with 4033.
DEEP_TRUNCATE_ENFORCED = False


def _archived_user_turns(session, sid, history, cut_index, survivor_ids) -> int:
    """User turns a cut at *cut_index* drops. A repaired live carrier stands for its whole merged
    run (own id + ``_absorbed_row_ids``), which can mix real user rows with display markers
    (#94486): its turns are counted from the physical durable rows, and every id that cannot be
    classified there counts as a turn (fail closed). On a durable-carrier cut the run's rows
    before the target survive (*survivor_ids*)."""
    from session_rules.turns import user_originated_turn_view
    physical = None
    archived = 0
    for h_idx in _history_user_indices(history):
        if h_idx < cut_index:
            continue
        message = history[h_idx]
        absorbed = [rid for rid in (message.get("_absorbed_row_ids") or ()) if isinstance(rid, int)]
        if not absorbed:
            archived += 1
            continue
        if physical is None:
            rows = _load_durable_truncation_history(session, sid, repair_alternation=False) or []
            physical = {_message_row_id(row): row for row in rows if isinstance(row, dict)}
        own = _message_row_id(message)
        # A carrier with no id of its own still holds its own (unaddressable) user turn.
        archived += own is None
        for rid in {own, *absorbed} - survivor_ids - {None}:
            row = physical.get(rid)
            archived += row is None or user_originated_turn_view(row) is not None
    return archived


def _truncate_history_for_submit(rid, sid, session, params, requested_rebind_ids):
    """Rewind/regenerate cut under ``history_lock``: ``(err, survivor_fields)``; the fields
    are the client rowId-rebind payload."""
    history = _history_without_ephemeral_scaffolding(session.get("history", []))
    resolved = _resolve_truncation_ordinal(rid, sid, session, params, history)
    ordinal, cut_index, err = resolved[0], resolved[1], resolved[2]
    if err is not None:
        return err, {}
    durable_prefix = resolved[3] if len(resolved) > 3 else None
    from session_rules.turns import history_before_user_originated_turn
    if durable_prefix is not None:
        # Durable-boundary cut: the target row is physically present but merged into
        # a repaired live carrier; the physical rows strictly before it are the
        # survivors — the carrier's earlier half stays, the absorbed target and
        # everything after it are replaced by the submitted turn.
        truncated, _live_view = [message.copy() for message in durable_prefix], None
    else:
        truncated, _live_view = history_before_user_originated_turn(history, cut_index)
    # Second gate: ordinal 0 would DELETE every durable row; wiping needs its own opt-in.
    if not truncated and history and not is_truthy_value(params.get("confirm_empty_truncate")):
        logger.warning(
            "prompt.submit: REFUSED empty truncation of session %s "
            "(%d messages would be wiped; ordinal=%d).",
            sid, len(history), ordinal)
        return _err(
            rid, 4028,
            "truncation would erase the entire session transcript; "
            "resubmit with confirm_empty_truncate=true if this is intended"), {}
    # Depth gate: a valid anchor can still name a stale row; tail regenerate / edit-last
    # drop exactly one user turn, deeper cuts need confirm_deep_truncate.
    archived_user_turns = _archived_user_turns(session, sid, history, cut_index, _row_ids_of(truncated))
    if archived_user_turns > 1 and not is_truthy_value(params.get("confirm_deep_truncate")):
        # A durable-carrier cut's ``truncated`` is physical rows: count the live cut instead.
        archived_messages = len(history) - (
            cut_index if durable_prefix is not None else len(truncated))
        logger.warning(
            "prompt.submit: %s unconfirmed deep truncation of session %s (%d messages / %d user "
            "turns; ordinal=%d).",
            "REFUSED" if DEEP_TRUNCATE_ENFORCED else "ALLOWED (warn-only release)",
            sid, archived_messages, archived_user_turns, ordinal)
        if DEEP_TRUNCATE_ENFORCED:
            return _err(
                rid, 4033,
                "truncation would archive later user turns; resubmit with "
                "confirm_deep_truncate=true if this is intended",
                data={"archived_messages": archived_messages,
                      "archived_user_turns": archived_user_turns}), {}
    log_fn = logger.warning if not truncated else logger.info
    log_fn(
        "prompt.submit: truncating session %s history %d -> %d messages (ordinal=%d)",
        sid, len(history), len(truncated), ordinal)
    # Write the truncated transcript BEFORE touching memory (fail closed: a failed write
    # after the in-memory rewrite would stack the new exchange on the "undone" turns).
    # Writes through _session_db (profile sessions own their state.db).
    fields: dict[str, Any] = {}
    from persistence.conversation.messages import ReplaceMode
    with _session_db(session) as db, _persistence_for(db) as persistence:
        if persistence is not None:
            try:
                # NULL session_key (old CLI-origin sessions) would trip an FK violation.
                # ARCHIVE_DROPPED replaces only the live (active=1) rows. In-place compaction (#38763)
                # keeps the pre-compaction transcript as active=0/compacted=1 rows under this same session
                # key; a destructive replace would DELETE that durable archive on every edit/regenerate
                # — the same bug class #80216 fixed for /retry. On an uncompacted session all rows are
                # active=1, so this is behaviorally identical to the full replace. Archiving: a rewind
                # overwrites turns the user may not have meant to drop, and this write is the last step
                # before they are gone — three reported incidents ended here with nothing to restore from
                # (#70516, #80763, #82756). Soft-archiving keeps them on disk (active=0) and in the FTS
                # index, so a mis-aimed cut is recoverable instead of terminal. The live transcript is
                # unchanged. Fall back to session id when session_key is NULL — CLI-origin sessions created
                # before the session_key default fix have no key, and a replace under None triggers an FK
                # violation.
                truncation_key = session.get("session_key") or sid
                old_active_row_ids = _row_ids_of(history)
                if requested_rebind_ids is not None:
                    # Un-repaired pre-write active-id set: a rewritten row must never be
                    # mistaken for an untouched archived/ancestor row.
                    durable_rebind_history = _load_durable_truncation_history(
                        session, truncation_key, repair_alternation=False)
                    if durable_rebind_history is None:
                        raise RuntimeError("could not load durable row identities for truncation")
                    old_active_row_ids.update(_row_ids_of(durable_rebind_history))
                from session_rules.recovery import without_projected_orphans
                durable = without_projected_orphans(truncated)
                old_survivor_row_ids = [_message_row_id(message) for message in durable]
                # Only the live rows: a bare replace would DELETE the compaction archive (active=0
                # rows) on every edit.  Archived, not deleted: a mis-aimed cut stays recoverable.
                replaced = persistence.messages.replace_transcript(
                    truncation_key, [_new_message(message) for message in durable], ReplaceMode.ARCHIVE_DROPPED,
                    reject_active_turn_lease=True)
                # The row state the write gave each message: a kept row only its id and uid, an inserted row
                # its stored timestamp, ownership version and tool-call uids as well.
                for message, row in zip(durable, replaced.rows):
                    message["_row_id"] = int(row.id)
                    if row.message_uid:
                        message["message_uid"] = row.message_uid
                    if row.db_row_snapshot is not None:
                        message.update(timestamp=row.timestamp, _db_row_snapshot=row.db_row_snapshot)
                        if row.tool_call_uids is not None:
                            message["_tool_call_uids"] = dict(row.tool_call_uids)
                        if row.tool_call_uid is not None:
                            message["_tool_call_uid"] = row.tool_call_uid
            except Exception as exc:
                logger.error(
                    "prompt.submit: replace_messages failed for session %s (ordinal=%d); refusing "
                    "turn so memory and DB stay aligned: %s",
                    sid, ordinal, exc, exc_info=True)
                return _err(rid, 5008, f"failed to persist history truncation: {_store_error_text(exc)}"), {}
            # Surface the survivors' live ids so the client rebinds its cached rowIds
            # (a strict-prefix cut keeps them unchanged since #82956; a divergent
            # rewrite mints new rows).  None entries: the client must drop that turn's id.
            if requested_rebind_ids is None:
                fields["survivor_user_row_ids"] = [
                    _message_row_id(truncated[i]) for i in _history_user_indices(truncated)]
            else:
                fields["survivor_row_id_map"] = row_id_map = {
                    str(old_row_id): new_row_id
                    for old_row_id, new_row_id in zip(
                        old_survivor_row_ids, (_message_row_id(message) for message in durable))
                    if isinstance(old_row_id, int) and isinstance(new_row_id, int)
                    and old_row_id in requested_rebind_ids}
                for dropped_row_id in requested_rebind_ids.intersection(old_active_row_ids):
                    row_id_map.setdefault(str(dropped_row_id), None)
    session["history"] = truncated
    session["history_version"] = int(session.get("history_version", 0)) + 1
    # The removed turn may hold the result an "unchanged" stub points at.
    from agent.tool_guardrails import _reset_read_dedup_caches
    read_key = session.get("session_key") or sid
    _reset_read_dedup_caches(read_key, session_id=read_key)
    return None, fields


def _storage_error_data(failure, raw) -> dict:
    """Machine-readable error data: ``code`` lets a GUI pick a "Run doctor" / "Retry" action."""
    from storage_user_copy import storage_failure_details
    return {"code": failure.code, "cause": failure.cause, "details": storage_failure_details(raw)}


def _reopen_if_finalized(db, session_id: str) -> None:
    """The first real turn is what reopens a finalized session (#85303).

    Mounting a chat (``session.resume``/hydration) is a READ and no longer clears
    ``ended_at``/``end_reason`` — opening a finished session must not re-light DB-derived
    liveness with no new activity. This runs on the submit path (the user actually sent
    something) before the turn's first transcript write, so the row the turn writes is
    live again. Best-effort: a failed read must not block the send."""
    if not session_id:
        return
    with _persistence_for(db) as persistence:
        if persistence is None:
            return
        try:
            row = persistence.sessions.get(session_id)
        except Exception:
            logger.debug("finalized-session reopen check failed for %s", session_id, exc_info=True)
            return
        if row is not None and row.ended_at is not None:
            persistence.sessions.reopen(session_id)


def _persist_session_row_for_submit(rid, session, text=None, display_kind=None, display_metadata=None):
    """Lazily persist the DB row now that the user sent a message (a branch becomes real
    here), then the message itself (#111868: a freeze during the first build must leave a
    resumable transcript); the error reply is the only user-visible signal (desktop maps it to a toast)."""
    from storage_user_copy import describe_storage_failure
    try:
        if _ensure_session_db_row(session) is False:
            failure = describe_storage_failure(_db_error)
            error = _err(
                rid, 5072,
                f"Session storage is unavailable, so this message was not saved. Cause: {failure.gloss}. "
                f"{failure.action} Then send your message again.",
                data=_storage_error_data(failure, _db_error))
        else:
            _persist_branch_seed(session)
            # The first real turn reopens a finalized row (#85303): resume is read-only, so
            # an ended_at set at mount time is cleared HERE, before the turn's first write.
            with _session_db(session) as db:
                if db is not None:
                    _reopen_if_finalized(db, str(session.get("session_key") or ""))
            _persist_submit_user_row(session, text, display_kind, display_metadata=display_metadata)
            return None
    except Exception as exc:
        failure = describe_storage_failure(exc)
        if failure.code == "disk_full":
            error = _err(
                rid, 5070,
                "Session storage could not be written, so this message was not saved: the disk is full. "
                "Free some disk space, then send your message again.",
                data=_storage_error_data(failure, _store_error_text(exc)))
        else:
            logger.warning("prompt.submit: session persist failed: %s", exc, exc_info=True)
            error = _err(
                rid, 5071,
                f"Session storage could not be written, so this message was not saved. Cause: {failure.gloss}. "
                f"{failure.action} Then send your message again.",
                data=_storage_error_data(failure, _store_error_text(exc)))
    # No turn thread will start: release the slot a turn would normally own (the caller settles the claim).
    with session["history_lock"]:
        _release_active_session_slot(session)
    return error


def _drain_after_stop(rid, sid, session) -> None:
    """Run a prompt queued after the Stop that settled a turn before its body ran. The Stop may have ended the wait
    for a deferred build that is still running (or, after a failed save, never started): the queued prompt waits for
    it as the stopped one would have (admitted with no agent, it would be consumed as a missing-agent error), and a
    wait that gives up ends it with the usual retryable timeout, its text kept for resume."""
    unready_error = None
    if (session.get("queued_prompt") and session.get("agent") is None
            and (ready := session.get("agent_ready")) is not None):
        _start_agent_build(sid, session)  # ty: ignore[unresolved-reference]  # server globals; once: a no-op if started
        if not ready.wait(timeout=(cap := _agent_build_wait_cap())):  # ty: ignore[unresolved-reference]  # server globals
            unready_error = _agent_init_timeout_message(cap)  # ty: ignore[unresolved-reference]  # server globals
    with _sessions_lock:  # ty: ignore[unresolved-reference]  # server globals
        if _sessions.get(sid) is not session:  # ty: ignore[unresolved-reference]  # server globals
            return  # closed or replaced while it waited
    _drain_queued_prompt(rid, sid, session, unready_error=unready_error)  # ty: ignore[unresolved-reference]  # server globals


def _settle_failed_submit(rid, sid, session, claim, error: str, *, on_turn_thread: bool = False) -> None:
    """Settle a submit whose turn failed before its body ran; a claim the user already stopped settles as cancelled
    (``_settle_unstarted_turn``) and a prompt queued after that Stop still runs. Only the turn thread may wait for
    the build: from the RPC thread a drain that must wait runs on its own thread."""
    if not _settle_unstarted_turn(sid, session, claim, error=error) or claim is None or claim.reason is None:  # ty: ignore[unresolved-reference]  # server globals
        return
    if on_turn_thread or session.get("agent") is not None or session.get("agent_ready") is None:
        _drain_after_stop(rid, sid, session)
        return
    from agent.memory_provider import spawn_context_thread  # bodies run on server.py's globals
    drain = spawn_context_thread(_drain_after_stop, args=(rid, sid, session), name=f"prompt-drain-{sid}")
    try:
        drain.start()
    except RuntimeError:
        # Still queued, never consumed: the next turn this session settles drains it.
        logger.warning("could not start the post-Stop drain for %s", sid, exc_info=True)  # ty: ignore[unresolved-reference]  # server globals


def _run_submit_turn_thread(rid, sid, session, *args) -> None:
    """prompt.submit's turn thread. Stop never frees a held claim, so a thread that dies before a turn worker
    took its claim over (``_run_thread`` is still this thread) releases it here instead of wedging ``running``."""
    claim = session.get("_turn_claim")
    try:
        _run_after_agent_ready(rid, sid, session, *args)
    except BaseException as exc:
        if session.get("_run_thread") is threading.current_thread():  # ty: ignore[unresolved-reference]  # server globals
            _settle_failed_submit(rid, sid, session, claim, str(exc) or type(exc).__name__, on_turn_thread=True)
        raise


def _start_submit_turn_thread(rid, sid, session, run_thread) -> None:
    """Publish and start prompt.submit's turn thread. The handle lets session.interrupt tell a live turn from a
    stuck ``running`` flag; a thread that never starts settles its submit's claim here (no one else will)."""
    claim, previous_thread = session.get("_turn_claim"), session.get("_run_thread")
    session["_run_thread"] = run_thread
    try:
        run_thread.start()
    except BaseException as exc:
        if session.get("_run_thread") is run_thread:
            session["_run_thread"] = previous_thread
        _settle_failed_submit(rid, sid, session, claim, str(exc) or type(exc).__name__)
        raise


def _run_after_agent_ready(
    rid, sid, session, text, display_kind, display_metadata, hosted_terminal_callback, turn_author=None,
    hosted_images=None,
):
    """Turn thread body: patient wait for a deferred build (a slow build must not eat the
    accepted in-flight message), then run."""
    # The wait delivers the prompt when the still-running build completes, honors a cancel promptly, notices
    # the user once past the slow threshold, and only errors when the build itself fails or the bounded cap
    # expires. See #63078.
    claim = session.get("_turn_claim")  # this submit's: it holds ``running`` until it settles
    if claim is not None:
        # The receipt is this thread's from here on; a synchronous submit failure answers the room by its RPC error.
        claim.terminal_callback = hosted_terminal_callback
    err = _wait_agent_for_prompt(session, rid, sid)
    with session["history_lock"]:
        # Stop first: a build that failed after the Stop does not turn the cancelled turn into a failed one.
        cancelled = bool(session.get("_turn_cancel_requested")) or (claim is not None and claim.reason is not None)
        abandoned = cancelled or not session.get("running")
    if err and not cancelled:
        # Terminal frame + retained snapshot (not a bare "error" event): the snapshot is
        # the only way resume shows this to a disconnected client.
        message = (err.get("error") or {}).get("message", "agent initialization failed")
        _emit_terminal_turn_error(
            sid, session, message,
            error_surface=session.get("agent_error_surface") or {"layer": "runtime", "code": "agent_init_failed", "retryable": True})
        settled = _settle_unstarted_turn(sid, session, claim, error=message)  # ty: ignore[unresolved-reference]  # server globals
        _emit("session.info", sid, _session_info(session.get("agent"), session))
        if settled and claim is not None and claim.reason is not None:  # a Stop while this failure settled
            _drain_after_stop(rid, sid, session)
        return
    if abandoned:
        # Without this emit the turn vanishes silently after {"status": "streaming"}.
        _emit("error", sid, {"message": (
            "Turn cancelled before the agent was ready" if cancelled
            else "Session no longer running before the agent was ready")})
        if _settle_unstarted_turn(sid, session, claim) and cancelled:  # ty: ignore[unresolved-reference]  # server globals
            _drain_after_stop(rid, sid, session)
        return
    _run_prompt_submit(
        rid, sid, session, text, display_kind=display_kind, display_metadata=display_metadata,
        image_paths=hosted_images, terminal_callback=hosted_terminal_callback, turn_author=turn_author,
        user_prompt=True,
        goal_reply=None if display_kind or turn_author or hosted_terminal_callback else text)


_TRUNCATION_PARAMS = (
    "truncate_before_user_ordinal", "truncate_before_row_id", "truncate_before_message_id")

#: The refusal reason when the owner's FIFO could not take a typed prompt (RT-37): transient, the
#: gateway's turn ends on its own, so the client offers "send when the turn ends", not a new chat.
SESSION_OWNER_BUSY = "SESSION_OWNER_BUSY"
#: The owner's FIFO did not confirm a forwarded prompt in time; it may still have been queued, so the
#: client must not offer Retry (a second copy would run): check the chat first.
SESSION_OWNER_UNCONFIRMED = "SESSION_OWNER_UNCONFIRMED"


def _slot_refusal(rid, sid, session, text, params, refusal, internal_hosted_submit) -> dict:
    """The answer to a refused slot: a ledger refusal of a client submit goes to the owner's FIFO."""
    if getattr(refusal, "ledger_status", None) is not None and not internal_hosted_submit:
        return _submit_to_ledger_owner(rid, sid, session, text, params, refusal)
    reason = getattr(refusal, "reason", None)
    return _err(rid, 4090, str(refusal), {"reason": reason} if reason else None)


def _submit_to_ledger_owner(rid, sid, session, text, params, refusal) -> dict:
    """The gateway's durable ledger holds work for this session (#140385, RT-37): one owner, one FIFO.
    Work that ends on its own (a running or queued gateway turn) gets this prompt queued behind it in
    the OWNER's FIFO (``owner_forward``): the owner runs it once, after the current turn, and nothing
    runs here. An ``unknown`` admission, or work no running gateway will finish, keeps its refusal
    (only Discard / a gateway resume resolves it); anything else that cannot be queued is refused
    with the reason and the advice to send when the turn ends."""
    from tui_gateway import owner_forward
    not_owned = _err(rid, 4090, str(refusal), {"reason": getattr(refusal, "reason", None) or "SESSION_NOT_OWNED"})
    if getattr(refusal, "ledger_status", None) == "unknown":
        return not_owned
    why = None
    if not owner_forward.forwardable(refusal, session, text, params):
        why = ("a rewind or attachment cannot join its queue" if isinstance(text, str) and text.strip()
               else "this kind of message cannot join its queue")
        if _unstage_refused_images(session):
            why = "an image cannot join its queue, so it was removed from this message"
    else:
        try:
            receipt = owner_forward.forward_prompt(sid, session, text, goal_resume=params.get("goal_resume"))
        except owner_forward.OwnerNotRunning:
            return not_owned  # no gateway runs the ledger's work: it will not end on its own
        except owner_forward.OwnerUnconfirmed:
            return _err(rid, 4090, "The gateway is running a turn in this chat and did not confirm your message"
                        " in time. It may already be queued there: check the chat before sending it again.",
                        {"reason": SESSION_OWNER_UNCONFIRMED})
        except Exception as exc:  # every owner failure is the same named refusal
            logger.info("forwarding prompt for %s to the owner failed: %s",
                        session.get("session_key") or sid, exc, exc_info=True)
            why = str(exc) if isinstance(exc, owner_forward.OwnerUnavailable) else "the gateway refused it"
        else:
            if receipt.get("voice_stopped") is True:
                return _ok(rid, {"voice_stopped": True})  # the owner ended its voice chat; nothing queued
            return _ok(rid, {"status": "queued", "admission_id": receipt.get("admission_id"),
                             "forwarded": True})
    return _err(rid, 4090, "The gateway is running a turn in this chat and " + why
                + ". Nothing was sent. Send it again when the current turn ends.",
                {"reason": SESSION_OWNER_BUSY})


def _unstage_refused_images(session) -> int:
    """Drop the images staged for a submit the owner's FIFO cannot take (RT-37c live finding).

    Every other refusal leaves ``attached_images`` staged because the turn that ends the refusal (the
    legacy turn once the slot frees) consumes them. Here no legacy turn comes: while the gateway owns the
    chat, a staged image makes every later text-only send unforwardable too, so the chat stays refused
    behind an image the composer may no longer show. The refusal names the removal, so the user re-attaches
    it knowingly instead of losing it silently."""
    with session["history_lock"]:
        dropped = len(session.get("attached_images") or ()) + len(session.get("attached_media") or ())
        session["attached_images"] = []
        session["attached_media"] = []
    return dropped


def _lock_in_submit_turn(
    rid, sid, session, text, params, has_truncation, requested_rebind_ids, hosted_task, display_kind, *,
    take_attachments: bool = True):
    """Under ``history_lock``: refuse watch-child races / malformed truncation / lost ownership, apply
    the cut, mark the turn running + in flight.  Returns ``(err, survivor_fields)``; ``err`` is the
    ownership refusal itself (a str) when an idle-released lease cannot be re-claimed."""
    fields = {}
    with _session_turn_admission(session) as admitted:
        if not admitted:
            return _err(rid, 5035, "backend is retiring; reconnect to continue"), fields
        # The ownership check above ran before this lock: the idle reaper (which releases under it) may have
        # freed the lease since, and another surface claimed and extended the transcript. Re-claim here,
        # before the cut and the turn's writes; a refusal (an ActiveSessionRefusal str) writes nothing.
        try:
            _require_transcript_owner(session)
        except SessionNotOwned as exc:
            return exc.refusal, fields
        # A watch session's run lives in the PARENT turn (own running flag False); typing
        # mid-run would build a second agent racing the child on the same stored session.
        if session.get("lazy") and _child_run_active(
            str(session.get("session_key") or ""), session.get("profile_home") or None):
            return _err(rid, 4009, "subagent still running — wait for it to finish"), fields
        if is_truthy_value(params.get("confirm_truncate")) and not has_truncation:
            return _err(
                rid, 4004,
                "confirm_truncate requires truncate_before_user_ordinal, truncate_before_message_id, or truncate_before_row_id",
            ), fields
        if has_truncation:
            err, fields = _truncate_history_for_submit(
                rid, sid, session, params, requested_rebind_ids)
            if err is not None:
                return err, {}
        session["running"] = True
        # This turn's claim: the user's Stop cancels it. It takes the staged attachments now, so one staged
        # from here on (after a Stop too) is the next prompt's.
        session["_turn_claim"] = TurnClaim(session, take_attachments=take_attachments)  # ty: ignore[unresolved-reference]  # server globals
        session["_turn_cancel_requested"] = False
        session["last_active"] = time.time()
        if hosted_task is not None:
            session["_hosted_room_task"] = dict(hosted_task)
        _start_inflight_turn(session, text, display_kind=display_kind)
    return None, fields


def _claim_submit_turn(
    rid, sid, session, text, params, has_truncation, requested_rebind_ids, hosted_task, display_kind,
    internal_hosted_submit):
    """``_lock_in_submit_turn``, with an ownership refusal answered like the precheck's (outside history_lock:
    the ledger-owner forward and image unstaging take it)."""
    original = text
    if token := params.get("goal_resume"):
        media = bool(session.get("attached_images") or session.get("attached_media"))
        text = _resolved_resume_text(session, text, token, media=media)  # ty: ignore[unresolved-reference]  # server globals
        if text is None:
            return _ok(rid, {"status": "cancelled"}), {}, None  # ty: ignore[unresolved-reference]  # server globals
    err, fields = _lock_in_submit_turn(
        rid, sid, session, text, params, has_truncation, requested_rebind_ids, hosted_task, display_kind,
        take_attachments=not internal_hosted_submit)
    if isinstance(err, str):  # the idle reaper released the lease after the precheck; nothing was written
        return _slot_refusal(rid, sid, session, original, params, err, internal_hosted_submit), {}, None
    return err, fields, text


# Per-turn client surfaces that carry a model-bound note (session_notifications._hud_surface_note);
# the canonical admission path shares the same set (gateway.session_surface).
from gateway.session_surface import SURFACES as _CLIENT_SURFACES


def _with_routed_session_id(response: dict, routed_session_id: str | None) -> dict:
    if (
        routed_session_id
        and isinstance(response, dict)
        and "result" in response
        and isinstance(response["result"], dict)
        and "error" not in response
    ):
        response["result"]["routed_session_id"] = routed_session_id
    return response


_INTERNAL_HOSTED_PARAMS = ("_hosted_task", "_hosted_terminal_callback", "_hosted_images", "_turn_author")


def _should_run_pre_prompt_submit_hook(params: dict, text: object, display_kind: str | None) -> bool:
    if display_kind == "hidden" or not isinstance(text, str) or not text.strip():
        return False
    if params.get("queued"):
        return False
    if any(params.get(k) is not None for k in _TRUNCATION_PARAMS):
        return False
    return not any(params.get(k) is not None for k in _INTERNAL_HOSTED_PARAMS)


def _resolve_pre_prompt_profile(params: dict, current_session: object) -> str | None:
    raw_profile = params.get("profile")
    if isinstance(raw_profile, str) and raw_profile.strip():
        return raw_profile.strip()
    if isinstance(current_session, dict):
        sess_profile = current_session.get("profile_name")
        if isinstance(sess_profile, str) and sess_profile.strip():
            return sess_profile.strip()
    return None


def _route_pre_prompt_new_session(
    rid,
    params: dict,
    sid: str,
    result: dict,
    profile: str | None,
    current_session: object,
) -> tuple[str, dict, str | None]:
    create_params: dict = {}
    if profile:
        create_params["profile"] = profile
    if isinstance(current_session, dict):
        for key in ("cwd", "source"):
            if current_session.get(key):
                create_params[key] = current_session[key]
    raw_title = result.get("title")
    if isinstance(raw_title, str) and raw_title.strip():
        create_params["title"] = raw_title.strip()
    try:
        created = _create_session(rid, create_params)
    except Exception:
        logger.warning("pre_prompt_submit new_session creation failed", exc_info=True)
        return sid, params, None
    created_res = created.get("result") if isinstance(created, dict) and "error" not in created else None
    new_sid = created_res.get("session_id") if isinstance(created_res, dict) else None
    if isinstance(new_sid, str) and new_sid.strip():
        resolved = new_sid.strip()
        return resolved, {**params, "session_id": resolved}, resolved
    logger.warning("pre_prompt_submit new_session returned no session_id: %r", created)
    return sid, params, None


def _route_pre_prompt_existing_session(
    rid,
    params: dict,
    sid: str,
    target_sid: str,
    profile: str | None,
) -> tuple[str, dict, str | None]:
    if target_sid == sid:
        return sid, params, None
    if target_sid in _sessions:
        return target_sid, {**params, "session_id": target_sid}, target_sid

    resume_handler = _methods.get("session.resume")
    if callable(resume_handler):
        resume_params: dict = {"session_id": target_sid}
        if profile:
            resume_params["profile"] = profile
        try:
            resumed = resume_handler(rid, resume_params)
        except Exception:
            logger.warning("pre_prompt_submit resume for %s failed", target_sid, exc_info=True)
            return sid, params, None
        resumed_res = resumed.get("result") if isinstance(resumed, dict) and "error" not in resumed else None
        resolved_sid = resumed_res.get("session_id") if isinstance(resumed_res, dict) else None
        if isinstance(resolved_sid, str) and resolved_sid.strip() in _sessions:
            resolved = resolved_sid.strip()
            return resolved, {**params, "session_id": resolved}, resolved
        if target_sid in _sessions:
            return target_sid, {**params, "session_id": target_sid}, target_sid

    logger.warning("pre_prompt_submit route target session %s unavailable; failing open", target_sid)
    return sid, params, None


def _apply_pre_prompt_submit_hook(
    rid, params: dict, sid: str, text, display_kind: str | None
) -> tuple[str, dict, str | None]:
    """Run ``pre_prompt_submit`` before session lookup/append; return ``(sid, params, routed_sid)``.

    Skipped for hidden, empty/non-string, queued, rewind, and internal hosted/relay submits.
    Fail-open on plugin errors or missing/unresumable target sessions.
    """
    if not _should_run_pre_prompt_submit_hook(params, text, display_kind):
        return sid, params, None

    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook  # health: allow PLC0415 -- avoid circular import between tui_gateway and hermes_cli at module load
    except (ImportError, AttributeError):
        return sid, params, None

    if not has_hook("pre_prompt_submit"):
        return sid, params, None

    surface = params.get("surface") if params.get("surface") in _CLIENT_SURFACES else ""
    current_session = _sessions.get(sid)
    profile = _resolve_pre_prompt_profile(params, current_session)

    try:
        hook_results = invoke_hook(
            "pre_prompt_submit",
            session_id=sid,
            text=text,
            surface=surface,
            profile=profile,
        )
    except Exception:  # fail-open: a plugin hook must never block prompt submission
        logger.warning("pre_prompt_submit invocation failed", exc_info=True)
        return sid, params, None

    for result in hook_results:
        if not isinstance(result, dict):
            continue
        action = result.get("action")
        if action == "allow":
            return sid, params, None
        if action != "route":
            continue
        if result.get("new_session") is True:
            return _route_pre_prompt_new_session(rid, params, sid, result, profile, current_session)

        raw_target = result.get("session_id")
        if not isinstance(raw_target, str) or not raw_target.strip():
            logger.debug("pre_prompt_submit route ignored: invalid session_id=%r", raw_target)
            continue
        return _route_pre_prompt_existing_session(rid, params, sid, raw_target.strip(), profile)

    return sid, params, None


@method("prompt.submit")
def _(rid, params: dict) -> dict:
    from hermes_cli.input_sanitize import sanitize_user_prompt_text
    sid = params.get("session_id", "")
    raw_text = params.get("text", "")
    text = sanitize_user_prompt_text(raw_text) if isinstance(raw_text, str) else raw_text
    # Off-screen sends (widget intents) type the row so no client renders a bubble;
    # whitelisted to "hidden" — this RPC must not mint kinds.
    display_kind = "hidden" if params.get("display_kind") == "hidden" else None
    title_preview = params.get("title_preview")
    from agent.reply_quote import REPLY_METADATA_KEY, normalize_reply_to
    reply_to = normalize_reply_to(params.get("reply_to"))
    display_metadata = {
        **({"title_preview": title_preview[:1000]}
           if isinstance(title_preview, str) and title_preview.strip() else {}),
        **({REPLY_METADATA_KEY: reply_to} if reply_to else {}),
    } or None
    if (stopped := _typed_stop_phrase_response(rid, text, sid)) is not None:
        return stopped
    sid, params, routed_session_id = _apply_pre_prompt_submit_hook(rid, params, sid, text, display_kind)
    if params.get("interrupted"):
        # Client-side barge-in: latch so this turn's model message carries the note.
        from speech.synthesis.streaming import mark_speech_interrupted
        mark_speech_interrupted()
    session, err = _sess_nowait(params, rid)
    if err:
        return err
    from bots.relay import DeliveryAuthor

    # Only the relay handler can build a DeliveryAuthor. A dict here is a client claiming a sender.
    raw_author = params.get("_turn_author")
    if raw_author is not None and not isinstance(raw_author, DeliveryAuthor):
        return _err(rid, 4124, "turn author is stamped by the gateway, never by a client")
    turn_author = raw_author.author if raw_author is not None else None
    hosted_task = params.get("_hosted_task")
    hosted_terminal_callback = params.get("_hosted_terminal_callback")
    hosted_images = params.get("_hosted_images")
    internal_hosted_submit = (
        hosted_task is not None or hosted_terminal_callback is not None or hosted_images is not None)
    err = (
        _hosted_submit_error(rid, session, hosted_task, hosted_terminal_callback, hosted_images)
        if internal_hosted_submit else _legacy_group_fence_error(rid, session, params))
    if err is not None:
        return err
    if (limit_message := _ensure_active_session_slot(sid, session)) is not None:
        # Refused HERE — before the busy queue, db row and agent build — so a refusal
        # leaves the session untouched.  The reason travels as machine-readable data.
        return _with_routed_session_id(
            _slot_refusal(rid, sid, session, text, params, limit_message, internal_hosted_submit),
            routed_session_id,
        )
    # Rewritten every submit: a session alternates app window / HUD / live voice; a stale value misinforms.
    session["client_surface"] = params.get("surface") if params.get("surface") in _CLIENT_SURFACES else ""
    # A live-voice delegation's spoken transcript rides THIS turn's envelope (session_notifications).
    from tui_gateway.session_notifications import bind_voice_live_turn  # bodies run on server.py's globals
    display_metadata = bind_voice_live_turn(session, params.get("voice_context"), display_metadata)
    session["voice_turn"] = params.get("voice_turn") is True
    from tui_gateway.session_notifications import from_hud  # bodies run on server.py's globals
    hud_turn = from_hud(session["client_surface"], params)
    # Words said aloud to a voice chat that become this turn (agent/voice_turn_route.py).
    from agent.voice_turn_route import voice_aside_mode  # bodies run on server.py's globals
    session["voice_aside"] = voice_aside_mode(params.get("voice_aside"))
    has_truncation = any(params.get(k) is not None for k in _TRUNCATION_PARAMS)
    if has_truncation and isinstance(text, str):
        # A rewind replays what the transcript shows: re-expand a skill invocation or
        # `/work fix it` sends nine literal chars.
        text = _expand_skill_invocation_for_replay(text, str(session.get("session_key") or ""))
    turn_isolation = _session_uses_compute_host(session, _load_dashboard_process_isolation_config())
    if internal_hosted_submit and turn_isolation:
        return _err(rid, 4121, "hosted room turns do not support isolated compute workers yet")
    # Re-bind to the current transport: streaming must stay on the active websocket even
    # if a disconnect/fallback moved the session to stdio. Through _rebind_live_transport so a
    # socket that already closed cannot cancel the orphan reap without coming back (#116464).
    with _session_resume_lock:
        if (refusal := _reattach_refusal(rid, sid, session)) is not None:
            return refusal
        if (t := current_transport()) is not None:
            _rebind_live_transport(sid, session, t)
            user_device_sidecar.note(sid, t)  # the submitting socket's computer is the chat's device
    # Claim the turn against a possibly-running session (busy/queued reply, else fall
    # through once ``running`` is observed False).  The provider interrupt happens after
    # history_lock is released (a non-interruptible tool may hold it); if the old turn
    # finished between the two acquisitions, retry the claim rather than strand this
    # prompt in a queue whose drain already ran.
    while True:
        with session["history_lock"]:
            if not session.get("running"):
                break
            if internal_hosted_submit:
                return _err(rid, 4091, "hosted room member session is busy")
            busy_transport = t or session.get("transport")
        if has_truncation:
            # A rewind/edit/restore/regenerate must land as a truncation, never as a
            # steered correction or a plain follow-up queued to run after the live
            # turn — either would silently drop the history cut the user asked for.
            # Signal busy so the caller's own interrupt-then-retry loop (already
            # built for exactly this race — see desktop's `runRewindSubmit`) waits
            # for `running` to clear and resubmits with the truncation intact.
            return _err(rid, 4009, "session busy")
        busy_response = _handle_busy_submit(
            rid, sid, session, text, busy_transport, queued=bool(params.get("queued")), turn_author=turn_author,
            display_kind=display_kind, display_metadata=display_metadata, goal_resume=params.get("goal_resume"),
            hud_turn=hud_turn)
        if busy_response is not None:
            return _with_routed_session_id(busy_response, routed_session_id)
    raw_rebind_ids = params.get("rebind_survivor_row_ids")
    requested_rebind_ids = (
        {r for r in raw_rebind_ids if isinstance(r, int) and not isinstance(r, bool)}
        if isinstance(raw_rebind_ids, list) else None)
    err, survivor_fields, text = _claim_submit_turn(
        rid, sid, session, text, params, has_truncation, requested_rebind_ids, hosted_task, display_kind,
        internal_hosted_submit)
    if err is not None:
        return err
    claim = session["_turn_claim"]  # its hosted receipt is assigned once a turn thread owns it (_run_after_agent_ready)
    session["hud_turn"] = hud_turn  # only now: a queued or refused prompt never marks another's turn
    if turn_isolation:
        if turn_author:
            logger.debug("isolated compute turns carry no author yet; the turn from %s runs unattributed",
                         turn_author.get("id"))
        # The isolated dispatch returns BELOW before the inline persist, so the reopen
        # cannot live only in _persist_session_row_for_submit: the turn is already
        # admitted here (running, in flight, active-slot lease claimed, truncation
        # applied inline), and the child's transcript writes must land in a live row
        # (#85303 review: the early return made _reopen_if_finalized unreachable on
        # this path). Best-effort like the helper: a failed read never blocks the send.
        try:
            with _session_db(session) as db:
                if db is not None:
                    _reopen_if_finalized(db, str(session.get("session_key") or ""))
        except Exception:
            logger.debug("finalized-session reopen before isolated dispatch failed for %s",
                         sid, exc_info=True)
        isolated_response = _submit_prompt_to_compute_host(
            rid, sid, session, text, display_kind=display_kind, display_metadata=display_metadata,
            image_paths=[*(claim.images or ()), *(claim.media or ())],  # what this claim took; inline keeps them on failure
            **({"goal_reply": ""} if turn_author or internal_hosted_submit else {}))
        if not isolated_response.get("error"):
            claim.take_attachments()  # carried by the frame, or dropped with the claim a Stop cancelled before it
            # The truncation already happened inline above (memory + DB).
            isolated_response["result"].update(survivor_fields)
            return _with_routed_session_id(isolated_response, routed_session_id)
        # An ordinal/id alone is not consent. A client that carries a leftover ordinal into an ORDINARY
        # submit sends a request that is indistinguishable, field by field, from a real rewind — same
        # method, same shape, an in-range target — and the cut it asks for is a destructive
        # replace_messages() the user never requested (#80763: 296 -> 52 messages, 244 durable rows gone).
        # Only the client knows whether this submit is a rewind/edit/regenerate, so it has to say so; refuse
        # the cut when it doesn't. Consent is checked BEFORE target resolution: an unconfirmed
        # (leaked-state) request must refuse with 4029 without paying the durable transcript read or
        # heal-stamping live history dicts that row-id resolution performs.
        logger.warning(
            "compute-host dispatch failed for session %s; falling back inline: %s", sid,
            isolated_response["error"].get("message", "unknown error"))
    if (err := _persist_session_row_for_submit(rid, session, text, display_kind, display_metadata)) is not None:
        # No turn thread will start, so neither resume nor the busy queue may see this rejected prompt as live.
        _settle_failed_submit(rid, sid, session, claim, err["error"]["message"])
        return err
    # Capture before starting the worker: it consumes the staging dict and may finish before the RPC returns.
    staged_user = session.get("_submit_user_row") or {}
    if isinstance(staged_user.get("_row_id"), int):
        survivor_fields["user_row_id"] = staged_user["_row_id"]
    # A completed FAILED build must not wedge the session: rebuild, don't replay it.
    if not _restart_completed_failed_agent_build(sid, session, session.get("agent_ready")):
        _start_agent_build(sid, session)
    run_thread = threading.Thread(
        target=lambda: _run_submit_turn_thread(
            rid, sid, session, text, display_kind, display_metadata, hosted_terminal_callback, turn_author,
            hosted_images),
        daemon=True, name=f"prompt-submit-{sid}")
    _start_submit_turn_thread(rid, sid, session, run_thread)
    return _with_routed_session_id(_ok(rid, {"status": "streaming", **survivor_fields}), routed_session_id)


@method("clipboard.paste")
def _(rid, params: dict) -> dict:
    session, err = _sess_building(params, rid)
    if err:
        return err
    try:
        from hermes_cli.clipboard import has_clipboard_image, save_clipboard_image
    except Exception as e:
        return _err(rid, 5027, f"clipboard unavailable: {e}")
    session["image_counter"] = session.get("image_counter", 0) + 1
    img_dir = _session_images_dir(session)
    img_dir.mkdir(parents=True, exist_ok=True)
    img_path = (
        img_dir / f"clip_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{session['image_counter']}.png")
    # Save-first (CLI keybinding parity): more robust than a has_image() precheck.
    if not save_clipboard_image(img_path):
        session["image_counter"] = max(0, session["image_counter"] - 1)
        return _ok(rid, {"attached": False, "message": (
            "Clipboard has image but extraction failed" if has_clipboard_image()
            else "No image found in clipboard")})
    session.setdefault("attached_images", []).append(str(img_path))
    return _ok(rid, _attached_image_result(session, img_path))


@method("image.attach")
def _(rid, params: dict) -> dict:
    session, err = _sess_building(params, rid)
    if err:
        return err
    raw = str(params.get("path", "") or "").strip()
    if not raw:
        return _err(rid, 4015, "path required")
    try:
        from cli import (
            _IMAGE_EXTENSIONS, _detect_file_drop, _resolve_attachment_path, _split_path_input)
        if dropped := _detect_file_drop(raw):
            image_path, remainder = dropped["path"], dropped["remainder"]
        else:
            path_token, remainder = _split_path_input(raw)
            image_path = _resolve_attachment_path(path_token)
            if image_path is None:
                return _err(rid, 4016, f"image not found: {path_token}")
        if image_path.suffix.lower() not in _IMAGE_EXTENSIONS:
            return _err(rid, 4016, f"unsupported image: {image_path.name}")
        session.setdefault("attached_images", []).append(str(image_path))
        return _ok(rid, _attached_image_result(
            session, image_path,
            remainder=remainder, text=remainder or f"[User attached image: {image_path.name}]"))
    except Exception as e:
        return _err(rid, 5027, str(e))


@method("image.attach_bytes")
def _(rid, params: dict) -> dict:
    """Attach an image from base64 bytes (remote client); reply mirrors ``image.attach``.
    ``filename``/``ext`` hint the extension, else magic bytes decide (fallback ``.png``)."""
    session, err = _sess_building(params, rid)
    if err:
        return err
    raw_b64 = str(params.get("content_base64") or params.get("data") or "").strip()
    if not raw_b64:
        return _err(rid, 4015, "content_base64 required")
    img_bytes, err = _decode_attach_payload(
        rid, raw_b64, mime_prefix="image/", max_bytes=_ATTACH_BYTES_MAX_BYTES,
        label="image", empty_msg="image is empty")
    if err is not None:
        return err
    filename = str(params.get("filename", "") or "")
    ext_hint = str(params.get("ext", "") or "").strip().lower()
    if ext_hint and not ext_hint.startswith("."):
        ext_hint = "." + ext_hint
    ext = _sniff_image_ext(img_bytes, filename or (f"x{ext_hint}" if ext_hint else ""))
    if ext not in _allowed_image_extensions():
        return _err(rid, 4016, f"unsupported image extension: {ext}")
    try:
        img_path = _queue_attached_image(session, img_bytes, ext, prefix="upload")
    except Exception as e:
        return _err(rid, 5027, f"write failed: {e}")
    return _ok(rid, _attached_image_result(
        session, img_path,
        remainder="", text=f"[User attached image: {img_path.name}]", bytes=len(img_bytes)))


@method("media.attach")
def _(rid, params: dict) -> dict:
    """Queue a host audio file or video (drop syntax accepted, like ``image.attach``)."""
    from pathlib import Path

    import importlib
    srv: Any = importlib.import_module("tui_gateway.server")  # handler bodies run on server's globals
    session, err = srv._sess_building(params, rid)
    if err:
        return err
    raw = str(params.get("path", "") or "").strip()
    if not raw:
        return srv._err(rid, 4015, "path required")
    try:
        from agent.media_input import media_kind
        from cli import _detect_file_drop, _resolve_attachment_path, _split_path_input
        if dropped := _detect_file_drop(raw):
            media_path, remainder = Path(dropped["path"]), dropped["remainder"]
        else:
            path_token, remainder = _split_path_input(raw)
            found = _resolve_attachment_path(path_token)
            if found is None:
                return srv._err(rid, 4016, f"media not found: {path_token}")
            media_path = Path(found)
        if (kind := media_kind(media_path)) is None:
            return srv._err(rid, 4016, f"unsupported media: {media_path.name}")
        return srv._ok(rid, _queue_attached_media(
            session, media_path, kind, remainder=remainder,
            text=remainder or f"[User attached {kind}: {media_path.name}]"))
    except (OSError, ValueError) as e:
        return srv._err(rid, 5027, str(e))


@method("media.attach_bytes")
def _(rid, params: dict) -> dict:
    """Stage base64 audio/video bytes under ``<session home>/media`` and queue them; reply mirrors
    ``media.attach``. The extension (``filename`` / ``ext``) decides the kind."""
    from pathlib import Path

    from agent.media_input import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS, media_kind
    import importlib
    srv: Any = importlib.import_module("tui_gateway.server")  # handler bodies run on server's globals
    session, err = srv._sess_building(params, rid)
    if err:
        return err
    raw_b64 = str(params.get("content_base64") or params.get("data") or "").strip()
    if not raw_b64:
        return srv._err(rid, 4015, "content_base64 required")
    if raw_b64[:5].lower() == "data:" and "," in raw_b64:  # any audio/* or video/* data URL
        raw_b64 = raw_b64.split(",", 1)[1]
    filename = srv._sanitize_attachment_name(str(params.get("filename", "") or "upload"))
    ext = str(params.get("ext", "") or "").strip().lower() or Path(filename).suffix.lower()
    ext = ext if not ext or ext.startswith(".") else "." + ext
    if ext not in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS:
        return srv._err(rid, 4016, f"unsupported media: {ext or 'no extension'}")
    data, err = srv._decode_attach_payload(
        rid, raw_b64, mime_prefix="", max_bytes=srv._MEDIA_ATTACH_BYTES_MAX_BYTES,
        label="media", empty_msg="media is empty")
    if err is not None:
        return err
    try:
        media_path = srv.stage_image_bytes(
            srv._session_home_dir(session, "media"), data, ext, prefix=Path(filename).stem[:40] or "upload")
    except OSError as e:
        return srv._err(rid, 5027, f"write failed: {e}")
    if (kind := media_kind(media_path)) is None:
        media_path.unlink(missing_ok=True)
        return srv._err(rid, 4016, f"unsupported media: {ext}")
    return srv._ok(rid, _queue_attached_media(
        session, media_path, kind, remainder="", text=f"[User attached {kind}: {media_path.name}]",
        bytes=len(data)))


@method("pdf.attach")
def _(rid, params: dict) -> dict:
    """Attach a PDF by rendering each page to PNG (``pdftoppm``; 5028 if missing) and
    queuing the pages as images.  Host ``path`` or base64 ``content_base64``."""
    import shutil
    import subprocess
    import tempfile
    session, err = _sess_building(params, rid)
    if err:
        return err
    if shutil.which("pdftoppm") is None:
        return _err(rid, 5028, "pdftoppm not installed (poppler-utils package required)")
    raw_path = str(params.get("path", "") or "").strip()
    raw_b64 = str(params.get("content_base64") or params.get("data") or "").strip()
    if not raw_path and not raw_b64:
        return _err(rid, 4015, "path or content_base64 required")
    with tempfile.TemporaryDirectory(prefix="pdf_attach_") as td:
        td_path = Path(td)
        pdf_path, display_name, err = _pdf_attach_source(rid, params, td_path, raw_path, raw_b64)
        if err is not None:
            return err
        first_page, last_page, err = _pdf_page_range(rid, params)
        if err is not None:
            return err
        argv = [
            "pdftoppm", "-png", "-r", "150", "-f", str(first_page), "-l", str(last_page),
            str(pdf_path), str(td_path / "page")]
        from hermes_cli._subprocess_compat import windows_hide_flags
        try:
            # UTF-8 + lossy decode: non-UTF-8 child output must not crash the gateway
            # thread on locale-mismatched Windows.
            res = subprocess.run(
                argv, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
                encoding="utf-8", errors="replace", creationflags=windows_hide_flags(), check=False)
        except subprocess.TimeoutExpired:
            return _err(rid, 5028, "pdftoppm timed out (>120s)")
        if res.returncode != 0:
            tail = (res.stderr or res.stdout or "").strip().splitlines()[-3:]
            return _err(rid, 5028, "pdftoppm failed: " + " | ".join(tail))
        rendered = sorted(td_path.glob("page-*.png"))
        if not rendered:
            return _err(rid, 5028, "pdftoppm produced no pages (corrupt PDF?)")
        attached_pages = []
        for src in rendered:
            page_num = src.stem.split("-", 1)[-1]
            try:
                page_int = int(page_num)
            except ValueError:
                page_int = first_page + len(attached_pages)
            dst = _queue_attached_image(
                session, src.read_bytes(), ".png", prefix=f"pdf_p{page_num}")
            attached_pages.append({"path": str(dst), "page": page_int, **_image_meta(dst)})
        return _ok(rid, {
            "attached": True, "filename": display_name, "pages_attached": len(attached_pages),
            "pages": attached_pages, "count": len(session["attached_images"]),
            "text": f"[User attached PDF: {display_name} "
                    f"({_pdf_pages_note(session, pdf_path, display_name, attached_pages)})]"})


@method("file.attach")
def _(rid, params: dict) -> dict:
    """Stage a non-image file into the session workspace; returns a workspace-relative
    ``@file:`` ref.  ``data_url`` carries the bytes when ``path`` isn't gateway-visible."""
    session, err = _sess_building(params, rid)
    if err:
        return err
    raw, data_url, name = (
        str(params.get(k, "") or "").strip() for k in ("path", "data_url", "name"))
    if not raw and not data_url:
        return _err(rid, 4015, "path or data_url required")
    try:
        stored_path, uploaded = _stage_session_file_attachment(
            session, raw_path=raw, data_url=data_url, name=name)
        ref_path = _attachment_ref_path(session, stored_path)
        return _ok(rid, {
            "attached": True, "name": stored_path.name, "path": str(stored_path),
            "ref_path": ref_path, "ref_text": f"@file:{_format_ref_value(ref_path)}",
            "uploaded": uploaded})
    except Exception as e:
        return _err(rid, 5028, str(e))


@method("image.detach")
def _(rid, params: dict) -> dict:
    session, err = _sess_building(params, rid)
    if err:
        return err
    raw = str(params.get("path", "") or "").strip()
    if not raw:
        return _err(rid, 4015, "path required")
    # A deleted composer chip drops its file from whichever queue holds it: images or audio/video clips.
    before = len(images := session.setdefault("attached_images", []))
    session["attached_images"] = [path for path in images if path != raw]
    clips = list(session.get("attached_media") or [])
    clip_hit = raw in clips
    if clip_hit:  # one chip, one clip: the same file attached twice keeps its other chip's copy
        del clips[len(clips) - 1 - clips[::-1].index(raw)]
    session["attached_media"] = clips
    return _ok(rid, {
        "detached": len(session["attached_images"]) != before or clip_hit,
        "count": len(session["attached_images"])})


@method("input.detect_drop")
def _(rid, params: dict) -> dict:
    session, err = _sess_nowait(params, rid)
    if err:
        return err
    try:
        from cli import _detect_file_drop
        dropped = _detect_file_drop(str(params.get("text", "") or ""))
        if not dropped:
            return _ok(rid, {"matched": False})
        drop_path, remainder = dropped["path"], dropped["remainder"]
        if dropped["is_image"]:
            session.setdefault("attached_images", []).append(str(drop_path))
            return _ok(rid, {
                "matched": True, "is_image": True, "path": str(drop_path),
                "count": len(session["attached_images"]),
                "text": remainder or f"[User attached image: {drop_path.name}]",
                **_image_meta(drop_path)})
        text = f"[User attached file: {drop_path}]" + (f"\n{remainder}" if remainder else "")
        return _ok(rid, {
            "matched": True, "is_image": False, "path": str(drop_path), "name": drop_path.name,
            "text": text})
    except Exception as e:
        return _err(rid, 5027, str(e))


@method("prompt.background")
def _(rid, params: dict) -> dict:
    session, text, parent, task_id, err = _side_agent_args(rid, params, "bg")
    if err:
        return err
    files, err = _side_agent_files(rid, session, params)
    if err:
        return err

    def body():
        from run_agent import AIAgent
        from tui_gateway.side_attachments import side_run_message
        kwargs = _background_agent_kwargs(session["agent"], task_id)
        with _side_agent_session_db(kwargs.get("session_db")) as session_db, _persistence_for(session_db) as persistence:
            agent = AIAgent(**{**kwargs, "session_db": session_db, "persistence": persistence})
            try:
                result = agent.run_conversation(
                    user_message=side_run_message(agent, text, files), task_id=task_id)
            finally:
                # AIAgent.close() is the owner boundary (memory shutdown, tool
                # subprocesses, httpx clients); an unclosed side agent leaks
                # all of them for the gateway's life (#50197).
                with contextlib.suppress(Exception):
                    agent.close()
        return _final_response_text(result)

    return _spawn_side_agent(rid, session, task_id, parent, "background.complete", body)


@method("prompt.btw")
def _(rid, params: dict) -> dict:
    """Side question over a snapshot of the live conversation (``agent/side_question.py``);
    history, alternation and prompt cache stay untouched.  Answer: ``btw.complete``."""
    session, text, parent, task_id, err = _side_agent_args(rid, params, "btw")
    if err:
        return err
    files, err = _side_agent_files(rid, session, params)
    if err:
        return err
    agent = session.get("agent")
    snapshot = list(getattr(agent, "_session_messages", None) or session.get("history") or [])
    main_runtime = {
        k: getattr(agent, k, None)
        for k in ("model", "provider", "base_url", "api_key", "api_mode", "session_id")}

    def body():
        from agent.side_question import answer_side_question
        extra = {"attachments": files} if files else {}
        return answer_side_question(
            text, snapshot, parent_agent=agent, main_runtime=main_runtime, **extra) or ""

    return _spawn_side_agent(
        rid, session, task_id, parent, "btw.complete", body, extra={"question": text})


@method("preview.restart")
def _(rid, params: dict) -> dict:
    session, err = _sess(params, rid)
    if err:
        return err
    url, cwd, context = (str(params.get(k) or "").strip() for k in ("url", "cwd", "context"))
    if not url:
        return _err(rid, 4012, "url required")
    task_id = f"preview_{uuid.uuid4().hex[:6]}"
    parent = params.get("session_id", "")
    with session.get("history_lock") or contextlib.nullcontext():
        snapshot = list(session.get("history") or [])
    parent_history = _preview_restart_history(snapshot)
    prompt = _preview_restart_prompt(url, cwd, context, bool(parent_history))
    preview_cwd = _validated_preview_cwd(cwd)

    def body():
        from run_agent import AIAgent
        from tools.terminal_tool import register_task_env_overrides
        if preview_cwd:
            register_task_env_overrides(task_id, {"cwd": preview_cwd})
        history_note = (
            f" (with {len(parent_history)} parent-session messages of context)"
            if parent_history else "")
        _emit(
            "preview.restart.progress", parent,
            {"task_id": task_id, "text": f"Starting hidden restart agent{history_note}"})
        # Deliberately NOT closed via AIAgent.close(): it would kill the background
        # server this task exists to leave running.
        result = AIAgent(
            **_ephemeral_preview_agent_kwargs(session["agent"], task_id),
            **_preview_restart_callbacks(parent, task_id),
        ).run_conversation(
            user_message=prompt, task_id=task_id, conversation_history=parent_history or None)
        return _final_response_text(result)

    def cleanup():
        with contextlib.suppress(Exception):
            from tools.terminal_tool import clear_task_env_overrides
            clear_task_env_overrides(task_id)

    # Pin the validated preview cwd, else the parent workspace — never an invalid path.
    return _spawn_side_agent(
        rid, session, task_id, parent, "preview.restart.complete", body,
        cwd=preview_cwd, cleanup=cleanup)


@method("clarify.lock")
def _(rid, params: dict) -> dict:
    request_id = str(params.get("request_id") or "")
    question_id = str(params.get("question_id") or "")
    if not request_id or not question_id:
        return _err(rid, 4002, "request_id and question_id required")
    answer = params.get("answer", "")
    if answer is not None and not isinstance(answer, str):
        answer = json.dumps(answer, ensure_ascii=False)
    if (proxied := _lock_compute_host_clarify(rid, request_id, question_id, answer)) is not None:
        return proxied
    from tui_gateway import server_requests
    try:
        remaining = server_requests.lock_answer(request_id, question_id, answer)
    except ValueError as e:
        return _err(rid, 4002, str(e))
    if remaining is None:
        # The wait already ended (timeout / cancel) while the card was still visible: not an error.
        return _ok(rid, {"status": "expired"})
    return _ok(rid, {"status": "ok", "remaining": remaining})


@method("request.answer")
def _(rid, params: dict) -> dict:
    """Answer an open server→client request from a client that did not receive it (a Bot Mode room
    window answering a member's prompt mirrored from its resume snapshot). The response-frame path is
    the norm; this is the proxy for it. ``expired`` when the request already ended."""
    request_id = str(params.get("id") or "")
    result = params.get("result")
    if not request_id or not isinstance(result, dict):
        return _err(rid, 4002, "id and an object result required")
    from tui_gateway import server_requests
    frame = {"jsonrpc": "2.0", "id": request_id, "result": result}
    if server_requests.resolve_response(frame) or _relay_compute_host_response(frame):
        return _ok(rid, {"status": "ok"})
    return _ok(rid, {"status": "expired"})


@method("approval.pending")
def _(rid, params: dict) -> dict:
    session, err = _sess_nowait(params, rid)  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    if err:
        return _owner_approvals(rid, "approval.pending", params, err)
    # No built agent yet means nothing can be awaiting approval; never park the WS serial lane
    # on `_wait_agent` (up to 30 s) while a cold agent build is still in flight (#164776).
    if (session.get("agent") is None and session.get("agent_ready") is not None
            and not session.get("_compute_host_active")):
        return _ok(rid, {"approvals": []})
    return _approval_reply(
        rid, "approvals", lambda a: a.list_gateway_approvals(session["session_key"]))


@method("approval.received")
def _(rid, params: dict) -> dict:
    session, err = _sess(params, rid)
    if err:
        return _owner_approvals(rid, "approval.received", params, err)
    if not isinstance(request_id := params.get("request_id"), str) or not request_id:
        return _err(rid, 4006, "request_id required")
    return _approval_reply(
        rid, "acknowledged", lambda a: a.ack_gateway_approval(session["session_key"], request_id))


@method("approval.respond")
def _(rid, params: dict) -> dict:
    session, err = _sess(params, rid)
    if err:
        # Session-not-found (4001) only: resolve by durable identity before failing.
        if (err.get("error") or {}).get("code") != 4001:
            return err
        session = _approval_respond_session_fallback(params)
        if session is None:
            return err
    def settle(gate) -> int:  # a malformed or out-of-range job selection settles nothing (5004)
        return gate.resolve_gateway_approval(  # it checks the selection against the card it settles
            session["session_key"], params.get("choice", "deny"),
            resolve_all=params.get("all", False), request_id=params.get("request_id"),
            **_approval_contract.approval_answer(params))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    return _approval_reply(rid, "resolved", settle)


@method("approval.save_rule")
def _(rid, params: dict) -> dict:
    """Turn an expired approval's proposed rule into this profile's saved rule for next time. The
    expired action stays refused: this writes the rule and nothing else."""
    session, err = _sess(params, rid)
    if err:
        return err
    if not isinstance(request_id := params.get("request_id"), str) or not request_id:
        return _err(rid, 4006, "request_id required")
    from approval.expired_rules import save_rule
    return _ok(rid, save_rule(session["session_key"], request_id))


# ── attachments ─────────────────────────────────────────────────────────────

def _attached_image_result(session, image_path, **extra) -> dict:
    """Common ``{attached, path, count, ...meta}`` reply after queuing an image."""
    return {
        "attached": True, "path": str(image_path), "count": len(session["attached_images"]),
        **extra, **_image_meta(image_path)}


def _queue_attached_media(session, media_path, kind: str, **extra) -> dict:
    """Queue an audio file or video for the next turn; the ``AttachedMediaResult`` reply."""
    session.setdefault("attached_media", []).append(str(media_path))
    return {
        "attached": True, "kind": kind, "path": str(media_path), "name": media_path.name,
        "count": len(session["attached_media"]), **extra}


def _pdf_attach_source(rid, params, td_path, raw_path, raw_b64):
    """Materialize the PDF to render: ``(pdf_path, display_name, err)``."""
    if raw_b64:
        pdf_bytes, err = _decode_attach_payload(
            rid, raw_b64, mime_prefix="application/pdf", max_bytes=_PDF_ATTACH_MAX_BYTES,
            label="PDF", empty_msg="decoded PDF is empty")
        if err is not None:
            return None, None, err
        if pdf_bytes[:5] != b"%PDF-":
            return None, None, _err(rid, 4017, "payload is not a PDF (missing %PDF- magic bytes)")
        pdf_path = td_path / "input.pdf"
        pdf_path.write_bytes(pdf_bytes)
        return pdf_path, str(params.get("filename", "") or "uploaded.pdf"), None
    try:
        from cli import _resolve_attachment_path
        resolved = _resolve_attachment_path(raw_path)
    except Exception:
        resolved = None
    if resolved is None or not (pdf := Path(resolved)).is_file():
        return None, None, _err(rid, 4016, f"PDF not found: {raw_path}")
    if pdf.suffix.lower() != ".pdf":
        return None, None, _err(rid, 4016, f"not a PDF: {pdf.name}")
    if pdf.stat().st_size > _PDF_ATTACH_MAX_BYTES:
        mb = _PDF_ATTACH_MAX_BYTES // (1024 * 1024)
        return None, None, _err(rid, 4018, f"PDF too large; cap is {mb} MB")
    return pdf, pdf.name, None


def _pdf_pages_note(session, pdf_path, display_name, attached_pages) -> str:
    """``3 page(s)``, or which pages of how many when some were left out, plus where the agent can
    read the rest."""
    import importlib
    import re
    import subprocess
    from hermes_cli._subprocess_compat import windows_hide_flags
    from terminal_backends.credential_files import to_agent_visible_cache_path
    srv: Any = importlib.import_module("tui_gateway.server")  # attachment helpers are published there
    count = f"{len(attached_pages)} page(s)"
    try:
        info = subprocess.run(
            ["pdfinfo", str(pdf_path)], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL,
            encoding="utf-8", errors="replace", creationflags=windows_hide_flags(), check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return count  # poppler without pdfinfo: the total is unknown
    total = re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)
    if total is None or int(total[1]) <= len(attached_pages):
        return count
    note = f"pages {attached_pages[0]['page']}-{attached_pages[-1]['page']} of {total[1]} attached as images"
    root = srv._session_home_dir(session, "attachments")
    try:
        root.mkdir(parents=True, exist_ok=True)
        stored = srv.stage_image_bytes(root, pdf_path.read_bytes(), ".pdf", prefix="pdf")
    except OSError:
        return note
    visible = to_agent_visible_cache_path(str(stored), host_spill=True)
    return f"{note}; read_file the full PDF at {visible}" if visible else note


def _pdf_page_range(rid, params):
    """Validate first/last page against the per-call cap: ``(first, last, err)``."""
    try:
        first_page = int(params.get("first_page") or 1)
        last_page = None if params.get("last_page") is None else int(params.get("last_page"))
    except (TypeError, ValueError):
        return None, None, _err(rid, 4015, "first_page/last_page must be integers")
    if first_page < 1:
        return None, None, _err(rid, 4015, "first_page must be >= 1")
    if last_page is None:
        last_page = first_page + _PDF_ATTACH_MAX_PAGES - 1
    if last_page < first_page:
        return None, None, _err(rid, 4015, "last_page must be >= first_page")
    if last_page - first_page + 1 > _PDF_ATTACH_MAX_PAGES:
        return None, None, _err(
            rid, 4019, f"page range exceeds cap of {_PDF_ATTACH_MAX_PAGES} pages per attach call")
    return first_page, last_page, None


# ── side agents (background / btw / preview.restart) ────────────────────────

def _final_response_text(result) -> str:
    return (result.get("final_response", str(result)) if isinstance(result, dict) else str(result))


def _preview_restart_prompt(url: str, cwd: str, context: str, has_history: bool) -> str:
    """The hidden restart agent's task, shared by this transport and the gateway's
    (``gateway/session_tui_side.py``) so the two cannot drift."""
    return "\n".join(line for line in [
        "The desktop preview pane cannot load a local server URL.", f"Preview URL: {url.strip()}",
        f"Current working directory: {cwd or '(unknown)'}",
        f"Preview console:\n{context}" if context else "",
        _PREVIEW_RESTART_HISTORY_NOTE if has_history else "", *_PREVIEW_RESTART_RULES] if line)


def _validated_preview_cwd(cwd: str) -> str:
    """The client's cwd as an existing absolute directory, else ``""``. A malformed client path
    (embedded NUL, a missing dir) is "no validated cwd", never an error."""
    import os  # this module's globals are bound by tui_gateway.server; the gateway calls it unbound

    try:
        preview_cwd = os.path.abspath(os.path.expanduser(cwd)) if cwd else ""
        return preview_cwd if preview_cwd and os.path.isdir(preview_cwd) else ""
    except (OSError, ValueError):
        return ""


def _spawn_side_agent(
    rid, session, task_id, parent, event, body, *, cwd="", extra=None, cleanup=None):
    """Run ``body()`` on a daemon thread under the session's profile home (the ContextVar
    doesn't propagate across threads) and cwd; its text — or ``error: <exc>`` — lands on
    ``parent`` as ``event`` with ``task_id`` (+ ``extra``).  Replies ``{task_id}``."""
    extra = extra or {}

    def run():
        # ``parent`` is the caller's live sid (``_sess`` admitted it): bind it as the UI owner so
        # prompts this worker raises (skill secrets) reach the session whose profile it runs under.
        session_tokens = _set_session_context(
            task_id, cwd=(cwd or _session_cwd(session)), ui_session_id=parent)
        # Bug #50233: ephemeral agent threads don't inherit the session's ContextVar scopes (set on the
        # session-create thread), so a side turn under a non-default profile ran against the wrong home.
        # Bind the profile's home + secrets + terminal policy for the whole body, exactly as a prompt turn
        # does: home alone left terminal_tool on the launch process's ambient TERMINAL_* (a docker
        # secondary's background/btw/preview agent ran local). NOTE: we deliberately do NOT close this
        # agent through task-wide process cleanup — the whole point of preview.restart is to leave a
        # background server running under this task_id, and AIAgent.close() would kill every process for
        # the task_id and tear down the very server the restart just started.
        try:
            with _session_profile_runtime_scope(session):
                text = body()
            _emit(event, parent, {"task_id": task_id, **extra, "text": text})
        except Exception as e:
            _emit(event, parent, {"task_id": task_id, **extra, "text": f"error: {e}"})
        finally:
            if cleanup is not None:
                cleanup()
            _clear_session_context(session_tokens)

    if _start_session_work(run, name=f"side-agent-{task_id}") is None:
        return _err(rid, 5035, "backend is retiring; reconnect to continue")
    return _ok(rid, {"task_id": task_id})


def _side_agent_args(rid, params, prefix):
    """Shared admission for the side-agent RPCs: ``(session, text, parent, task_id, err)``."""
    session, err = _sess(params, rid)
    if err:
        return None, None, None, None, err
    text, parent = params.get("text", ""), params.get("session_id", "")
    if not text:
        return None, None, None, None, _err(rid, 4012, "text required")
    return session, text, parent, f"{prefix}_{uuid.uuid4().hex[:6]}", None


def _side_agent_files(rid, session, params):
    """``(paths, err)`` for a side verb's explicit ``attachments: [{path, mime}]``
    (``tui_gateway/side_attachments.py``). A named file must be one this session admitted through
    ``image.attach`` / ``media.attach``. The side agent claims exactly the queue entries it names —
    so they do not ride the next main turn as well — and never touches the rest of the queue."""
    from tui_gateway.side_attachments import check_session_files, parse_side_attachments
    try:
        items = parse_side_attachments(params.get("attachments"))
        if not items:
            return [], None
        queued = [*(session.get("attached_images") or ()), *(session.get("attached_media") or ())]
        files = check_session_files(items, queued)
    except ValueError as exc:
        return None, _err(rid, 4016, str(exc))  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
    named = {raw for raw, _mime in items}
    for key in ("attached_images", "attached_media"):
        if session.get(key):
            session[key] = [path for path in session[key] if path not in named]
    return files, None


_PREVIEW_RESTART_RULES = (
    "Restart exactly the app intended for the Preview URL, not Hermes Desktop itself.",
    "The Preview URL and port are the target. Preserve that target unless you conclude it is impossible.",
    "If the prior conversation shows a specific command that bound this URL/port, prefer re-running THAT exact command (in the same cwd) over guessing a new one.",
    "First inspect what process, if any, owns the Preview URL port. If a stale server exists, inspect its cwd and prefer that cwd over the Hermes/Desktop process cwd.",
    "The Current working directory is only a hint. Do not assume it is the preview app root when the port owner or files indicate another root.",
    "If the console shows a module-script MIME error for src/main.tsx or similar, a static server is serving source files. Do not restart python -m http.server or any dumb static server for that app.",
    "For module-script MIME failures, inspect package.json/vite config in the candidate app root and start the real dev server/bundler (for example npm/pnpm/yarn dev) so module transforms happen.",
    "Before declaring success, verify the Preview URL responds with the intended app, not Hermes Desktop. If it serves Hermes/Desktop UI or another unrelated app, stop that process and report failure.",
    "Do not modify files. Do not ask the user unless blocked.",
    "Prefer existing project scripts or commands when they are clear.",
    "If a stale process owns the needed port, handle it safely.",
    "Start long-running servers detached/in the background, then return immediately.",
    "Do not run a foreground dev server command that blocks this background task.",
    "Keep the final response short: what command/server was started, or why it could not be restarted.",
)

_PREVIEW_RESTART_HISTORY_NOTE = (
    "The conversation history above is from the user's main session — including the commands you (the assistant) previously ran to start servers, edit files, or check ports. Use it to figure out exactly which server should be running at this Preview URL. The user did not start a brand new task; recover what they had working."
)


# ── batch clarify locks ─────────────────────────────────────────────────────
# A batch ``clarify`` server request is answered one question at a time: each lock is a normal RPC
# (update-in-place, editable until every qid is locked); the LAST lock resolves the request itself.
# A cancel-all is the plain response frame with no ``answers``.


# ── approvals ───────────────────────────────────────────────────────────────

def _approval_reply(rid, result_key, call):
    """``_ok({result_key: call(approval.gate)})``, 5004 on any failure."""
    try:
        from approval import gate as approval
        return _ok(rid, {result_key: call(approval)})
    except Exception as e:
        return _err(rid, 5004, str(e))


def _owner_approvals(rid, method: str, params: dict, err: dict) -> dict:
    """A gateway-owned chat's ``approval.pending``/``approval.received``, answered by its owner
    (``gateway.session_ancillary.approvals``). This sidecar's ``session not found`` reads as "no
    approval pending", so the client dropped a live card while the gateway waited (#166233).
    ``err`` when no owner serves the profile or it refuses too."""
    if (err.get("error") or {}).get("code") != 4001:
        return err
    from tui_gateway import owner_forward, server
    from tui_gateway.methods_groups_forward import _home
    try:  # the contract's params are exactly the owner's: forwarded as they are
        home = _home(server, params)
        result = owner_forward.forward_rpc(home, owner_forward.discover_owner(home), method, params)
    except Exception:  # health: allow BLE001 -- no owner, or it refused: keep this sidecar's answer
        server.logger.debug("%s: owner fallback unavailable", method, exc_info=True)
        return err
    return server._ok(rid, result)


def _approval_respond_session_fallback(params: dict):
    """Durable-identity fallback for a stale live sid (re-minted after a reconnect while
    the prompt stayed on screen): (1) the ``request_id`` against every live session's
    pending approvals, then (2) ``session_id`` as a STORED id.  Live session or None.

    See #91684.
    """
    request_id = str(params.get("request_id") or "")
    if request_id:
        try:
            from approval.gate import list_gateway_approvals
            with _sessions_lock:
                live = list(_sessions.items())
            for sid, session in live:
                key = str(session.get("session_key") or "")
                if key and any(
                    str(pending.get("request_id") or "") == request_id
                    for pending in list_gateway_approvals(key)):
                    return session
        except Exception:
            logger.debug("approval.respond request_id fallback failed", exc_info=True)
    if target := str(params.get("session_id") or ""):
        try:
            if (live := _find_live_session_by_key(target)) is not None:
                return live[1]
        except Exception:
            logger.debug("approval.respond stored-id fallback failed", exc_info=True)
    return None


def register(server) -> None:
    """Publish this module's helpers + handlers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))
