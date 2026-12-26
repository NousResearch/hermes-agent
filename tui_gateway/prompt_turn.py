"""The prompt turn: ``_run_prompt_submit`` and the per-phase helpers it drives.

Bodies are rebound onto server.py's globals at install time (method_ctx.bind_module),
so they reference server.py globals bare.  Turn shape (one fresh daemon thread):
admit -> crash marker -> bind scopes -> resolve message -> run_conversation ->
commit history / message.complete -> goal & loop hooks -> release scopes ->
post-turn follow-ups (queued prompt, goal continuation, notifications).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    _active_image_routing_identity: Any
    _prepend_note: Any
    logger: Any

from hermes_cli.config_backend import ConfigBackendUnavailable
from tui_gateway import user_device_sidecar
from session_rules.automation import DEFAULT_MAX_TURNS
from session_rules.display_kinds import PRODUCER_NOTICE_DISPLAY_KINDS

from .method_ctx import HandlerRegistry, bind_module
from .session_workdir import _SUBMIT_ROW_SESSION_KEY

_registry = HandlerRegistry()


def _rebuild_for_user_device(sid: str, session: dict) -> None:
    """Execution turned On (or another computer) since the agent was built: a fresh one for the same session."""
    # The helpers are server.py globals, bound at install (bind_module): ty cannot see them here.
    # The new agent runs this turn's model as the old one did: a /model --once pick is not a saved
    # override, so the rebuild alone would fall back to the pinned or configured model.
    old = session.get("agent")
    running = {**_snapshot_agent_model_runtime(old), "primary_runtime": None} if old else None  # ty: ignore[unresolved-reference]
    # Turn preparation already owns this scope when the session key is bound: clear_session_vars() is not
    # nestable, so opening and clearing another scope would empty the rest of the turn's route.
    from gateway.session_context import get_session_env  # health: allow PLC0415 -- bind_module rebinds this body onto server.py's globals, which do not carry it
    owned = get_session_env("HERMES_SESSION_KEY", "") == session["session_key"]
    tokens = [] if owned else _set_session_context(  # ty: ignore[unresolved-reference]
        session["session_key"], cwd=_session_cwd(session), ui_session_id=sid)  # ty: ignore[unresolved-reference]
    try:
        new = _rebuild_session_agent(  # ty: ignore[unresolved-reference]
            sid, session, session_id=session["session_key"],
            platform_override=_session_source(session))  # ty: ignore[unresolved-reference]
    finally:
        _clear_session_context(tokens)  # ty: ignore[unresolved-reference]
    if running and new is not None and any(getattr(new, k, "") != running[k] for k in ("model", "provider", "base_url")):
        _restore_agent_model_runtime(new, running)  # ty: ignore[unresolved-reference]
    elif running and new is not None:
        new.reasoning_config = running["reasoning_config"]


def _bot_mode_delivery_text(response: Any, *, successful: bool) -> Any:
    """Return the text Bot Mode may render or relay after a completed turn.

    The gateway owns the canonical marker set.  Keep the row and completion
    event intact, but make a successful bare marker invisible at every Bot
    Mode delivery boundary.  Failed turns intentionally fail open so their
    diagnostic text is never swallowed.
    """
    from gateway.response_filters import is_intentional_silence_response, strip_trailing_silence_marker
    if not successful:
        return response
    return "" if is_intentional_silence_response(response) else strip_trailing_silence_marker(response)


def _is_bot_mode_session(session: dict) -> bool:
    """Whether this completion belongs to the canonical Bot Chat surface.

    Same resolution as the system-prompt gate: the agent's title hint first (the DB
    title lands after turn 1 and ``pending_title`` is cleared once it does), then the
    live title from the session store.
    """
    from bots.roster_probe import BOT_CHAT_TITLE
    hint = str(getattr(session.get("agent"), "_session_title_hint", "") or "").strip()
    if hint:  # any explicit hint decides; only an empty one costs a session-store read
        return hint == BOT_CHAT_TITLE
    return _session_live_title(session, _session_lookup_key(session)) == BOT_CHAT_TITLE


def _hook_failure(what: str, exc: BaseException) -> None:
    print(f"[tui_gateway] {what} failed: {type(exc).__name__}: {exc}", file=sys.stderr)


def _is_successful_goal_turn(result: Any, status: str, raw: Any) -> bool:
    """Whether a turn produced a real response the goal judge can use.

    A non-failed ``max_iterations_reached(...)`` handoff is a resumable turn boundary, not a
    failure: its summary must reach the judge so an active goal continues (#102213). Failed,
    interrupted and other ``completed is False`` turns still stay out (cf. #63180)."""
    from agent.turn_failure_copy import is_max_iteration_handoff
    if status != "complete" or not isinstance(raw, str) or not raw.strip():
        return False
    if not isinstance(result, dict):
        return True
    if result.get("failed") or result.get("interrupted"):
        return False
    return result.get("completed") is not False or is_max_iteration_handoff(result)


def _active_goal_manager(session: dict, *, judging: bool = False):
    """The session's GoalManager when a goal is active (``judging``: or paused waiting on the user,
    whose blocker this turn may clear), else None."""
    from hermes_cli.goals import GoalManager
    try:
        max_turns = int((_load_cfg().get("goals") or {}).get("max_turns", DEFAULT_MAX_TURNS) or DEFAULT_MAX_TURNS)
    except Exception:
        max_turns = DEFAULT_MAX_TURNS
    goal_mgr = GoalManager(
        session_id=str(session.get("session_key") or ""), default_max_turns=max_turns)
    return goal_mgr if (goal_mgr.judges_after_turn() if judging else goal_mgr.is_active()) else None


def _plan_goal_compression_recovery(
    session: dict, result: Any, *, status: str, raw: Any) -> tuple[str | None, str | None]:
    """Bounded active-goal retry after compression exhaustion: ``(continuation, notice)``.
    Exhaustion is a failed turn (never judge input, never a spent goal turn); one fresh
    continuation is allowed, a second exhaustion pauses the goal instead of spinning."""
    if not (isinstance(result, dict) and result.get("compression_exhausted")):
        if _is_successful_goal_turn(result, status, raw):
            session.pop(_GOAL_COMPRESSION_RECOVERY_ATTEMPTS, None)
        return None, None
    if not str(session.get("session_key") or ""):
        return None, None
    if (goal_mgr := _active_goal_manager(session)) is None:
        session.pop(_GOAL_COMPRESSION_RECOVERY_ATTEMPTS, None)
        return None, None
    goal_created_at = float(getattr(goal_mgr.state, "created_at", 0.0) or 0.0)
    goal_text = getattr(goal_mgr.state, "goal", "")
    recovery_state = session.get(_GOAL_COMPRESSION_RECOVERY_ATTEMPTS)
    attempts = 0
    if (
        isinstance(recovery_state, dict)
        and recovery_state.get("goal_created_at") == goal_created_at
        and recovery_state.get("goal") == goal_text):
        with contextlib.suppress(TypeError, ValueError):
            attempts = int(recovery_state.get("attempts", 0) or 0)
    continuation_prompt = goal_mgr.next_continuation_prompt()
    if attempts < _GOAL_COMPRESSION_RECOVERY_LIMIT and continuation_prompt:
        session[_GOAL_COMPRESSION_RECOVERY_ATTEMPTS] = {
            "goal_created_at": goal_created_at, "goal": goal_text, "attempts": attempts + 1}
        return (
            continuation_prompt,
            "Context compression was exhausted. Retrying the active goal once.")
    goal_mgr.pause(reason="context compression exhausted twice consecutively")
    # A later explicit /goal resume gets a fresh bounded recovery cycle.
    session.pop(_GOAL_COMPRESSION_RECOVERY_ATTEMPTS, None)
    return None, (
        "Goal paused after context compression was exhausted twice. "
        "Run /compress, then /goal resume to continue.")


def _admit_prompt_turn(
    sid: str, session: dict, text: Any, image_paths: list[str] | None,
    display_kind: str | None, display_metadata: dict | None, *,
    report_ownership_refusal: bool = True,
    attached_documents: list[dict] | None = None,
    queued_prompt_generation: int | None = None) -> tuple[list[str], Any] | None:
    """Ownership + liveness gate every turn source must cross; ``(images, agent)`` or None.
    Synthesized turns (auto-continue, wake-ups) call ``_run_prompt_submit`` directly — the
    bypass that once let a second backend run a duplicate turn.

    Every source claims ``running`` with a fresh ``TurnClaim`` as ``session["_turn_claim"]``; the user's Stop
    cancels it (``_turn_stop_latch``). A cancelled claim never starts its turn: it is settled here
    (``_settle_unstarted_turn``). Otherwise the agent's interrupt is an earlier turn's leftover and is cleared,
    under the same lock the Stop latches with."""
    held_lease = session.get("active_session_lease")
    claim = session.get("_turn_claim")
    # When the session already holds its lease this is a cheap dict check. See #94778.
    if not session.get("_closing") and (ownership_refusal := _ensure_active_session_slot(sid, session)) is not None:
        logger.info(
            "Refusing turn for session %s at _run_prompt_submit: %s",
            session.get("session_key") or sid,
            getattr(ownership_refusal, "reason", None) or "refused")
        # No turn runs: the submit-time row stays as the send, and staged attachments stay staged.
        _settle_unstarted_turn(sid, session, claim, error=str(ownership_refusal))
        if claim is not None and claim.reason is not None:  # stopped first: settled as cancelled, not refused
            _emit("error", sid, {"message": "Turn cancelled before the agent was ready"})  # ty: ignore[unresolved-reference]  # server globals
        elif report_ownership_refusal:
            _emit("error", sid, {"message": str(ownership_refusal)})
        return None
    images: list = []
    with session["history_lock"]:
        stopped = claim is not None and claim.reason is not None
        closing = bool(session.get("_closing"))
        if closing and session.get("active_session_lease") is not held_lease:
            # Close stops waiting for this thread after a grace and then finalizes. A lease this
            # admission claimed after that finalize has no other code path that releases it; one
            # the session already held stays for close's own handoff (_settle_isolated_turn_before_close).
            _release_active_session_slot(session)
        if closing and not stopped:
            session["running"] = False
            session.pop("_turn_claim", None)
            session.pop("_submit_user_row", None)
            return None
        agent = None if stopped else session["agent"]
        if agent is not None:  # a refused turn (no agent) leaves its attachments for the retry
            consume_live = (
                image_paths is None and attached_documents is None and queued_prompt_generation is None
            )
            claimed = claim.take_attachments() if consume_live and claim is not None else None
            if image_paths is not None:
                images = list(image_paths)
            elif not consume_live:
                images = []
            elif claimed is not None:
                images = claimed  # what this prompt took at claim time; a paste since waits for the next prompt
            else:
                # Queued audio/video ride with the images; _route_turn_images splits them by kind.
                images = [*(session.get("attached_images") or ()), *(session.get("attached_media") or ())]
                session["attached_images"] = []
                session["attached_media"] = []
            turn_docs = list(session.get("attached_documents", []) if consume_live else (attached_documents or []))
            if consume_live:
                session["attached_documents"] = []
            session["_turn_attached_documents"] = turn_docs
        else:
            session.pop("_turn_attached_documents", None)
        if not stopped:
            inflight = session.get("inflight_turn")
            # A retained failed turn (see _fail_inflight_turn) is a stale leftover
            # by the time a new turn starts — replace it, never append onto it.
            if not isinstance(inflight, dict) or inflight.get("status") == "error":
                _start_inflight_turn(
                    session, text, display_kind=display_kind, display_metadata=display_metadata)
        if agent is not None:
            with contextlib.suppress(Exception):
                agent.clear_interrupt()  # not this claim's: a Stop for it cancelled the token above
    if stopped or (agent is None and claim is not None and claim.reason is not None):  # a Stop after the lock too
        _emit("error", sid, {"message": "Turn cancelled before the agent was ready"})  # ty: ignore[unresolved-reference]  # server globals
        _settle_unstarted_turn(sid, session, claim)
        return None
    if agent is None:
        # A deferred build can finish without attaching an agent (its record was replaced or closed
        # mid-build: ``agent_ready`` set, ``agent`` None, see ``_start_agent_build``).  Every turn source
        # crosses this gate, so refuse here with a retryable frame: the turn body used to dereference the
        # missing agent twice (in ``_invoke_agent`` and again in its ``finally``), which killed the turn
        # thread with ``running`` still True — the prompt vanished and the session stayed "busy" (#111531).
        reason = getattr(claim, "unready_error", None) or session.get("agent_error") or AGENT_MISSING_FOR_TURN
        logger.info("Refusing turn for session %s: no agent attached (%s)", session.get("session_key") or sid, reason)
        _emit_terminal_turn_error(
            sid, session, reason,
            error_surface=session.get("agent_error_surface") or {"layer": "runtime", "code": "agent_init_failed", "retryable": True})
        _settle_unstarted_turn(sid, session, claim, error=str(reason))
        return None
    return images, agent


def _settle_unstarted_turn(sid: str, session: dict, claim: Any, *, error: str | None = None) -> bool:
    """The one settlement of a turn that ends before its body runs (a Stop at a gate, a refusal, a failed start).
    Everything ``claim`` owns is settled BEFORE it releases ``running``, so the next turn (the caller's
    ``_drain_queued_prompt``) inherits none of it, and nothing staged since the claim is touched. Stopped (the
    claim was cancelled, even when ``error`` is passed): its attachments are dropped and its one-shot model / MoA
    undone. ``error`` (refused or failed, no Stop): its attachments go back to staging and its one-shot waits for
    the turn that runs.
    False when another claim holds ``running``; without a claim (a legacy caller) ``running`` is just released."""
    with session["history_lock"]:
        if claim is not None and session.get("_turn_claim") is not claim:
            return False
        if claim is not None and claim.reason is not None:
            error = None  # the user's Stop cancelled this claim first: it settles as cancelled, whatever else failed
        one_turn, moa = claim.take_one_shot_restores(session) if claim is not None and error is None else (None, None)
    # Outside history_lock (model switches restart the slash worker), still holding ``running``.
    if one_turn is not None:
        _restore_one_turn_model(sid, session, session.get("agent"), one_turn)
    if moa is not None:
        _restore_moa_one_shot(sid, session, moa[0])
    if (loop_tick := getattr(claim, "loop_tick", None)) is not None:
        with contextlib.suppress(Exception):  # ty: ignore[unresolved-reference]  # server globals
            loop_tick.abandon_tick()  # no reply will answer the fired /loop tick
    if (callback := getattr(claim, "terminal_callback", None)) is not None:
        try:
            callback({"status": "failed", "text": "", "error": error} if error is not None
                     else {"status": "cancelled", "text": ""})
        except Exception:
            logger.warning("hosted terminal callback failed for an unstarted turn", exc_info=True)  # ty: ignore[unresolved-reference]  # server globals
    with session["history_lock"]:
        if claim is not None:
            if error is not None:
                claim.hand_back_attachments(session)
            if claim.auto_continue is not None:
                session["_auto_continue_scheduled"] = False  # the next resume may retry the crashed turn
        # The submit-time row stays as the send; the turn's user-input mark and hosted task end with it.
        for key in ("_submit_user_row", "_turn_user_input", "_hosted_room_task"):
            session.pop(key, None)
        inflight = session.get("inflight_turn")
        if not (isinstance(inflight, dict) and inflight.get("status") == "error"):  # a failed turn stays replayable
            _clear_inflight_turn(session)  # ty: ignore[unresolved-reference]  # server globals
        _release_hosted_room_turn_slot(session)  # ty: ignore[unresolved-reference]  # server globals
        if claim is not None:
            session.pop("_turn_claim", None)
        session["running"] = False  # last: nothing this turn owned outlives its claim
        session["last_active"] = time.time()
    return True


def _restore_one_turn_model(sid: str, session: dict, agent: Any, snapshot: dict) -> None:
    """Put back the model a ``/model --once`` replaced for one turn."""
    try:
        _restore_agent_model_runtime(agent, snapshot)  # ty: ignore[unresolved-reference]  # server globals
        _restart_slash_worker(sid, session)
        _persist_live_session_runtime(session)
        _persist_live_session_system_prompt(session)
    except Exception:
        logger.debug("TUI one-turn model restore failed", exc_info=True)


def _restore_moa_one_shot(sid: str, session: dict, restore: Any) -> None:
    """Undo a /moa one-shot through the switch path: resetting model_override alone would leave the live
    client pinned to MoA after the in-place switch_model(). Restores the model the user was on. See #53444."""
    if isinstance(restore, dict):
        prev_override, prev_model, prev_provider = restore.get("override"), restore.get("model"), restore.get("provider")
        if prev_override is None:
            session.pop("model_override", None)
        else:
            session["model_override"] = prev_override
        if prev_model:
            raw = f"{prev_model} --provider {prev_provider}" if prev_provider else prev_model
            try:
                _apply_model_switch(
                    sid, session, raw, confirm_expensive_model=False, pin_session_override=bool(prev_override),
                    persist_override=False, count_switch=False)  # session-internal restore, never config.yaml
            except Exception as exc:
                logger.warning("MoA one-shot model restore failed: %s", exc, exc_info=True)  # ty: ignore[unresolved-reference]  # server globals
    elif restore is None:
        session.pop("model_override", None)
    else:
        session["model_override"] = restore


def _record_turn_marker(session: dict, text: Any, *, auto_continue: bool = True,
                        notification_category: str | None = None, claim: Any = None) -> str:
    """Write the durable crash marker; returns the session key it was written under (compression
    can rotate session_key mid-turn).  A surviving marker means the process died mid-turn.
    The key is published before the disk write so an interrupt racing startup can retire
    it; the post-write cancel check closes the inverse race (Stop landed first, no file)."""
    marker_home = _session_home(session)
    marker_key = str(session.get("session_key") or "")
    # A crash auto-continue's claim carries the attempt count (crash breaker) and the ORIGINAL prompt.
    marker_attempt, marker_text = getattr(claim, "auto_continue", None) or (0, None)
    marker_text = marker_text or text
    if isinstance(marker_text, str) and marker_text.strip():
        with session["history_lock"]:
            session["_active_turn_marker_key"] = marker_key
        record_turn_start(marker_home, marker_key, marker_text, attempts=marker_attempt,
                          auto_continue=auto_continue,
                          **({"notification_category": "diagnostic"}
                             if notification_category == "diagnostic" else {}))
        with session["history_lock"]:
            marker_cancelled = bool(session.get("_turn_cancel_requested"))
        if marker_cancelled:
            clear_turn_marker(marker_home, marker_key)
    return marker_key


@dataclasses.dataclass(slots=True)
class _TurnScopes:
    """Reset tokens for the thread/context scopes a turn binds (filled incrementally)."""

    approval: Any = None
    session_tokens: list = dataclasses.field(default_factory=list)
    # The turn's profile state (home, secrets, terminal policy, runtime scope) as ONE bind; released
    # whole after post-turn housekeeping, which still runs under the session's own profile.
    profile: Any = None


def _route_turn_images(agent, prompt: Any, attachments: list[str]) -> Any:
    """Run message for a turn with attached images, audio files and videos: native content parts
    for each kind the route takes, else path notes the agent handles in-loop (never blocking submit
    on vision calls). Decision tables: agent/image_routing.py, agent/media_input.py."""
    from tui_gateway.session_history import _build_image_ref_message
    from agent.media_input import split_media_paths
    images, audio, video = split_media_paths(attachments)
    modes = {"image": "text", "audio": "text", "video": "text"}
    try:
        from agent.image_routing import decide_image_input_mode
        from agent.media_input import decide_media_input_mode
        from hermes_cli.config import load_config as _tui_load_config
        _provider, _model = _active_image_routing_identity(agent)
        cfg = _tui_load_config()
        requested = getattr(agent, "requested_provider", "") or ""
        api_mode = getattr(agent, "api_mode", "") or ""
        modes["image"] = decide_image_input_mode(_provider, _model, cfg, requested_provider=requested)
        for kind in ("audio", "video"):
            modes[kind] = decide_media_input_mode(
                kind, _provider, _model, cfg, requested_provider=requested, api_mode=api_mode)
        if api_mode == "codex_app_server":
            modes = dict.fromkeys(modes, "text")
    except (Exception, ConfigBackendUnavailable) as _img_exc:  # health: allow BLE001 -- routing must degrade to path notes, never drop the turn
        print(f"[tui_gateway] image_routing decision failed, defaulting to text: {_img_exc}", file=sys.stderr)
    native_images = images if modes["image"] == "native" else []
    native_audio = audio if modes["audio"] == "native" else []
    native_video = video if modes["video"] == "native" else []
    text_audio = [a for a in audio if a not in native_audio]
    text_video = [v for v in video if v not in native_video]
    text_images = [i for i in images if i not in native_images]
    if native_images or native_audio or native_video:
        try:
            from agent.media_input import build_native_media_parts
            parts, skipped = build_native_media_parts(
                _media_ref_text(prompt, text_audio, text_video) if (text_audio or text_video) else prompt,
                native_images, audio_paths=native_audio, video_paths=native_video,
                video_audio=modes["audio"] == "native")
            for path, reason in skipped:
                print(f"[tui_gateway] native attachment skipped ({reason}): {path}", file=sys.stderr)
            if (notes := _media_ref_notes([p for p, _ in skipped if p in native_audio],
                                          [p for p, _ in skipped if p in native_video])) and parts:
                parts[0] = {"type": "text", "text": f"{notes}\n\n{parts[0]['text']}"}
            if any(p.get("type") != "text" for p in parts):
                if text_images:
                    parts[0] = {"type": "text", "text": _build_image_ref_message(parts[0]["text"], text_images)}
                return parts
        except Exception as _img_exc:  # health: allow BLE001 -- a failed native attach falls back to path notes
            print(f"[tui_gateway] native attach failed, falling back to text: {_img_exc}", file=sys.stderr)
    text = _media_ref_text(prompt, audio, video) if (audio or video) else prompt
    return _build_image_ref_message(text, images) if images else text


def _media_ref_notes(audio: list[str], video: list[str]) -> str:
    """Path notes for clips the model cannot take natively (the agent can hand them to a tool)."""
    return "\n".join([*(f"[The user attached an audio file at: {p}]" for p in audio),
                      *(f"[The user attached a video at: {p}]" for p in video)])


def _media_ref_text(prompt: Any, audio: list[str], video: list[str]) -> str:
    notes = _media_ref_notes(audio, video)
    text = prompt if isinstance(prompt, str) else ""
    return f"{notes}\n\n{text}" if text else f"{notes}\n\nWhat's in this attachment?"


def _route_turn_documents(
    agent,
    run_message: Any,
    docs: list[dict[str, str]],
    *,
    max_attachments: int | None = None,
    max_total_bytes: int | None = None,
) -> Any:
    """Attach staged native documents (e.g., PDFs) to *run_message* when supported by the active model,
    falling back to path notes if the model switched before submit or the file is unreadable."""
    import base64 as _b64
    import hashlib as _hashlib
    import re as _re
    from pathlib import Path as _Path
    from terminal_backends.credential_files import to_agent_visible_cache_path
    try:
        from agent.native_media_routing import decide_pdf_input_mode, supports_pdf_in_user_turns
        from hermes_cli.config import load_config as _tui_load_config
        _provider, _model = _active_image_routing_identity(agent)
        _base_url = getattr(agent, "base_url", "") or ""
        _api_mode = getattr(agent, "api_mode", "") or ""
        cfg = _tui_load_config()
        native_ok = (
            supports_pdf_in_user_turns(_provider, _model, cfg, base_url=_base_url, api_mode=_api_mode)
            and decide_pdf_input_mode(
                _provider, _model, cfg,
                requested_provider=getattr(agent, "requested_provider", ""),
                allow_network=False,
                base_url=_base_url,
                api_mode=_api_mode,
            ) == "native"
        )
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError, ConfigBackendUnavailable) as exc:
        logger.debug("prompt_turn: native PDF capability check failed; degrading to path notes: %s", exc)
        native_ok = False

    from agent.native_media_refs import MAX_NATIVE_ATTACHMENTS_PER_TURN, is_safe_native_pdf_bytes
    from tools.media_io import (
        MAX_NATIVE_MEDIA_RAW_BYTES,
        MAX_NATIVE_MEDIA_TURN_RAW_BYTES,
        is_valid_pdf_bytes,
        read_file_bounded_nofollow,
    )
    doc_parts: list[dict[str, Any]] = []
    fallback_lines: list[str] = []
    slot_cap = MAX_NATIVE_ATTACHMENTS_PER_TURN if max_attachments is None else max(0, max_attachments)
    remaining_bytes = MAX_NATIVE_MEDIA_TURN_RAW_BYTES if max_total_bytes is None else max(0, max_total_bytes)
    for item in docs:
        raw_path = str(item.get("path") or "")
        filename = str(item.get("filename") or _Path(raw_path).name or "document.pdf")
        mime_type = str(item.get("mime_type") or "application/pdf")
        file_cap = min(MAX_NATIVE_MEDIA_RAW_BYTES, remaining_bytes)
        if native_ok and raw_path and len(doc_parts) < slot_cap and file_cap > 0:
            data = read_file_bounded_nofollow(raw_path, max_bytes=file_cap)
            if data is not None and mime_type == "application/pdf" and is_valid_pdf_bytes(data):
                expected_sha = str(item.get("sha256") or "")
                verified = bool(expected_sha) and _hashlib.sha256(data).hexdigest() == expected_sha
                if verified or is_safe_native_pdf_bytes(data):
                    remaining_bytes = max(0, remaining_bytes - len(data))
                    doc_parts.append({
                        "type": "document",
                        "mime_type": mime_type,
                        "data": _b64.b64encode(data).decode("ascii"),
                        "filename": filename,
                    })
                    continue
        safe_name = _re.sub(r"[\x00-\x1f\x7f\[\]]+", " ", filename).strip() or "document.pdf"
        visible_path = to_agent_visible_cache_path(raw_path, host_spill=True) if raw_path else ""
        loc = visible_path or "unavailable in this sandbox"
        fallback_lines.append(f"[Attached document: {safe_name} ({loc})]")

    if fallback_lines:
        fallback_note = "\n".join(fallback_lines)
        if isinstance(run_message, list):
            from agent.media_input import VIDEO_GROUP_LABEL_PREFIX
            first = run_message[0] if run_message and isinstance(run_message[0], dict) else None
            if (
                first is not None
                and first.get("type") == "text"
                and isinstance(first.get("text"), str)
                and not first["text"].startswith(VIDEO_GROUP_LABEL_PREFIX)
            ):
                run_message = [{**first, "text": f"{fallback_note}\n\n{first['text']}"}, *run_message[1:]]
            else:
                run_message = [{"type": "text", "text": fallback_note}, *run_message]
        else:
            run_message = _prepend_note(run_message, fallback_note)
    if not doc_parts:
        return run_message
    if isinstance(run_message, list):
        from agent.native_media_refs import insert_parts_before_video_groups
        return insert_parts_before_video_groups(run_message, doc_parts)
    text_part = [{"type": "text", "text": str(run_message)}] if str(run_message or "").strip() else []
    return [*text_part, *doc_parts]


def _start_turn_voice() -> tuple[Any, bool]:
    """Arm voice-mode turn audio; ``(tts_queue, thinking_started)``.  ``_tts_stream_begin``
    goes first: cutting a still-speaking previous turn IS this turn's barge-in, so it must
    latch before the caller consumes the latch."""
    tts_queue = _tts_stream_begin()
    if not _voice_mode_enabled():
        return tts_queue, False
    if _voice_cfg_dict().get("barge_in", True):
        _arm_full_duplex_listener()
    try:
        from speech.voice.mode import is_audio_output_active, start_thinking_sound

        def _thinking_should_play() -> bool:
            if is_audio_output_active():
                return False
            try:
                from hermes_cli.voice import is_continuous_active
                return not is_continuous_active()
            except Exception:
                return True
        return tts_queue, start_thinking_sound(should_play=_thinking_should_play)
    except Exception:
        return tts_queue, False


def _commit_turn_history(
    session: dict, result: dict, history: list, history_version: int) -> str | None:
    """Write the agent's messages back to session history; returns a client warning or None.
    If history_version moved mid-turn, the only tolerated mutation is a gateway-inserted
    pivot marker (compare content, not indices: ``_append_model_switch_marker`` strips prior
    markers in place); any other desync is surfaced, never dropped."""
    with session["history_lock"]:
        current_version = int(session.get("history_version", 0))
        if current_version == history_version:
            session["history"] = result["messages"]
            session["history_version"] = history_version + 1
            return None
        # History mutated externally during the turn. Check if the only mutation was a pivot marker the
        # gateway itself inserted mid-turn (#76870). If so the agent output is still valid — merge it into
        # the current history that now contains the marker. A personality change counts here too: unlike a
        # model switch it has no pending queue, so `/personality` during a running turn lands immediately
        # and used to read as a genuine desync, dropping the finished turn (#82756).
        # _append_model_switch_marker strips prior markers in-place then appends a new one, so the delta is
        # NOT a simple tail-slice — we must compare content, not indices.
        current_history = list(session["history"])
        history_no_markers = [e for e in history if not _is_pivot_marker(e)]
        current_no_markers = [e for e in current_history if not _is_pivot_marker(e)]
        if current_no_markers == history_no_markers and any(
                _is_pivot_marker(e) for e in current_history):
            # Auto-compression can leave the result shorter than the turn-start history.
            msgs = result["messages"]
            new_messages = msgs[len(history):] if len(msgs) > len(history) else list(msgs)
            session["history"] = current_history + new_messages
            session["history_version"] = current_version + 1
            return None
        print(
            f"[tui_gateway] prompt.submit: history_version mismatch "
            f"(expected={history_version} current={current_version}) — "
            f"agent output NOT written to session history",
            file=sys.stderr)
        return (
            "History changed during this turn — the response above is visible "
            "but was not saved to session history.")


def _result_status(result: dict) -> str:
    return (
        "interrupted" if result.get("interrupted")
        else "error" if result.get("error") else "complete")


def _turn_outcome(result: Any, error_surface: dict | None = None) -> tuple[Any, str, str | None]:
    """Reduce a run_conversation result to ``(raw_text, status, last_reasoning)``."""
    if not isinstance(result, dict):
        return str(result), "complete", None
    raw = result.get("final_response", "")
    status = _result_status(result)
    # No visible response AND a real error: the assistant slot carries a plain account of the
    # failure (title from ``error_surface``, raw provider detail on a ``Details:`` line, next
    # step) rather than the bare provider body.  An empty successful turn still renders as empty.
    if (not raw) and result.get("error") and (result.get("failed") or result.get("partial")):
        raw = turn_error_text(result.get("error"), error_surface)
    # "Operation interrupted: waiting for model response (…)" is cancellation
    # metadata, not assistant prose (gateway/run.py and ACP suppress it too).
    # "Operation interrupted: waiting for model response (…)" is cancellation metadata, not assistant prose.
    # gateway/run.py and the ACP adapter already suppress this sentinel; without this the desktop paints it
    # as the agent's reply whenever a stop/steer lands mid-request (#7921).
    if status == "interrupted" and isinstance(raw, str) and raw.strip().startswith(
            INTERRUPT_WAITING_FOR_MODEL_PREFIX):
        raw = ""
    lr = result.get("last_reasoning")
    last_reasoning = lr.strip() if isinstance(lr, str) and lr.strip() else None
    return raw, status, last_reasoning


def _goal_followup_after_turn(
    sid: str, session: dict, result: Any, status: str, raw: Any, *, user_message: Any = "") -> str | None:
    """/goal continuation (mirrors gateway/run._post_turn_goal_continuation): the prompt to
    chain once ``running`` is released, or None.  Compression failures are never judge
    input: the error text is not work toward the goal, and judging it spends a turn."""
    goal_followup = None
    compression_exhausted = bool(isinstance(result, dict) and result.get("compression_exhausted"))
    try:
        recovery_prompt, recovery_notice = _plan_goal_compression_recovery(
            session, result, status=status, raw=raw)
        if recovery_notice:
            from gateway.warning_notifications import render_notification
            render_notification(
                lambda: _emit("status.update", sid, {"kind": "goal", "text": recovery_notice}),
                platform="tui", user_config=getattr(session.get("agent"), "_notification_config", None))
        goal_followup = recovery_prompt or None
    except Exception as _goal_recovery_exc:
        _hook_failure("goal compression recovery", _goal_recovery_exc)
    if compression_exhausted or not _is_successful_goal_turn(result, status, raw):
        return goal_followup
    try:
        if session.get("session_key") and (goal_mgr := _active_goal_manager(session, judging=True)) is not None:
            from hermes_cli.goals import count_active_delegations, judge_on_agent_route
            # The internal queue projection also travels through the isolated compute host.
            if isinstance(user_message, tuple):
                parts = [text for stamp, text in user_message
                         if not goal_mgr.awaiting_user() or goal_mgr.state.accepts_reply_at(stamp)]
                user_message = _ac_batch_text(parts)  # ty: ignore[unresolved-reference]  # server globals
            user_message = _coerce_message_text(user_message, image_urls=False)  # ty: ignore[unresolved-reference]
            # Live subagents hold the goal; background processes are never a goal input (CLI/gateway rule).
            with judge_on_agent_route(session.get("agent")), goal_mgr.unless_replaced():
                decision = goal_mgr.evaluate_after_turn(
                    raw, user_initiated=bool(user_message), user_message=user_message,
                    active_delegations=count_active_delegations(getattr(session.get("agent"), "session_id", None)))
                if goal_mgr.superseded:
                    decision = goal_mgr.continue_after_edit(decision) or decision
            if goal_mgr.superseded:
                return None
            if verdict_msg := decision.get("message") or "":
                _emit("status.update", sid, {"kind": "goal", "text": verdict_msg})
            if decision.get("should_continue") and (
                cont_prompt := decision.get("continuation_prompt") or ""):
                goal_followup = cont_prompt
    except Exception as _goal_exc:
        _hook_failure("goal continuation hook", _goal_exc)
    return goal_followup


def _after_complete_turn(sid: str, session: dict, st: _TurnRun, raw: Any) -> None:
    """Hooks for a ``complete`` turn: /loop tick evaluation, pending title, voice fallback."""
    try:
        from hermes_cli.loops import LoopManager
        loop_sid_key = session.get("session_key") or ""
        if loop_sid_key:
            loop_mgr = LoopManager(session_id=loop_sid_key)
            loop_state = loop_mgr.state
            if loop_state is not None and loop_state.awaiting_response:
                from hermes_cli.goals import judge_on_agent_route
                with judge_on_agent_route(session.get("agent")):
                    loop_decision = loop_mgr.complete_tick(raw if isinstance(raw, str) else "")
                if loop_msg := loop_decision.get("message") or "":
                    _emit("status.update", sid, {"kind": "loop", "text": loop_msg})
    except Exception as _loop_exc:
        _hook_failure("loop completion hook", _loop_exc)
    # Apply pending_title now that the DB row exists — in the session-owned profile store.
    if _pending := session.get("pending_title"):
        _session_key = session.get("session_key") or sid
        try:
            with _session_db(session) as _pdb, _persistence_for(_pdb) as persistence:
                if persistence is not None and persistence.sessions.set_title(_session_key, _pending):
                    session["pending_title"] = None
        except ValueError as exc:
            # Invalid/duplicate title — non-retryable, drop it; auto-title takes over.
            session["pending_title"] = None
            logger.info("Dropping pending title for session %s: %s", _session_key, exc)
        except Exception:
            pass  # transient DB failure — keep pending_title for retry
    # Voice fallback when the streaming pipeline couldn't start (tts_queue already spoke
    # everything otherwise); barge-aware.
    if st.tts_queue is None and isinstance(raw, str) and raw.strip() and _voice_tts_enabled():
        try:
            from agent.memory_provider import spawn_context_thread
            spawn_context_thread(_speak_text_with_barge, name="voice-tts-fallback", args=(raw,)).start()
        except ImportError:
            logger.warning("voice TTS skipped: hermes_cli.voice unavailable")
        except Exception as e:
            logger.warning("voice TTS dispatch failed: %s", e)


def _dispatch_followup_turn(rid, sid: str, session: dict, prompt: Any, what: str, *,
                            on_done=None, on_error=None) -> None:
    """Chain one follow-up turn (caller set ``running``); on failure run ``on_error``, log,
    release ``running`` while it is still the caller's claim (``_notif_release_claim``)."""
    claim = session.get("_turn_claim")
    try:
        _emit("message.start", sid)
        _run_prompt_submit(rid, sid, session, prompt)
        if on_done is not None:
            on_done()
    except Exception as exc:
        if on_error is not None:
            on_error()
        _hook_failure(what, exc)
        _notif_release_claim(session, claim)


def _run_post_turn_followups(
    rid, sid: str, session: dict, result: Any, goal_followup: str | None) -> None:
    """Chain whatever should run after ``running`` was released.  Order: a mid-turn user
    prompt wins over every auto follow-up (drain it, skip the rest); a leftover /steer is
    requeued first so it isn't dropped; then goal continuation, then completion
    notifications.  Each nested submit re-checks ``running`` under the lock."""
    steer = result.get("pending_steer") if isinstance(result, dict) else None
    if isinstance(steer, str) and steer.strip():
        with session["history_lock"]:
            _enqueue_prompt(session, steer, session.get("transport"))
    if _drain_queued_prompt(rid, sid, session):
        return
    if goal_followup:
        with _session_turn_admission(session) as admitted:
            if not admitted or session.get("running"):
                return  # user already sent something — their turn wins
            if session.get("_turn_cancel_requested"):
                return  # the user pressed Stop; the goal resumes after their next prompt
            session["running"] = True
            # _dispatch_followup_turn's failure release frees only this claim.
            session["_turn_claim"] = TurnClaim()  # ty: ignore[unresolved-reference]  # synthesized: no user one-shots
        _dispatch_followup_turn(rid, sid, session, goal_followup, "goal continuation dispatch")
    # Safety net for completion events that arrived mid-turn.  Ownership is positive-proof
    # and compression-chain aware (same fail-closed gate as the poller): session B must
    # not consume session A's event.  Unclaimable events are requeued for the poller.
    try:
        from terminal_backends.process_registry import process_registry
        # _release_turn_scopes / _post_turn_housekeeping have released the worker's runtime scopes. Queue ownership,
        # notification policy and nested dispatch still belong to this session.
        from agent.completion_notices.awaiting import drained_for
        from agent.completion_notices.rendering import format_process_notification, should_surface_notification
        key = session.get("session_key", "")
        owns = lambda e: process_registry._owns_event(
            e, key, lambda evt: _session_owns_notification_event(sid, session, evt), e.get("type") == "async_delegation")
        # Every dequeued event's owner — this session's and any other session's — stays held until the foreign events
        # are requeued and ours are routed, so the reapers never see an owner whose notice is in nobody's hands.
        with _session_profile_runtime_scope(session), drained_for(process_registry, owns) as mine:
            deferred = []
            _notif_handle_ready(
                sid, session, [evt for evt in mine if should_surface_notification(evt)],
                session.setdefault("_notification_emitted", set()), process_registry,
                format_process_notification, deferred, owned=True)
            for event in deferred:
                process_registry.completion_queue.put(event)
    except Exception as _drain_exc:
        _hook_failure("completion queue drain", _drain_exc)


@dataclasses.dataclass(slots=True)
class _TurnRun:
    """Shared state of one turn thread.  ``agent`` is bound eagerly so except/finally always
    have one; ``error_retained`` makes the finally keep the failed inflight snapshot for
    resume replay; ``error_detail`` is the "tui turn finished" failure cause."""

    agent: Any
    one_turn_restore: Any
    terminal_callback: Any
    receipt_committed: bool
    scopes: _TurnScopes = dataclasses.field(default_factory=_TurnScopes)
    result: Any = None  # read after the finally for leftover /steer
    tts_queue: Any = None
    thinking_started: bool = False
    history: list = dataclasses.field(default_factory=list)
    history_version: int = 0
    compression_count: int | None = None
    run_kwargs: Any = None
    # The submit/accept/drain row this turn adopted (``_adopt_submit_user_row``): the durable address
    # of the user row the turn owns, so turn end can stamp it by id rather than by its text.
    submit_row: Any = None
    error_retained: bool = False
    error_detail: str = ""
    prompt_text: str = ""
    routed_attachments: list[str] = dataclasses.field(default_factory=list)
    marker_key: str = ""
    receipt_attempted: bool = False


def _adopt_out_of_band_turns(session: dict) -> None:
    """Fold turns another surface appended to this session (Telegram reply, cron run) into the model-facing
    history before the turn snapshots it. The desktop already repaints them from the DB (#86588); without
    this the next prompt still ran on the in-memory history and the model never saw them (#42962).
    Foreign rows are the active rows between the highest ``_row_id`` the agent's own flushes stamped onto
    the in-memory messages (``sync_flushed_message_markers``; a local compaction re-stamps them too) and
    this turn's own user row, which ``_persist_submit_user_row`` already wrote (#111868). When a foreign
    row is a compaction summary the other surface rewrote the transcript under us, so the in-memory history
    is stale from the root and is re-hydrated from the DB the way ``session.resume`` does. Nothing stamped
    yet (seeded branch before its first turn) means nothing to adopt; a cold resume arrives stamped — but a
    record whose list was rebuilt from provider-format messages carries no stamp at all, so the row-id
    boundary cannot key on anything and the store-ahead fallback takes over (#81951)."""
    with session["history_lock"]:
        history, version = list(session.get("history") or ()), int(session.get("history_version", 0))
    seen = max((rid for m in history if isinstance(m, dict) and (rid := _message_row_id(m)) is not None),
               default=None)
    ceiling = _message_row_id(session.get("_submit_user_row") or {})

    def _below_ceiling(rid) -> bool:
        return isinstance(rid, int) and (ceiling is None or rid < ceiling)
    if seen is None:
        _adopt_store_tail_without_row_ids(session, history, version, _below_ceiling)
        return

    def _foreign(rid) -> bool:
        return _below_ceiling(rid) and rid > seen
    # Keyset probe first: the common turn has nothing to adopt and must not pay a full transcript decode.
    # Address the live session, not session_key: a rotation moves the tip mid-session, so the parent
    # holds none of the foreign rows (Telegram reply, cron) this function exists to adopt and the model
    # silently never sees them (#123545).
    from persistence.conversation.messages import TranscriptRead
    with _session_db(session) as db, _persistence_for(db) as persistence:
        try:
            newer = persistence.messages.read_transcript(
                _submit_row_target_key(session), TranscriptRead(after_id=seen)) if persistence is not None else ()
        except Exception:
            logger.debug("out-of-band history probe failed; turn runs on the in-memory history", exc_info=True)
            return
    newer = [row for row in newer if _foreign(row.id)]
    if not newer:
        return
    rewritten = any(row.compressed_summary for row in newer)
    rows = _load_durable_truncation_history(session, repair_alternation=rewritten) or []
    keep = _below_ceiling if rewritten else _foreign
    tail = canonicalize_replay_history([m for m in rows if keep(_message_row_id(m))])
    if not tail:
        return
    with session["history_lock"]:
        if int(session.get("history_version", 0)) != version:
            return  # /compress, a rewind or a pivot marker landed meanwhile; the next turn re-derives
        session["history"] = tail if rewritten else history + tail
        session["history_version"] = version + 1


def _adopt_store_tail_without_row_ids(session: dict, history: list, version: int, below_ceiling) -> None:
    """Catch a live record up with the store when its in-memory messages carry NO durable ``_row_id``.

    ``_adopt_out_of_band_turns`` keys off the highest ``_row_id`` in memory; a record whose list was
    rebuilt from provider-format messages (the unstamped shape ``_resolve_truncate_row_id`` heals for
    rewind — #82959) carries none. A writer in ANOTHER process (the messaging gateway appending to the
    same session while the desktop's serve record holds it) was then silently dropped and the next
    provider request truncated to the early snapshot while the UI showed the full transcript (#81951).

    With no row ids there is no boundary to key on, so adoption is gated on proof instead: the durable
    lineage (below this turn's own user row, which ``_persist_submit_user_row`` already wrote and the turn
    appends itself) must be STRICTLY longer and its head must equal the in-memory view entry for entry.
    A diverged view (prefix mismatch, e.g. a rewind that has not landed locally), a store that is not
    ahead (an unflushed local tail is the fresher record) and an empty in-memory history (no head to
    prove against) are left alone.

    A compaction by another surface is the one rewrite that is NOT an append: the store then holds a
    ``_compressed_summary`` row the in-memory view has never seen, so the view is stale from the root and
    is re-hydrated from the DB like the stamped path does — a positional check alone would keep it because
    the compacted store is shorter.
    """
    rows = [m for m in _load_durable_truncation_history(session, repair_alternation=True) or []
            if below_ceiling(_message_row_id(m))]
    if not history:
        return
    known = {m.get("content") for m in history if isinstance(m, dict) and m.get("_compressed_summary")}
    if any(m.get("_compressed_summary") and m.get("content") not in known for m in rows):
        tail = canonicalize_replay_history(rows)
        with session["history_lock"]:
            if tail and int(session.get("history_version", 0)) == version:
                session["history"] = tail
                session["history_version"] = version + 1
        return
    if len(rows) <= len(history):
        return
    if not all(isinstance(mem, dict) and mem.get("role") == stored.get("role")
               and mem.get("content") == stored.get("content")
               for mem, stored in zip(history, rows)):
        return
    tail = canonicalize_replay_history(rows[len(history):])
    if not tail:
        return
    with session["history_lock"]:
        if int(session.get("history_version", 0)) != version:
            return  # a local rewrite landed meanwhile; the next turn re-derives
        session["history"] = history + tail
        session["history_version"] = version + 1


def _install_has_prior_sessions(session: dict) -> bool:
    """True when this install already has session rows beyond the current one.

    Mirrors ``gateway.session.SessionStore.has_any_sessions`` (the messaging
    first-contact gate): ``_run_prompt_submit`` persists the session's own row
    before the turn runs (``_ensure_session_db_row``), so a fresh install on
    its first-ever message holds exactly one row.
    """
    try:
        with _session_db(session) as db, _persistence_for(db) as persistence:
            return persistence is not None and persistence.sessions.count_at_least(2)
    except Exception:
        logger.debug("session count probe failed for first-contact check", exc_info=True)
        return False


def _stage_first_contact_onboarding_note(session: dict, agent, history_empty: bool) -> None:
    """Stage the install's first-message onboarding note for THIS turn (#82750).

    The messaging gateway appends the consent-gated profile-build directive to
    the very first message ever (``_hmwa_first_contact_notes``); the
    TUI/Desktop surface never did, so a fresh install's first Desktop chat
    skipped the opt-in profile flow entirely. Stage the same note through
    ``agent._gateway_turn_context_notes`` — consumed by
    ``agent.turn_context`` on the user message — never the ephemeral system
    prompt, which must stay byte-stable for the conversation (prompt-cache
    invariant). Fires at most once per install: the directive path persists
    ``onboarding.seen.profile_build_offered`` before the turn runs.
    """
    try:
        from agent.onboarding import first_contact_turn_note
        from hermes_cli.config import load_config as _load_onboarding_config
        from hermes_constants import get_hermes_home

        note = first_contact_turn_note(
            _load_onboarding_config() or {},
            get_hermes_home() / "config.yaml",
            session_history_empty=history_empty,
            install_has_prior_sessions=_install_has_prior_sessions(session),
            onboarding_run_active="setup_beat" in (getattr(agent, "valid_tool_names", None) or ()),
        )
        if not note:
            return
        prior = getattr(agent, "_gateway_turn_context_notes", "") or ""
        agent._gateway_turn_context_notes = f"{prior}\n\n{note}" if prior else note
    except Exception:
        logger.debug("first-contact onboarding note failed", exc_info=True)


def _sync_agent_daybreak(agent) -> None:
    """``agent.daybreak`` for this turn, read inside the turn's profile scope once the final agent is selected,
    so a build that raced a flip, a model switch and a compute-host child all take the saved value. Only the
    owner's own surfaces carry it (agent.session_source.DAYBREAK_SOURCES): OpenAI allows no third-party use."""
    from agent.session_source import DAYBREAK_SOURCES
    if agent is not None:
        agent.daybreak = (getattr(agent, "platform", None) in DAYBREAK_SOURCES
                          and (_load_cfg().get("agent") or {}).get("daybreak") is True)


def _prepare_turn_input(sid: str, session: dict, st: _TurnRun, text: Any, images: list[str],
                        display_metadata: dict | None = None):
    """Bind scopes, sync the agent, snapshot history, build the run message; returns
    ``(prompt, run_message, persist_run_message, cols, streamer)`` or None when @-expansion was
    refused. ``persist_run_message`` is the same message without the model-only reply framing.
    Scopes fill field by field so a failure midway still leaves every bound token for the
    finally; the profile's terminal policy is bound too (a failed install leaves a
    fail-closed refusal scope).  The config-model sync is skipped under a /model --once
    override (not pinned as model_override, the sync would clobber it); a model picked
    mid-turn is applied first so the explicit pick wins over a config change."""
    from approval.context import set_current_session_key
    scopes = st.scopes
    scopes.approval = set_current_session_key(session["session_key"])
    scopes.session_tokens = _set_session_context(session["session_key"], ui_session_id=sid)
    # Profile turn: that profile's home + secrets + terminal policy. Launch-profile turn: unscoped in a
    # single-profile process; once multiplexing is active (#68559 / #107422 residual) its OWN scope,
    # built from the env frozen at activation — get_secret() fails closed then, so an unscoped default
    # member's hosted-room turn otherwise died with UnscopedSecretError, and ambient TERMINAL_* a
    # secondary context poisoned must never become the launch turn's authority.
    scopes.profile = _profile_runtime_scope_tokens(session.get("profile_home"))
    # The sudo password callback is thread-local: without re-wiring here, sudo prompts
    # fall through to /dev/tty and hang the headless gateway (re-run is a no-op).
    _wire_callbacks(sid)
    if not st.one_turn_restore:
        # Skip the config-model sync while a /model --once override is active: the once-model is
        # intentionally not pinned as a session model_override (it must not persist), so without this guard
        # the sync would see "agent model != config model" and clobber the once-override back to the config
        # model before the turn runs (#29923 review defect). Any config.yaml change is adopted on the NEXT
        # turn, after the finally-restore below.
        _apply_pending_model_switch(sid, session)
        _sync_agent_model_with_config(sid, session)
        _sync_agent_compression_with_config(sid, session)
    _sync_agent_fallback_with_config(sid, session)  # chain added after the chat opened reaches this turn
    _sync_bot_capabilities(sid, session)  # Bot Chat: adopt Settings->Capabilities edits
    user_device_sidecar.sync_agent(sid, session, lambda: _rebuild_for_user_device(sid, session))
    _adopt_out_of_band_turns(session)
    st.agent = agent = session["agent"]
    _sync_agent_daybreak(agent)
    # Snapshot after the model sync: a deferred switch's history mutation belongs to this turn.
    with session["history_lock"]:
        st.history = list(session["history"])
        st.history_version = int(session.get("history_version", 0))
    # Install-first-message onboarding (#82750): gateway parity for the TUI/Desktop
    # surface — no-op unless this is the install's very first message ever.
    _stage_first_contact_onboarding_note(session, agent, not st.history)
    _stage_onboarding_turn_note(sid, agent, not st.history)
    cwd = _session_cwd(session)
    _register_session_cwd(session)
    cols = session.get("cols", 80)
    streamer = make_stream_renderer(cols)
    from agent.native_media_refs import (
        attach_native_media_parts,
        collect_turn_native_media_split,
        consume_staged_native_media,
        mask_handled_file_refs,
        merge_masked_context_expansion,
    )
    prompt = text
    native_av_paths: list[str] = []
    native_media_parts: list[dict[str, Any]] = []
    native_media_notes: list[str] = []
    handled_media_spans: set[tuple[int, int]] = set()
    if isinstance(prompt, str) and ("@file:" in prompt or "@url:" in prompt):
        native_av_paths, native_media_parts, native_media_notes, handled_media_spans = collect_turn_native_media_split(
            agent, session, prompt, cwd, own_home=session.get("profile_home") or None)
    if isinstance(prompt, str) and "@" in prompt:
        ref_prompt = mask_handled_file_refs(prompt, handled_media_spans) if handled_media_spans else prompt
        if "@" in ref_prompt:
            from agent.compaction.host_views import compaction_config_of
            from agent.context_references import preprocess_context_references
            from agent.model_metadata import get_model_context_length
            ctx_len = get_model_context_length(
                getattr(agent, "model", "") or _resolve_model(),
                base_url=getattr(agent, "base_url", "") or "",
                api_key=getattr(agent, "api_key", "") or "",
                provider=getattr(agent, "provider", "") or "",
                config_context_length=compaction_config_of(agent).config_context_length)
            ctx = preprocess_context_references(
                ref_prompt, cwd=cwd, allowed_root=cwd, context_length=ctx_len)
            if ctx.blocked:
                _emit(
                    "error", sid, {"message": "\n".join(ctx.warnings) or "Context injection refused."})
                return None
            prompt = (
                merge_masked_context_expansion(prompt, ref_prompt, ctx.message)
                if handled_media_spans else ctx.message
            )
    if handled_media_spans:
        consume_staged_native_media(session, text, handled_media_spans)
    st.prompt_text = prompt if isinstance(prompt, str) else ""
    all_route_attachments = [*images, *native_av_paths]
    st.routed_attachments = all_route_attachments
    run_message: Any = _route_turn_images(agent, prompt, all_route_attachments) if all_route_attachments else prompt
    with session["history_lock"]:
        docs = list(session.pop("_turn_attached_documents", []))
    if docs:
        from agent.model_metadata_token_memo import _b64_payload_len
        from agent.native_media_refs import MAX_NATIVE_ATTACHMENTS_PER_TURN
        from tools.media_io import MAX_NATIVE_MEDIA_TURN_RAW_BYTES
        used_raw_bytes = sum((_b64_payload_len(p) * 3) // 4 for p in native_media_parts if isinstance(p, dict))
        run_message = _route_turn_documents(
            agent,
            run_message,
            docs,
            max_attachments=max(0, MAX_NATIVE_ATTACHMENTS_PER_TURN - len(native_media_parts)),
            max_total_bytes=max(0, MAX_NATIVE_MEDIA_TURN_RAW_BYTES - used_raw_bytes),
        )
    persist_base = run_message
    if native_media_parts:
        persist_base = attach_native_media_parts(run_message, native_media_parts, [])
        run_message = attach_native_media_parts(run_message, native_media_parts, native_media_notes)
    from agent.notification_presentation import event_presentation_muted
    if not event_presentation_muted("message.delta", sid):
        st.tts_queue, st.thinking_started = _start_turn_voice()
    # Per-turn API-message notes: barge mid-speech, reactions, HUD surface (per-turn state
    # that must not touch the byte-stable system prompt).
    from speech.synthesis.streaming import SPEECH_INTERRUPTED_NOTE, take_speech_interrupted
    if take_speech_interrupted():
        run_message = _prepend_note(run_message, SPEECH_INTERRUPTED_NOTE)
        persist_base = _prepend_note(persist_base, SPEECH_INTERRUPTED_NOTE)
    reaction_notes = _pending_reaction_notes(session)  # ty: ignore[unresolved-reference]
    run_message = _prepend_note(run_message, reaction_notes)
    # The model-only reply framing and internal native-media guidance hints must never reach the
    # database: capture the message as it stood before the quote note so audio/video turns (which
    # persist the model's own message) keep the user's words. The surface note below applies to both forms.
    persist_run_message = _prepend_note(persist_base, reaction_notes)
    # Framed through the reply helper directly, not the dynamically bound `_prepend_note`: `ty`
    # cannot see the module globals this body is rebound onto, and the helper already prepends a
    # note to either a string or a content-parts list.
    from agent.reply_quote import REPLY_METADATA_KEY, with_reply_context
    run_message = with_reply_context(run_message, (display_metadata or {}).get(REPLY_METADATA_KEY))
    # auxiliary.voice_chat route + the spoken-reply note (agent/voice_turn_route.py); a live-voice
    # delegation takes only the voice reasoning (it keeps the session's model and its own note)
    agent._voice_turn_pending = agent._spoken_reply_pending = bool(session.pop("voice_turn", False))
    # A live-voice delegation is a fact of THIS turn's envelope (methods_prompt binds it); an internal turn has none.
    from session_rules.voice_transcripts import VOICE_TRANSCRIPT_METADATA_KEY
    spoken = (display_metadata or {}).get(VOICE_TRANSCRIPT_METADATA_KEY)
    agent._voice_reasoning_only_pending = isinstance(spoken, str)
    agent._voice_live_transcript = spoken if isinstance(spoken, str) else ""
    agent._voice_aside_pending = session.pop("voice_aside", None)
    from agent.turn_surface_tools import mark_hud_turn
    mark_hud_turn(agent, bool(session.pop("hud_turn", False)))
    hud_note = _hud_surface_note(session, spoken)
    return (prompt, _prepend_note(run_message, hud_note), _prepend_note(persist_run_message, hud_note),  # ty: ignore[unresolved-reference]
            cols, streamer)


def _invoke_agent(
    sid: str, session: dict, st: _TurnRun, prompt: Any, run_message: Any, streamer,
    images: list[str], display_kind: str | None, display_metadata: dict | None,
    turn_author: dict | None = None, text: Any = None, persist_run_message: Any = None,
    wire_turn_id: str | None = None) -> None:
    """Wire the streaming callbacks and run the conversation into ``st.result``.
    ``text`` is the turn's raw submit, matched against the row staged by prompt.submit."""
    agent = st.agent
    st.compression_count = _compression_count(agent)
    # Bot Chat mirrors gateway.stream_consumer: deltas are withheld while the reply could still
    # be a bare silence marker ("NO"->"NO_REPLY") or its last line a closing one
    # ("Paris.\n\nNO"), so a marker is never shown or spoken (the client keeps streamed text
    # when message.complete is "").
    from gateway.response_filters import SilenceMarkerStreamHold
    hold = SilenceMarkerStreamHold() if _is_bot_mode_session(session) else None

    def _stream(delta):
        if getattr(agent, "_mute_notification_reply", False):
            return
        if hold is not None and isinstance(delta, str):
            delta = hold.feed(delta)
            if not delta:
                return
        _emit_delta(delta)

    def _emit_delta(delta):
        with session["history_lock"]:
            _append_inflight_delta(session, delta)
        payload = {"text": delta}
        if streamer and (r := streamer.feed(delta)) is not None:
            payload["rendered"] = r
        if st.tts_queue is not None and isinstance(delta, str):
            st.tts_queue.put(delta)
        _emit("message.delta", sid, payload)

    # Interim assistant text (commentary beside tool calls, pre-nudge final answer) is sealed
    # by the desktop as its own segment instead of being lost to message.complete.
    def _interim_assistant_cb(text: str, *, already_streamed: bool = False) -> None:
        if getattr(agent, "_mute_notification_reply", False):
            return
        _emit("message.interim", sid, {"text": text, "already_streamed": already_streamed})
    agent.interim_assistant_callback = (
        _interim_assistant_cb if _load_interim_assistant_messages() else None)
    # A synthesized turn is typed at turn START so a crash persist writes a timeline event,
    # not a raw user bubble; the post-turn stamp is the fallback for an older agent.
    from tui_gateway.session_history import _persist_turn_message
    # Audio/video turns persist the model's own message; frame the durable row from the pre-reply
    # form so the quote note never leaks into the transcript.
    persisted_run_message = run_message if persist_run_message is None else persist_run_message
    persist_attachments = list(getattr(st, "routed_attachments", None) or images)
    st.run_kwargs = run_kwargs = {
        "conversation_history": list(st.history),
        "stream_callback": _stream,
        "persist_user_message": (
            _persist_turn_message(prompt, persist_attachments, persisted_run_message)
            if (persist_attachments or (isinstance(prompt, str) and isinstance(persisted_run_message, list))) else prompt)}
    try:
        run_params = inspect.signature(agent.run_conversation).parameters
    except (TypeError, ValueError):
        run_params = {}
    if "task_id" in run_params:
        run_kwargs["task_id"] = session["session_key"]
    if display_kind and "persist_user_display_kind" in run_params:
        run_kwargs["persist_user_display_kind"] = display_kind
    if display_metadata and "persist_user_display_metadata" in run_params:
        run_kwargs["persist_user_display_metadata"] = display_metadata
    if (wire_turn_id and display_kind in PRODUCER_NOTICE_DISPLAY_KINDS
            and "persist_user_message_uid" in run_params):
        # A background completion's stored user row carries the wire turn id its
        # message.start did, so Desktop's hydrate-then-replay finds one identity.
        run_kwargs["persist_user_message_uid"] = wire_turn_id
    if turn_author and "turn_author" in run_params:
        run_kwargs["turn_author"] = turn_author
    if "prelude" in run_params:
        from agent.onboarding_session import onboarding_prelude
        prelude = onboarding_prelude(agent, st.history)
        if prelude is not None:
            run_kwargs["prelude"] = prelude
    st.submit_row = _adopt_submit_user_row(
        session, agent, run_kwargs["persist_user_message"], text)
    # Live-rename hook: auto-titling fires inside the turn prologue.
    _title_key = session.get("session_key") or sid
    agent._on_session_title = lambda t, _src, _k=_title_key: _emit(
        "session.title", sid, {"session_id": _k, "title": t})
    _usage_stop, _usage_thread = _start_usage_ticker(sid, agent)
    try:
        from agent.notification_presentation import notification_turn, event_presentation_muted
        device_token = user_device_sidecar.bind(sid, str(session.get("session_key") or ""), session.get("transport"))
        try:
            with notification_turn(agent, muted=event_presentation_muted("message.delta", sid), session_id=sid):
                st.result = agent.run_conversation(run_message, **st.run_kwargs)
                # A held last line that never became a marker is part of the reply: deliver it.
                if hold is not None and (rest := hold.finish()) and not getattr(agent, "_mute_notification_reply", False):
                    _emit_delta(rest)
        finally:
            user_device_sidecar.release(device_token)
    finally:
        # Stop AND join before anything emits: a tick surviving past message.complete would
        # roll the client's usage back to a stale snapshot (unbounded join: same worst case).
        _usage_stop.set()
        _usage_thread.join()


def _turn_owned_user_row(session: dict, st: _TurnRun, text: Any) -> tuple[str, int] | None:
    """``(owning session id, row id)`` of the user row THIS turn owns, or None when it has none.

    The row adopted at turn start is the authority: it was written by this turn's own submit / busy
    accept / drain and recorded the session it was written under (``_write_submit_user_row``), and a
    mid-turn rotation cannot invalidate that key. The turn's own flush (``result["messages"]``, the
    transcript the agent just persisted) is the fallback for an agent whose row the gateway did not
    write. NEVER a content match against the store: a second prompt with the same text can be queued
    for its own turn, and stamping it would overwrite its quote and clear its queue marker.
    """
    owner = str(getattr(st.agent, "session_id", None) or session.get("session_key") or "")
    staged = st.submit_row
    if isinstance(staged, dict) and isinstance(staged.get("_row_id"), int):
        # The session id recorded by the write that produced the row (a rotation may have moved ours).
        return str(staged.get(_SUBMIT_ROW_SESSION_KEY) or owner), staged["_row_id"]
    messages = st.result.get("messages") if isinstance(st.result, dict) else None
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user" and message.get("content") == text:
            row_id = message.get("_row_id") or message.get("row_id")
            if isinstance(row_id, int) and not isinstance(row_id, bool):
                return owner, row_id
    return None


def _stamp_turn_display_fields(session: dict, st: _TurnRun, text: Any, display_kind: str | None,
                               display_metadata) -> None:
    """Write the turn's committed presentation onto the row the turn OWNS, merging only its fields.

    A merge (not a replacement) keeps what another writer added while the answer was running — an
    emoji reaction on a quoted row survives its turn completing. The raw text fallback is kept for a
    synthesized turn (a display_kind the agent, not the gateway, persisted): it is the only address
    such a row has, and an ordinary quote (no display_kind) never takes it.
    """
    persistence = getattr(st.agent, "persistence", None)
    if persistence is None:
        return
    try:
        owned = _turn_owned_user_row(session, st, text)
        if owned is not None:
            owner, row_id = owned
            # A mid-turn in-place compaction re-sequences the row: follow its clone or drop the stamp.
            live = persistence.messages.resolve_active_row_id(owner, row_id) or row_id
            persistence.messages.merge_message_display_metadata(
                owner, live, display_kind=display_kind, display_metadata=display_metadata)
            return
        if display_kind:
            persistence.messages.set_latest_matching_message_display_kind(
                getattr(st.agent, "session_id", None) or session.get("session_key"),
                role="user", content=text, display_kind=display_kind,
                display_metadata=display_metadata)
    except Exception:  # health: allow BLE001 -- turn-end presentation stamp is best-effort; the turn must complete
        from tui_gateway.server import logger
        logger.debug("failed to stamp the turn's display fields", exc_info=True)


def _absorb_turn_result(
    sid: str, session: dict, st: _TurnRun, text: Any, display_kind: str | None, display_metadata
) -> str | None:
    """Stamp, restore /moa, commit history, re-sync the session key; returns the history warning."""
    result = st.result
    if isinstance(text, str) and (display_kind or display_metadata):
        # Post-turn stamp of the turn's committed presentation (a synthesized turn's display kind, a
        # quote reply's target): the row this turn owns, merged, plus the result dict the client reads.
        _stamp_turn_display_fields(session, st, text, display_kind, display_metadata)
        if isinstance(result, dict) and isinstance(result.get("messages"), list):
            for message in reversed(result["messages"]):
                if message.get("role") == "user" and message.get("content") == text:
                    if display_kind:
                        message["display_kind"] = display_kind
                    if display_metadata:
                        message["display_metadata"] = {
                            **(message.get("display_metadata") or {}), **display_metadata}
                    break
    if "moa_one_shot_restore" in session:
        _restore_moa_one_shot(sid, session, session.pop("moa_one_shot_restore", None))
    status_note = None
    if isinstance(result, dict):
        if isinstance(result.get("messages"), list):
            status_note = _commit_turn_history(session, result, st.history, st.history_version)
        # Auto-compression may have rotated agent.session_id: sync session_key before
        # title/goal/finalize use it, keep pending_title (user intent), restart the slash
        # worker so worker-backed commands target the live session.
        # Fix for #20001.
        _sync_session_key_after_compress(
            sid, session, clear_pending_title=False, restart_slash_worker=True)
    return status_note


def _unsaved_marks(result: dict) -> dict:
    """A reply the store did not take (``turn_finalizer._stamp_unsaved``): the same ``unsaved`` and
    ``warning`` the session authority's ``message.complete`` carries."""
    if not isinstance(result.get("unsaved"), str):
        return {}
    return {"unsaved": result["unsaved"], "warning": result.get("warning")}


def _persisted_turn_receipt(st: _TurnRun, raw: Any, status: str) -> dict | None:
    """Committed row addresses of this turn (``agent.persisted_turn_receipt``); the pre-turn
    prefix is unchanged when every history row kept its committed row id."""
    from agent.persisted_turn_receipt import committed_row_id, persisted_turn_receipt

    messages = st.result.get("messages")
    if not isinstance(messages, list):
        return None  # no turn suffix to address (failed/preflight turns never staged history)
    return persisted_turn_receipt(
        messages, getattr(st.agent, "_persist_user_message_idx", None), st.history,
        raw, status,
        compression_unchanged=(type(st.compression_count) is int
                               and st.compression_count == _compression_count(st.agent)),
        prefix_row_matches=lambda before, after: (
            committed_row_id(before) is not None and committed_row_id(before) == committed_row_id(after)),
        turn_uids=getattr(st.agent, "_current_turn_uids", ()))


def _compression_count(agent) -> int | None:
    """The agent engine's compaction count, or ``None`` when it has no ``ContextEngine`` to ask."""
    from agent.compaction.host_views import agent_engine
    from agent.compaction.ui.display import engine_outcome
    return engine_outcome(agent_engine(agent)).compression_count


def _retain_refused_turn(agent, result: dict) -> None:
    """Take the refused turn out of the agent's durable model transcript, keeping it for display."""
    from agent.agent_init_session import agent_interface
    from agent.turn_failure_copy import CONTENT_REFUSED_NOTICE
    store, sid = agent_interface(agent), getattr(agent, "session_id", None)
    if store is None or not sid:
        return
    try:
        store.messages.retain_refused_turn_for_display(
            sid, notice=CONTENT_REFUSED_NOTICE, boundary_row_id=result.get("refused_turn_boundary_row_id"))
    except Exception:  # best-effort: a refusal must never crash turn teardown
        logger.warning("content-policy refusal: could not retain the refused turn for %s", sid, exc_info=True)


def _pause_mark(session: dict, status: str) -> dict:
    """``{"paused": True}`` for an interrupted turn its interrupter continues itself (``session.interrupt``
    ``resume``: ``methods_session_interrupt._note_turn_pause``). Consumes the turn's mark either way."""
    turn = session.get("inflight_turn")
    pause = turn.pop("_pause", None) if isinstance(turn, dict) else None
    return {"paused": True} if status == "interrupted" and pause is True else {}


def _complete_turn_payload(session: dict, st: _TurnRun, status_note: str | None, cols: int):
    """``(payload, raw, status)`` for message.complete; retains/clears the inflight turn and
    settles the hosted-room terminal receipt."""
    result, agent = st.result, st.agent
    # Advisory {layer, code, retryable} descriptor; computed before the retain so resume
    # replay carries the same one, and before the text so the fallback copy can use it.
    _error_surface = None
    if _result_status(result) == "error":
        try:
            from agent.error_surface import build_error_surface_from_result
            _error_surface = build_error_surface_from_result(
                result, provider=str(getattr(agent, "provider", "") or ""),
                model=str(getattr(agent, "model", "") or ""))
        except Exception:
            _error_surface = None
    raw, status, last_reasoning = _turn_outcome(result, _error_surface)
    # Safety refusal, standalone tui_gateway owner: the agent flushed the refused turn to its durable
    # transcript at turn start, but result["messages"] is already the clean pre-refusal history. This
    # path owns the session's SessionDB directly and never reaches the gateway's owner cleanup, so drop
    # the refused turn durably HERE too — else a /resume or reopen re-sends the blocked content and the
    # deterministic filter re-locks the chat (#149708 review). Best-effort; the live refusal notice was
    # already delivered.
    if result.get("failure_reason") == "content_policy_blocked":
        _retain_refused_turn(agent, result)
    # The receipt verifies the stored row's body, which keeps the model's text as written;
    # only the delivered copy drops a silence marker.
    receipt = _persisted_turn_receipt(st, raw, status)
    if _is_bot_mode_session(session):
        raw = _bot_mode_delivery_text(raw, successful=status == "complete")
    payload = {"text": raw, "usage": _get_usage(agent), "status": status, **_pause_mark(session, status)}
    if receipt:
        payload["persisted_turn"] = receipt
    if last_reasoning:
        payload["reasoning"] = last_reasoning
    if status_note:
        payload["warning"] = status_note
    payload.update(_unsaved_marks(result))
    # A runtime that delivers its final message as an interim (the Codex app-server bridge routes every
    # completed agentMessage there) never sets response_previewed; the client would render it twice (#125951).
    was_delivered = getattr(agent, "_interim_text_was_delivered", None)
    if result.get("response_previewed") or (callable(was_delivered) and was_delivered(raw) is True):
        payload["response_previewed"] = True
    # Only the agent's reuse site sets this; never inferred from equal text (a model may say the same words twice).
    if raw and result.get("response_reused"):
        payload["response_reused"] = True
    # transform_llm_output may rewrite the final after streaming: the renderer must treat
    # this payload as the authoritative replacement even without a prefix relationship.
    if result.get("response_transformed"):
        payload["response_transformed"] = True
    # Structured billing-wall descriptor: the client renders recovery without re-parsing text.
    if _billing_block := result.get("billing_block"):
        payload["billing"] = _billing_block
        payload["failure_reason"] = result.get("failure_reason")
    if rendered := render_message(raw, cols):
        payload["rendered"] = rendered
    error_value = result.get("error")
    final_text = result.get("final_response")
    has_partial_text = bool(
        result.get("partial") and isinstance(final_text, str)
        and final_text.strip() and final_text.strip() != str(error_value or "").strip())
    with session["history_lock"]:
        if status == "error":
            # Retain the failed turn: resume's inflight payload is the only carrier of the
            # failure if this frame is lost to a disconnect.
            if has_partial_text and not (session.get("inflight_turn") or {}).get("assistant"):
                # Non-streaming results need a replay body too; keep existing streamed segments intact.
                _append_inflight_delta(session, raw)
            _fail_inflight_turn(session, error_value, error_surface=_error_surface)
            st.error_retained = True
            st.error_detail = _turn_failure_detail(
                error_value, result.get("failure_reason"), st.prompt_text)
        else:
            _clear_inflight_turn(session)
    if status == "error":
        payload["error"] = str(error_value or raw)
        payload["recoverable"] = True
        # Desktop distinguishes retained answer text from error copy using this flag.
        if has_partial_text:
            payload["partial"] = True
        if _error_surface:
            payload["error_surface"] = _error_surface
            from hermes_cli.provider_auth_monitor import notify_auth_surface_failure
            notify_auth_surface_failure(_error_surface)
    if st.terminal_callback is not None:
        st.receipt_attempted = True
        st.terminal_callback({
            "status": {"interrupted": "cancelled", "error": "failed"}.get(status, "settled"),
            "text": raw if isinstance(raw, str) else str(raw),
            **({"error": str(error_value or raw)} if status == "error" else {})})
        st.receipt_committed = True
    if st.receipt_committed:
        _retire_turn_marker(session, st.marker_key)
    return payload, raw, status


def _recover_turn_exception(sid: str, session: dict, st: _TurnRun, e: BaseException) -> None:
    """Except-path of the turn: crash log, history restore, terminal error frame."""
    import traceback

    from storage_user_copy import error_type_name
    with contextlib.suppress(Exception):
        os.makedirs(os.path.dirname(_CRASH_LOG), exist_ok=True)
        with open(_CRASH_LOG, "a", encoding="utf-8") as f:
            f.write(
                f"\n=== turn-dispatcher exception · "
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} · sid={sid} ===\n")
            f.write(traceback.format_exc())
    print(f"[gateway-turn] {error_type_name(e)}: {e}", file=sys.stderr, flush=True)
    # A finalizer exception can leave in-memory history at the turn-start snapshot.
    _restore_agent_history_after_turn_error(session, st.agent)
    if st.terminal_callback is not None and not st.receipt_attempted:
        st.receipt_attempted = True
        try:
            st.terminal_callback({"status": "failed", "text": "", "error": str(e)})
            st.receipt_committed = True
        except Exception:
            logger.exception("hosted room terminal receipt commit failed")
    try:
        # Same terminal error frame shape as the returned-error path.
        _emit_terminal_turn_error(sid, session, e, retire_marker=st.receipt_committed)
        st.error_retained = True
        st.error_detail = _turn_failure_detail(e, error_type_name(e), st.prompt_text)
    except Exception as emit_exc:
        print(
            f"[gateway-turn] terminal error emit failed: {type(emit_exc).__name__}: {emit_exc}",
            file=sys.stderr, flush=True)
        _emit("error", sid, {"message": str(e)})


def _release_turn_scopes(sid: str, session: dict, st: _TurnRun) -> None:
    """Finally-path, before settlement: drop snapshots, end turn audio, undo a one-turn model, reset the
    approval and session-context scopes. The profile scope stays bound, whole, for housekeeping."""
    # Drop both pre-turn history snapshots before asking glibc to return pages (a test
    # inspects these two locals by name).
    history, run_kwargs = st.history, st.run_kwargs
    history.clear()
    if isinstance(run_kwargs, dict):
        run_kwargs.clear()
    if st.thinking_started:
        with contextlib.suppress(Exception):
            from speech.voice.mode import stop_thinking_sound
            stop_thinking_sound()
    if st.tts_queue is not None:
        st.tts_queue.put(None)  # end-of-text sentinel — flush + finish speaking
    if st.one_turn_restore:
        _restore_one_turn_model(sid, session, st.agent, st.one_turn_restore)
    scopes = st.scopes
    with contextlib.suppress(Exception):
        if scopes.approval is not None:
            from approval.context import reset_current_session_key
            reset_current_session_key(scopes.approval)
    _clear_session_context(scopes.session_tokens)


def _post_turn_housekeeping(sid: str, session: dict, st: _TurnRun) -> None:
    """Best-effort tail AFTER the turn settled: a slow trim must not hold the bookend (#131740)."""
    try:  # while the session's profile scope is still bound (its own config, secrets and policy)
        from hermes_cli.mem_trim import trim_memory
        # Every OTHER session must be idle (#58576).
        if _sessions_quiescent(exclude=sid):
            trim_memory(reason="tui turn completion", collect=False)
    except Exception:
        logger.debug("post-turn memory trim failed", exc_info=True)
    if st.scopes.profile is not None:
        st.scopes.profile.reset()


# Bounded so a contended state.db cannot hold ``_sessions_lock``; a skipped heal is retried on the next prompt.
_ROUTING_REOPEN_PATIENCE_S = 0.5


def _routing_provenance_db(session: dict):
    """The session's own SessionDB (its handle goes to :func:`_reopen_routed_session_row`), or a ``None`` context."""
    try:
        return _session_db(session)
    except Exception:
        logger.debug("could not resolve the session db for routing provenance", exc_info=True)
        return contextlib.nullcontext(None)


def _reopen_routed_session_row(persistence, sid: str, session: dict) -> None:
    """Routing provenance for #106459, called under ``_sessions_lock`` while this backend still has the
    session registered and is about to start a turn for it: an explicit-close stamp on its row missed a
    live conversation, so it is cleared (the gateway's #54878 stale-route self-heal, which this backend
    lacked). ``_pop_session_by_id`` claims teardown under the same lock and sets ``_closing`` before
    ``_finalize_session`` stamps, so a close of THIS session is either not written yet or already stops
    the turn -- it is never cleared here. Best-effort: a failure never blocks the turn."""
    session_id = getattr(session.get("agent"), "session_id", None)  # the compression tip this turn writes
    if persistence is None or not session_id:
        return
    try:
        persistence.sessions.reopen_if_explicitly_closed(
            session_id, provenance=f"TUI session {sid} is still registered and accepting a turn",
            patience_s=_ROUTING_REOPEN_PATIENCE_S)
    except Exception:
        logger.debug("routing-provenance reopen failed for %s", session_id, exc_info=True)


def _run_prompt_submit(
    rid, sid: str, session: dict, text: Any, *, display_kind: str | None = None,
    display_metadata: dict | None = None, image_paths: list[str] | None = None,
    user_prompt: bool = False,
    attached_documents: list[dict] | None = None,
    queued_prompt_generation: int | None = None,
    terminal_callback: Callable[[dict[str, Any]], None] | None = None,
    turn_author: dict | None = None, report_ownership_refusal: bool = True, goal_reply: Any = None) -> bool:
    """``user_prompt``: the user's own text (prompt.submit, a queued-prompt drain), whose ``message.start`` carries it;
    a synthesized turn's caller announced its own start."""
    # The caller's claim (it holds ``running``; only its owner releases a held claim, so nothing replaces it).
    claim = session.get("_turn_claim")
    # the synthesized turns that enter here directly (crash auto-continue, queued-prompt drain,
    # wake-ups) bypass prompt.submit's persist, and a row-less turn is otherwise materialized by
    # the token-accounting guard as an anonymous session (#111999).
    if _ensure_session_db_row(session) is False:
        logger.warning(
            "prompt dispatch: session store unavailable for %s — this turn may not persist",
            session.get("session_key") or sid)
    admitted = _admit_prompt_turn(
        sid, session, text, image_paths, display_kind, display_metadata,
        report_ownership_refusal=report_ownership_refusal,
        attached_documents=attached_documents, queued_prompt_generation=queued_prompt_generation)
    if admitted is None:
        if claim is not None and claim.reason is not None:
            # A prompt queued after the Stop still runs.
            _drain_queued_prompt(rid, sid, session)  # ty: ignore[unresolved-reference]  # server globals
        return False
    images, agent = admitted
    from gateway.warning_notifications import diagnostic_turn_muted
    from agent.notification_presentation import notification_config_snapshot
    with _session_profile_runtime_scope(session):
        notification_config = notification_config_snapshot()
        muted = diagnostic_turn_muted(display_metadata, "tui", notification_config)
    if muted:
        display_kind = "hidden"
    # The ONE INFO record proving a prompt was accepted by THIS process; ties ui sid,
    # session_key and the agent's live session_id together.  No prompt content is logged.
    _turn_started_monotonic = time.monotonic()
    logger.info(
        # Desktop/TUI observability (#86647): this is the ONE INFO record proving a Desktop/TUI prompt was
        # accepted by THIS process, and it ties together every id a rotation-mute trace needs — the UI
        # session id, the gateway session_key, and the agent's live session_id (which compression rotates
        # independently of the other two). Before this line a Desktop request left no trace in agent.log at
        # all ("0 platform=desktop" — see #86647), so a muted window was structurally indistinguishable from
        # a request that never arrived.
        "tui prompt accepted: ui_session=%s session_key=%s agent_session_id=%s "
        "kind=%s chars=%s images=%d",
        sid, session.get("session_key") or "", getattr(agent, "session_id", "") or "",
        display_kind or "user", len(text) if isinstance(text, str) else "-", len(images))
    # The turn's wire identity: _emit stamps its message.* frames from it (stream_segments.py), so the
    # frames are the same here and in a compute-host child; dropped in run_body's finally.
    from tui_gateway.stream_segments import SESSION_KEY, TurnSegments  # bound functions run in server's globals
    session[SESSION_KEY] = segments = TurnSegments()
    start_text = getattr(claim, "start_text", None)
    if not muted:
        from gateway.session_display import tui_start_user_prompt_payload
        synthesized = claim is not None and not user_prompt
        start_fields = (
            {}
            if synthesized
            else tui_start_user_prompt_payload(
                text if start_text is None else start_text,
                images, display_kind, display_metadata,
            )
        )
        _emit("message.start", sid, start_fields or None)
    def run_body():
        # RPC-dispatcher ContextVars do not follow onto this thread: rebind the transport
        # before any tool can commission a child (delegate_task captures it as authority).
        transport_token = bind_transport(session.get("transport"))
        runtime_session_token = _current_runtime_session_record.set(session)
        st = _TurnRun(
            session["agent"], session.pop("one_turn_model_restore", None), terminal_callback,
            receipt_committed=terminal_callback is None)
        st.marker_key = _record_turn_marker(session, text, auto_continue=terminal_callback is None,
            notification_category=(display_metadata or {}).get("notification_category"), claim=claim)
        goal_followup = None
        try:
            prepared = _prepare_turn_input(sid, session, st, text, images, display_metadata)
            if prepared is None:
                if st.terminal_callback is not None and not st.receipt_attempted:
                    st.receipt_attempted = True
                    st.terminal_callback({
                        "status": "failed", "text": "", "error": "Context injection refused."})
                    st.receipt_committed = True
                return
            prompt, run_message, persist_run_message, cols, streamer = prepared
            from contextlib import nullcontext
            # _prepare_turn_input may rebuild session["agent"] (Execution / bot capabilities): track the replacement too.
            rebound = claim.track(st.agent) if claim is not None and st.agent is not agent else nullcontext()
            with rebound:
                _invoke_agent(
                    sid, session, st, prompt, run_message, streamer, images, display_kind,
                    display_metadata, turn_author, text, persist_run_message=persist_run_message,
                    wire_turn_id=segments.turn_id)
            status_note = _absorb_turn_result(
                sid, session, st, text, display_kind, display_metadata)
            payload, raw, status = _complete_turn_payload(session, st, status_note, cols)
            if status == "complete":
                # Before message.complete: the desktop re-reads the sign-in offer on that event.
                from tui_gateway.free_tier_task_done import note_task_done
                note_task_done(session, st.result, st.agent, display_kind)
            _emit("message.complete", sid, payload)
            goal_followup = _goal_followup_after_turn(
                sid, session, st.result, status, raw,
                user_message=goal_reply)
            if status == "complete":
                _after_complete_turn(sid, session, st, raw)
            # Goal judge + loop tick evaluation mutate persisted state AFTER message.complete: publish the
            # structured control snapshot now so the Desktop card never paints the pre-judge turn count.
            _publish_session_control_snapshot(sid, session, only_if_present=True)
        except Exception as e:
            _recover_turn_exception(sid, session, st, e)
        finally:
            _release_turn_scopes(sid, session, st)
            try:  # a raising settle step must not skip the trim / HERMES_HOME reset
                _current_runtime_session_record.reset(runtime_session_token)
                reset_transport(transport_token)
                # A stale interim closure must not fire during a later turn.
                st.agent.interim_assistant_callback = None
                with session["history_lock"]:
                    session["running"] = False
                    if claim is not None and session.get("_turn_claim") is claim:
                        session.pop("_turn_claim")
                    session["last_active"] = time.time()
                    session.pop("_turn_user_input", None)  # per turn: never leaks into the next one
                    if not st.error_retained:
                        _clear_inflight_turn(session)
                    _release_hosted_room_turn_slot(session)
                    if session.get(SESSION_KEY) is segments:
                        session.pop(SESSION_KEY)
                # Closing bookend of "tui prompt accepted" — exactly one per accepted prompt.
                # agent.session_id is re-read because compression may have rotated it (an
                # accepted/finished pair whose id changed IS a rotation trace).
                if isinstance(st.result, dict):
                    status = _result_status(st.result)
                else:
                    status = "error" if st.error_retained else "complete"
                logger.info(
                    "tui turn finished: ui_session=%s session_key=%s agent_session_id=%s status=%s "
                    "error_retained=%s duration=%.1fs%s",
                    sid, session.get("session_key") or "", getattr(st.agent, "session_id", "") or "",
                    status, st.error_retained, time.monotonic() - _turn_started_monotonic,
                    st.error_detail)
                # Backstop for turns that never reached a terminal frame.
                if st.receipt_committed:
                    _retire_turn_marker(session, st.marker_key)
                    with session["history_lock"]:
                        if session.get("_active_turn_marker_key") == st.marker_key:
                            session.pop("_active_turn_marker_key", None)
                        session.pop("_hosted_room_task", None)
                session.pop("_auto_continue_scheduled", None)
                _emit_settled_session_info(sid, session, st.agent)
            finally:
                _post_turn_housekeeping(sid, session, st)
        return st.result, goal_followup
    def release_unstarted() -> None:
        """No body ran (so its ``finally`` never settles): settle this turn's claim and drop its wire identity,
        never a newer turn's."""
        settled = _settle_unstarted_turn(sid, session, claim, error="The turn could not start.")
        with session["history_lock"]:
            if session.get(SESSION_KEY) is segments:
                session.pop(SESSION_KEY)
        if settled and claim is not None and claim.reason is not None:  # stopped: a prompt queued after the Stop runs
            with _sessions_lock:  # ty: ignore[unresolved-reference]  # server globals
                registered = _sessions.get(sid)  # ty: ignore[unresolved-reference]  # server globals
            if registered is None or registered is session:  # never into a replaced session (_drain checks closing)
                _drain_queued_prompt(rid, sid, session)  # ty: ignore[unresolved-reference]  # server globals
    def run():
        from agent.notification_presentation import notification_turn
        # _prepare_turn_input owns profile binding for the worker. The context
        # here only gates presentation; do not introduce a second runtime scope.
        from agent.notification_presentation import notification_policy_snapshot
        body_entered = False
        try:
            # A Stop for this claim that lands after the gate still reaches the body: track() re-applies it.
            from contextlib import nullcontext
            tracked = claim.track(agent) if claim is not None else nullcontext()
            with (notification_policy_snapshot(agent, "tui", notification_config),
                  notification_turn(agent, muted=muted, session_id=sid), tracked):
                body_entered = True
                followup = run_body()
        except BaseException:
            if not body_entered:
                release_unstarted()
            raise
        if followup is not None:
            _run_post_turn_followups(rid, sid, session, *followup)
    # The handle is resolved BEFORE _sessions_lock: a profile session opens its own SessionDB through the
    # state registry, and _sessions_lock gates every create/close/prompt on this backend.
    start_error: BaseException | None = None
    with _routing_provenance_db(session) as routing_db, _persistence_for(routing_db) as routing, _sessions_lock:
        registered = _sessions.get(sid)
        can_start = not session.get("_closing") and (registered is None or registered is session)
        if can_start:
            # Only a registered session is proof the conversation is routed here; an unregistered one may
            # still run its turn, but its stamp stays (#106459).
            if registered is session:
                _reopen_routed_session_row(routing, sid, session)
            try:
                can_start = _start_session_work(run, name=f"prompt-turn-{sid}", session=session) is not None
            except BaseException as exc:  # health: allow BLE001 -- re-raised below once the claim is released outside _sessions_lock
                can_start, start_error = False, exc
    if not can_start:
        release_unstarted()  # after _sessions_lock: it takes history_lock
        if start_error is not None:
            raise start_error
    return can_start


def register(server) -> None:
    """Publish this module's helpers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))
