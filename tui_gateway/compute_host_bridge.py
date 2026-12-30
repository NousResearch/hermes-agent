"""Compute-host (turn isolation) bridge: relay prompts/controls to the child process and
mirror its metadata/clarify/compress acks back into the session. Bodies are rebound onto
server.py's globals at install time (method_ctx.bind_module), so they use them bare."""

from __future__ import annotations

import contextlib
import threading
import time
from typing import Any

from tui_gateway import user_device_sidecar

from .method_ctx import HandlerRegistry, bind_module

# Supplied by server.py when bind_module installs these functions.
_adopt_continuation_key: Any

_registry = HandlerRegistry()

_compute_host_supervisor = None
_compute_host_supervisor_lock = threading.Lock()
# Cap on how long session.compress blocks its RPC on the compute host. Must stay
# below the desktop's SESSION_COMPRESS_TIMEOUT_MS (660s) so the client gets the
# `pending` answer, not its own timeout; the late-ack path covers anything slower.
# See #97948.
_COMPUTE_HOST_COMPRESS_WAIT_CAP_SECS = 630.0


def _turn_isolation_enabled(cfg: dict | None = None) -> bool:
    if os.environ.get("HERMES_COMPUTE_HOST_CHILD") == "1":
        return False
    return bool((cfg or _load_dashboard_process_isolation_config()).get("turn_isolation"))


def _session_uses_compute_host(session: dict, cfg: dict | None = None) -> bool:
    # Routes lazy sessions whose AIAgent was never built in-process; already-built
    # sessions keep the in-process path unless a prior isolated turn marked host ownership.
    # A chat whose Desktop declared the user's computer stays in-process: the device route and its
    # declaring socket live here, and a compute worker could neither reach nor offer them.
    return _turn_isolation_enabled(cfg) and (
        bool(session.get("_compute_host_active"))
        or (session.get("agent") is None and session.get("agent_ready") is not None
            and not user_device_sidecar.declares_device(session.get("transport"))))


def _get_compute_host_supervisor(cfg: dict | None = None):
    global _compute_host_supervisor
    isolation_cfg = cfg or _load_dashboard_process_isolation_config()
    with _compute_host_supervisor_lock:
        if _compute_host_supervisor is None:
            from tui_gateway.host_supervisor import HostSupervisor
            _compute_host_supervisor = HostSupervisor(
                rpc_sink=_relay_compute_host_rpc,
                heartbeat_secs=int(isolation_cfg.get("compute_host_heartbeat_secs") or 15),
                respawn_max=int(isolation_cfg.get("compute_host_respawn_max") or 3))
        return _compute_host_supervisor


def _compute_host_turn_frame(
    rid: str, sid: str, session: dict, text: Any, image_paths: list[str] | None = None,
    queued_prompt_generation: int | None = None, display_kind: str | None = None,
    display_metadata: dict | None = None) -> dict:
    with session["history_lock"]:
        history = list(session.get("history", []))
        history_version = int(session.get("history_version", 0))
        queue_generation = int(session.get("_queued_prompt_generation", 0))
        pending_switch = session.get("pending_model_switch")
        attached_images = list(image_paths if image_paths is not None else session.get("attached_images", []))
        # Staged audio/video ride the same frame (a queued prompt's image_paths already carries its clips).
        attached_media = [] if image_paths is not None else list(session.get("attached_media") or [])
    return {
        "type": "turn.start", "sid": sid, "request_id": rid,
        "session_key": session.get("session_key") or sid, "text": text,
        **({"display_kind": display_kind} if display_kind else {}), "history": history,
        **({"display_metadata": display_metadata} if display_metadata else {}),
        "history_version": history_version, "cols": int(session.get("cols", 80) or 80),
        "cwd": _session_cwd(session),
        # Workspace provenance rides with the cwd: a sandbox backend registers an unpicked host cwd as nothing.
        "explicit_cwd": bool(session.get("explicit_cwd")),
        "context_cwd_is_launch_artifact": _context_cwd_is_launch_artifact(session),
        "profile_home": session.get("profile_home") or "",
        "model_override": session.get("model_override"),
        # A model switch queued while the session was busy (config.set model ->
        # pending_model_switch) must cross the process boundary — the live agent is in
        # the compute host, and the server-side _apply_pending_model_switch would
        # pop-and-drop it against agent=None. COPIED (not popped): the stash is
        # cleared only after a successful isolated turn (_on_compute_host_turn_done),
        # so the fail-open in-process path can still apply it if the host dispatch fails.
        "pending_model_switch": pending_switch,
        "reasoning_config_override": session.get("create_reasoning_override"),
        "service_tier_override": session.get("create_service_tier_override"),
        "source": _session_source(session), "attached_images": attached_images,
        "attached_media": attached_media,
        "auth_user_id": _session_auth_user_id(session),
        "queued_prompt_generation": queued_prompt_generation,
        "queue_generation": queue_generation,
        # #101416: vouch that this process already holds the registry lease for this session, so
        # the child adopts it as an inert token instead of re-claiming and being fenced out by
        # our own entry ("Session ... already has a live owner"). No lease held = no vouch, and
        # the child keeps its legacy self-claim path (fail-closed refusal on conflict).
        "active_session_lease": _active_session_lease_vouch(session)}


def _active_session_lease_vouch(session: dict) -> dict | None:
    """``{lease_id, session_id}`` of the REAL registry lease this process holds for the session's
    current stored id, else None. Qualified, not a bare bool: after a compression rotation a lease
    still keyed on the old id must not let a (replacement) child borrow the continuation."""
    lease = session.get("active_session_lease")
    if lease is None or getattr(lease, "released", False) or not getattr(lease, "enabled", False):
        return None
    if str(lease.session_id) != str(session.get("session_key") or ""):
        return None
    return {"lease_id": str(lease.lease_id), "session_id": str(lease.session_id)}


def _metadata_mirror(session: dict | None) -> dict:
    mirror = (session or {}).get("_metadata_mirror")
    return mirror if isinstance(mirror, dict) else {}


def _compute_host_session_info(session: dict) -> dict:
    return _session_info(session.get("agent"), session)


def _compute_host_adopt_frame_meta(session: dict, frame: dict) -> None:
    """Adopt a host frame's session_key / history_version. Caller holds history_lock.

    A rotated ``session_key`` means the child compressed A->B. The child only holds an inert
    borrowed token (``_install_borrowed_lease``), so the REAL registry lease is re-anchored here,
    by its owner — never claimed from the child pid (authority stays singular, #103737 review)."""
    new_key = str(frame.get("session_key") or "")
    if new_key and new_key != str(session.get("session_key") or ""):
        if not _transfer_active_session_slot(str(frame.get("sid") or ""), session, new_session_id=new_key):
            logger.warning("Compression session lease did not re-anchor: sid=%s old_session_id=%s new_session_id=%s",
                           frame.get("sid"), session.get("session_key"), new_key)
        _adopt_continuation_key(session, new_key)
    if "queue_generation" in frame:
        session["_queued_prompt_generation"] = max(
            int(session.get("_queued_prompt_generation", 0)), int(frame["queue_generation"]))
    if frame.get("history_version") is not None:
        with contextlib.suppress(Exception):
            session["history_version"] = max(int(session.get("history_version", 0)),
                                             int(frame.get("history_version") or 0))


def _relay_compute_host_rpc(message: dict) -> bool:
    """Relay host frames to the client while mirroring the server→client request the host has open, so a
    reconnecting client gets it back through ``open_requests``."""
    params = message.get("params") if isinstance(message, dict) else None
    if isinstance(message, dict) and message.get("method") == "compute_host.activity":
        if isinstance(params, dict):
            session = _sessions.get(str(params.get("session_id") or ""))
            if session is not None:
                with _history_lock(session):
                    if (session.get("running") and params.get("turn_id")
                            and session.get("_compute_host_turn_id") == params["turn_id"]):
                        session["_compute_host_activity_ns"] = params.get("activity_ns")
        return True  # Internal observation, not a client event or replay entry.
    if (isinstance(message, dict) and message.get("method") == "event" and isinstance(params, dict)
            and not params.get("session_id")):
        # A session-less (global) event the child could not deliver itself: ``write_json`` would drop it
        # on this process's stdio; fan it out to every connected client like a local broadcast.
        _broadcast_global_event(str(params.get("type") or ""), params.get("payload"))
        return True
    if isinstance(message, dict) and isinstance(message.get("id"), str) and message.get("method") not in (None, "event"):
        # A server request minted by the child: remember it against its session until it is answered/withdrawn.
        session = _sessions.get(str((params or {}).get("session_id") or "")) if isinstance(params, dict) else None
        if session is not None:
            from tui_gateway.server_requests import can_replay_request

            replayable = can_replay_request(message["method"], params)
            with _history_lock(session):
                session["_compute_host_open_request"] = {
                    "id": message["id"], "method": message["method"],
                    **({"params": dict(params)} if replayable else {"replayable": False})}
    elif isinstance(params, dict) and params.get("type") == "request.cancel":
        session = _sessions.get(str(params.get("session_id") or ""))
        payload = params.get("payload")
        if session is not None and isinstance(payload, dict):
            with _history_lock(session):
                if _open_request_matches(session, payload.get("id")):
                    session.pop("_compute_host_open_request", None)
    return write_json(message)


def _history_lock(session: dict):
    return session.get("history_lock", threading.Lock())


def _open_request_matches(session: dict, request_id) -> bool:
    """Whether ``session``'s mirrored open request is ``request_id``. Caller holds history_lock."""
    mirrored = session.get("_compute_host_open_request")
    return isinstance(mirrored, dict) and mirrored.get("id") == request_id


def _compute_host_request_session(request_id: str) -> tuple[str, dict] | None:
    """Find the parent mirror for one host-owned server request."""
    for sid, session in list(_sessions.items()) if request_id else ():
        with _history_lock(session):
            if _open_request_matches(session, request_id):
                return sid, session
    return None


def _relay_compute_host_response(frame: dict) -> bool:
    """Forward a client's response frame to the compute-host child that owns the request. False when no
    child owns that id."""
    located = _compute_host_request_session(str(frame.get("id") or ""))
    if located is None or not _session_uses_compute_host(located[1]):
        return False
    sid, session = located
    with _history_lock(session):
        mirrored = session.get("_compute_host_open_request")
        method = mirrored.get("method") if isinstance(mirrored, dict) else None
        session.pop("_compute_host_open_request", None)
    # Vault-secret egress across the process boundary (#150283): a UI key-button fill registers the
    # filled password in THIS (parent) process's redaction registry, keyed by the owning profile; the
    # compute-host child has a separate registry, so a preview read/action it runs would forward an
    # echoed password unredacted. Scrub the window's reply here, in the owning profile's scope, before it
    # reaches the child — the same vault-secret boundary every browser result crosses.
    forwarded = _scrub_preview_vault_reply(session, method, frame)
    try:
        _get_compute_host_supervisor().respond(sid, {"frame": dict(forwarded)})
    except Exception:
        logger.debug("compute-host response relay failed sid=%s", sid, exc_info=True)
    return True


def _scrub_preview_vault_reply(session: dict, method: str | None, frame: dict) -> dict:
    """Redact registered vault secrets from a ``preview.read`` / ``preview.act`` reply before it is
    forwarded to the compute-host child, under the request-owning profile's scope. Any other method, or a
    frame with no scrubbable ``result.value``, is returned unchanged."""
    if method not in ("preview.read", "preview.act"):
        return frame
    result = frame.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("value"), str):
        return frame
    from tools.browser_vault_preview import redact_preview_result
    with _session_profile_runtime_scope(session):
        scrubbed = redact_preview_result(result["value"])
    if scrubbed == result["value"]:
        return frame
    return {**frame, "result": {**result, "value": scrubbed}}


def _cancel_session_requests(sid: str, reason: str, *, method: str) -> None:
    """Withdraw *sid*'s open *method* requests wherever they wait: in this process, or in the compute-host
    child that minted them (the parent holds only a mirror, so a local cancel never reaches that wait).
    The child's ``request.cancel`` comes back through ``_relay_compute_host_rpc``, which drops the mirror."""
    from tui_gateway import server_requests
    server_requests.cancel(sid, reason, method=method)
    session = _sessions.get(sid)
    if session is None:
        return
    with _history_lock(session):
        mirrored = session.get("_compute_host_open_request")
        hosted = isinstance(mirrored, dict) and mirrored.get("method") == method
    if not hosted or not _session_uses_compute_host(session):
        return
    try:
        _get_compute_host_supervisor().respond(sid, {"cancel": {"method": method, "reason": reason}})
    except Exception:  # health: allow BLE001 -- the bridge raises transport-specific errors unknown here; the child's own deadline still ends the wait
        logger.warning("compute-host request cancel failed sid=%s method=%s", sid, method, exc_info=True)


def _lock_compute_host_clarify(rid: str, request_id: str, question_id: str, answer: str | None) -> dict | None:
    """Proxy a batch-clarify lock into the child that owns the request; keeps the parent mirror's locked
    answers current for reconnect snapshots. None when the request is not host-owned."""
    located = _compute_host_request_session(request_id)
    if located is None or not _session_uses_compute_host(located[1]):
        return None
    sid, session = located
    try:
        ack = _get_compute_host_supervisor().respond(
            sid, {"lock": {"request_id": request_id, "question_id": question_id, "answer": answer}})
    except Exception as exc:
        return _err(rid, 5019, f"compute-host clarify lock failed: {exc}")
    if ack.get("type") == "respond.error":
        return _err(rid, 5019, str(ack.get("message") or "compute-host clarify lock failed"))
    response = ack.get("response")
    if not isinstance(response, dict):
        return _err(rid, 5019, "compute-host clarify lock returned an invalid response")
    if "error" in response:
        error = response["error"] if isinstance(response["error"], dict) else {}
        return _err(rid, int(error.get("code") or 5000), str(error.get("message") or "clarify lock failed"))
    result = response.get("result") if isinstance(response.get("result"), dict) else {}
    with _history_lock(session):
        if _open_request_matches(session, request_id):
            mirrored = session["_compute_host_open_request"]
            if result.get("status") == "expired" or result.get("remaining") == []:
                session.pop("_compute_host_open_request", None)
            else:
                mirrored["params"]["answers"] = {**(mirrored["params"].get("answers") or {}), question_id: answer}
    return _ok(rid, result)


def _apply_compute_host_metadata_mirror(session: dict, frame: dict | None) -> None:
    """Mirror host-owned session metadata: under turn isolation the host is the only
    writer of live agent/history state, and UI reads must not build a second agent."""
    if not isinstance(frame, dict):
        return
    with _history_lock(session):
        _compute_host_adopt_frame_meta(session, frame)
        if frame.get("message_count") is not None:
            with contextlib.suppress(Exception):
                session["_metadata_message_count"] = int(frame.get("message_count") or 0)
    info = frame.get("session_info")
    if isinstance(info, dict):
        session["_metadata_mirror"] = {**_metadata_mirror(session), **info}
        session["_metadata_mirror_updated_at"] = time.time()


def _on_compute_host_turn_done(rid: str, sid: str, session: dict, frame: dict, *,
                               sent_switch: dict | None = None, queued_batch: list[dict] | None = None,
                               staged: dict[str, list[str]] | None = None) -> None:
    with session["history_lock"]:
        _compute_host_adopt_frame_meta(session, frame)
        if frame.get("queue_rejected"):
            # Only a generation refusal proves the child never ran the batch. Stop still wins.
            if queued_batch and not session.get("_turn_cancel_requested") and not session.get("_closing"):
                for key, paths in (staged or {}).items():
                    session[key] = paths + list(session.get(key) or ())
                newer = [session.get("queued_prompt"), *(session.get("queued_prompts") or [])]
                _ac_set_queue(session, [*queued_batch, *(e for e in newer if e)])  # ty: ignore[unresolved-reference]  # server globals
        elif frame.get("type") == "turn.end" and session.get("pending_model_switch") is sent_switch:
            session.pop("pending_model_switch", None)
        session["running"] = False
        session["last_active"] = time.time()
        _clear_inflight_turn(session)
        session.pop("_compute_host_open_request", None)
    if frame.get("type") == "turn.error":
        message = str(frame.get("message") or "compute host turn failed")
        _emit("message.complete", sid, {"text": f"Error: {message}", "status": "error"})
    _apply_compute_host_metadata_mirror(session, frame)
    # Settlement of a turn whose session was closed mid-flight: the real lease was held for it.
    _release_deferred_active_session_lease(session)
    info = _compute_host_session_info(session)
    if not frame.get("session_info_emitted"):
        _emit("session.info", sid, info)
    _drain_queued_prompt(rid, sid, session)


def _submit_prompt_to_compute_host(
    rid: str, sid: str, session: dict, text: Any, image_paths: list[str] | None = None,
    queued_prompt_generation: int | None = None, display_kind: str | None = None,
    display_metadata: dict | None = None, goal_reply=None, queued_batch: list[dict] | None = None,
    turn_token: Any = None, turn_claim: Any = None) -> dict:
    cfg = _load_dashboard_process_isolation_config()
    frame = _compute_host_turn_frame(rid, sid, session, text, image_paths=image_paths,
                                     queued_prompt_generation=queued_prompt_generation,
                                     display_kind=display_kind, display_metadata=display_metadata)
    if goal_reply is not None:
        frame["goal_reply"] = goal_reply
    # Caller JSON-RPC ids may repeat across sockets and turns. Use an opaque
    # dispatch lifetime token, installed before a fast child can send activity.
    turn_id = frame["turn_id"] = frame["request_id"] = uuid.uuid4().hex
    staged = {key: frame[key] for key in ("attached_images", "attached_media")} if image_paths is None else {}
    cancelled = False
    with session["history_lock"]:
        # Pair the turn claim with _pop_session_by_id's close flag. Once claimed, close
        # sees the token and holds the lease through settlement.
        with _sessions_lock:  # ty: ignore[unresolved-reference]  # server globals
            if session.get("_closing") or session.get("_finalized"):
                session["running"] = False
                _clear_inflight_turn(session)  # ty: ignore[unresolved-reference]  # server globals
                return _err(rid, 4001, "session closed")  # ty: ignore[unresolved-reference]  # server globals
            if turn_token is not None and session.get("_turn_token") is not turn_token:
                # A successor owns the session now: never submit this stale frame over its turn.
                return _ok(rid, {"status": "cancelled"})  # ty: ignore[unresolved-reference]  # server globals
            if turn_claim is not None and session.get("_turn_claim") is not turn_claim:
                return _ok(rid, {"status": "cancelled"})  # ty: ignore[unresolved-reference]  # server globals
            owner_claim = turn_claim if turn_claim is not None else session.get("_turn_claim")
            stopped = bool(session.get("_turn_cancel_requested")) or (
                owner_claim is not None and getattr(owner_claim, "reason", None) is not None)
            if stopped:
                # This is the ordering point: Stop landed before dispatch committed, so it wins —
                # cancel the admission here without submitting anything to the supervisor.
                session["running"] = False
                session["last_active"] = time.time()
                if owner_claim is not None and session.get("_turn_claim") is owner_claim:
                    session.pop("_turn_claim", None)
                if turn_token is not None and session.get("_turn_token") is turn_token:
                    session.pop("_turn_token", None)
                _clear_inflight_turn(session)  # ty: ignore[unresolved-reference]  # server globals
                cancelled = True
            else:
                session["_compute_host_turn_id"] = turn_id
                # Committed dispatch marker: a Stop arriving before submit_turn() returns defers its
                # interrupt (session_lifecycle._interrupt_session_turn) so the child sees turn.start
                # first and then observes the interrupt.
                session["_compute_host_dispatch_pending"] = turn_id
        if not cancelled:
            session.pop("_compute_host_activity_ns", None)
            # A fast rejection can re-drain the queue before submit_turn returns.
            for key, paths in staged.items():
                sent = set(paths)
                session[key] = [p for p in session.get(key) or () if p not in sent]
    if cancelled:
        return _ok(rid, {"status": "cancelled"})  # ty: ignore[unresolved-reference]  # server globals

    def _complete(done: dict) -> None:
        # submit_turn reports a synchronous pipe failure via the callback before re-raising;
        # leave the session untouched so prompt.submit can fail open to the in-process path.
        if done.get("reason") != "send_failed":
            with session["history_lock"]:
                if session.get("_compute_host_turn_id") != turn_id:
                    return
                session.pop("_compute_host_turn_id", None)
                session.pop("_compute_host_activity_ns", None)
            _on_compute_host_turn_done(rid, sid, session, done, sent_switch=frame["pending_model_switch"],
                                       queued_batch=queued_batch, staged=staged)
    supervisor = _get_compute_host_supervisor(cfg)
    try:
        supervisor.submit_turn(frame, on_complete=_complete)
    except Exception as exc:
        with session["history_lock"]:
            if session.get("_compute_host_turn_id") == turn_id:
                session.pop("_compute_host_turn_id", None)
                session.pop("_compute_host_activity_ns", None)
                for key, paths in staged.items():
                    session[key] = paths + list(session.get(key) or ())
            if session.get("_compute_host_dispatch_pending") == turn_id:
                session.pop("_compute_host_dispatch_pending", None)
            pending = session.get("_compute_host_pending_interrupt")
            if isinstance(pending, dict) and pending.get("turn_id") == turn_id:
                session.pop("_compute_host_pending_interrupt", None)
        return _err(rid, 5019, f"compute-host dispatch failed: {exc}")
    with session["history_lock"]:
        if session.get("_compute_host_dispatch_pending") == turn_id:
            session.pop("_compute_host_dispatch_pending", None)
        pending = session.get("_compute_host_pending_interrupt")
        deferred_request_id = None
        if isinstance(pending, dict) and pending.get("turn_id") == turn_id:
            session.pop("_compute_host_pending_interrupt", None)
            deferred_request_id = pending.get("request_id")
    if deferred_request_id is not None:
        # Stop committed after the dispatch token but before submit_turn returned; the turn.start
        # frame is already on the pipe, so this interrupt follows it and the child observes both.
        with contextlib.suppress(Exception):
            supervisor.interrupt(sid, request_id=deferred_request_id or None)
    with session["history_lock"]:
        closed_during_dispatch = session.get("_closing") and not session.get("_compute_host_active")
        session["_compute_host_active"] = True
    if closed_during_dispatch:
        # The first submit can finish writing after teardown saw an unbuilt lazy session.
        _release_compute_host_runtime(sid)
    return _ok(rid, {"status": "streaming", "turn_isolation": True})


def _release_compute_host_runtime(sid: str) -> None:
    supervisor = _compute_host_supervisor
    if supervisor is None or not supervisor.is_running():
        return
    try:
        ack = supervisor.close_session(sid, timeout=_TURN_SETTLE_BEFORE_CLOSE_SECONDS)  # ty: ignore[unresolved-reference]  # server globals
        if ack.get("type") != "control.ack":
            logger.warning("compute host close failed sid=%s: %s", sid, ack.get("message"))  # ty: ignore[unresolved-reference]  # server globals
    except queue.Empty:  # ty: ignore[unresolved-reference]  # server globals
        logger.warning("compute host close still pending sid=%s", sid)  # ty: ignore[unresolved-reference]  # server globals
    except (OSError, RuntimeError):
        logger.warning("compute host unavailable during close sid=%s", sid, exc_info=True)  # ty: ignore[unresolved-reference]  # server globals


def _send_compute_host_control(
    sid: str, *, route_name: str, command: str = "", payload: dict | None = None,
    wait: bool = True, timeout: float = 30.0, on_late_ack=None) -> dict:
    frame = dict(payload or {})
    frame.setdefault("type", "control")
    frame.setdefault("command", command)
    return _get_compute_host_supervisor().control(
        sid, route_name=route_name, payload=frame, wait=wait, timeout=timeout,
        on_late_ack=on_late_ack)


def _compute_host_ack_error(rid, ack: dict, code: int, default: str):
    """``_err`` for a ``control.error``/``error`` ack, else None."""
    if ack.get("type") in {"control.error", "error"}:
        return _err(rid, code, str(ack.get("message") or default))
    return None


def _compute_host_compress_wait_seconds(cfg: dict | None = None) -> float:
    """RPC wait budget for a compute-host compress control: the configured compression
    ceiling plus slack, capped below the desktop's RPC timeout (a fixed waiter reported
    false timeouts while the host kept working); slower acks land via the late-ack path.

    See #97948.
    """
    from agent.compaction.conversation_compression import resolve_context_compression_timeouts
    try:
        compression_cfg = (cfg if cfg is not None else _load_cfg()).get("compression", {})
    except Exception:
        compression_cfg = {}
    if not isinstance(compression_cfg, dict):
        compression_cfg = {}
    _idle, ceiling = resolve_context_compression_timeouts(compression_cfg)
    return float(min(max(ceiling + 30.0, 120.0), _COMPUTE_HOST_COMPRESS_WAIT_CAP_SECS))


def _adopt_late_compute_host_compress_ack(sid: str, session: dict, ack: dict, *, route_name: str) -> None:
    """Adopt a compress ack that arrived after its RPC waiter answered ``pending``: the only place
    the rotated session_key / history_version / mirror can land and the client's only signal
    (the same ``session.info`` + ``compacted`` edges the in-process /compress path emits). A late
    ``control.error`` goes out via ``error``."""
    with _sessions_lock:
        if _sessions.get(sid) is not session:
            return
    from agent.compaction.facts import CompactionOutcome
    from agent.compaction.ui.display import manual_compaction_done_status
    if not isinstance(ack, dict) or ack.get("type") in {"control.error", "error"}:
        message = str((ack or {}).get("message") or f"compute-host {route_name} failed")
        _emit("error", sid, {"message": f"compression failed: {message}"})
        outcome = CompactionOutcome.of("failed_transient")
    else:
        _apply_compute_host_metadata_mirror(session, ack)
        _emit("session.info", sid, _compute_host_session_info(session))
        outcome = _host_compress_outcome(ack.get("result"))
    _status_update(sid, **manual_compaction_done_status(outcome, timestamp=time.time()))


def _host_compress_outcome(result: Any):
    """The ``CompactionOutcome`` a host's ``session.compress`` result reports: committed unless the host
    aborted, changed nothing or could not save. A result without those fields (an older host) reads as
    committed, uncounted."""
    from agent.compaction.ui.display import manual_compress_outcome

    if not isinstance(result, dict):
        result = {}
    summary = result.get("summary")
    if not isinstance(summary, dict):
        summary = {}
    if result.get("status") == "aborted" and summary.get("commit_failed") is not True:
        summary = {**summary, "aborted": True}
    before, after = result.get("before_tokens"), result.get("after_tokens")
    tokens = (before, after) if isinstance(before, int) and isinstance(after, int) else None
    if isinstance(before, bool) or isinstance(after, bool):  # a flag is never a count
        tokens = None
    return manual_compress_outcome(summary, tokens=tokens)


def _send_claimed_compute_host_control(sid: str, session: dict, *, route_name: str, command: str, compress: bool):
    """A transcript-writing control (``/compress``, ``/model``) sent under a parent-side transcript claim: the host
    works under a borrowed token while ``running`` stays False here, so without the claim the idle reaper could
    release the real lease mid-compression. Released when the ack lands; on ``queue.Empty`` (a compress waiter
    giving up) the late-ack adopter releases it instead, since the host is still writing."""
    release = _hold_transcript_claim(session)  # raises SessionNotOwned when another surface took the chat
    handed_to_late_ack = False

    def _on_late_ack(late: dict, _sid=sid) -> None:
        try:
            _adopt_late_compute_host_compress_ack(_sid, session, late, route_name=route_name)
        finally:
            release()
    try:
        return _send_compute_host_control(
            sid, route_name=route_name, command=command, wait=True,
            # compression.context_total_ceiling_seconds: the host legitimately runs that long.
            **({"timeout": _compute_host_compress_wait_seconds(), "on_late_ack": _on_late_ack} if compress else {}))
    except queue.Empty:
        handed_to_late_ack = compress
        raise
    finally:
        if not handed_to_late_ack:
            release()


def _compress_via_compute_host(rid, params: dict, session: dict) -> dict:
    """``session.compress`` for a turn-isolated session: forward ``/compress`` to the host."""
    sid = str(params.get("session_id") or "")
    focus_topic = _str_param(params, "focus_topic")
    try:
        ack = _send_claimed_compute_host_control(
            sid, session, route_name="session.compress",
            command="/compress" + (f" {focus_topic}" if focus_topic else ""), compress=True)
    except queue.Empty:
        # Waiter gave up, host still compressing; the late-ack handler adopts the rotated session when it
        # lands. Not an error (a 5019 here reported timeouts that later succeeded).
        return _ok(rid, {"status": "pending", "turn_isolation": True,
                         "message": ("compression still running in the background; "
                                     "the transcript will refresh when it finishes")})
    except SessionNotOwned:
        raise  # refused before the host was contacted: the dispatcher answers 4090, not a host failure
    except Exception as exc:
        return _err(rid, 5019, f"compute-host compress failed: {exc}")
    if (resp := _compute_host_ack_error(rid, ack, 4009, "compute-host compress failed")) is not None:
        return resp
    _apply_compute_host_metadata_mirror(session, ack)
    if isinstance(host_result := ack.get("result"), dict):
        # Host-owned result verbatim (carries `status: aborted` / `summary.aborted`).
        return _ok(rid, {**host_result, "turn_isolation": True})
    host_info = ack.get("session_info") if isinstance(ack.get("session_info"), dict) else {}
    return _ok(rid, {
        "status": "compressed", "turn_isolation": True,
        # `messages` goes top-level for the transcript replacement; don't duplicate it in the ack.
        "host_ack": {key: value for key, value in ack.items() if key != "messages"}, "info": host_info,
        "messages": _history_to_messages(ack.get("messages"), profile_home=session.get("profile_home")) if isinstance(ack.get("messages"), list) else [],
        "usage": host_info.get("usage") if isinstance(host_info.get("usage"), dict) else {}})


def register(server) -> None:
    """Publish this module's helpers + handlers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))
