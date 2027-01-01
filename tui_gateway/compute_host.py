"""Persistent dashboard compute-host child: owns live AIAgent objects when
``dashboard.turn_isolation`` is enabled; frames are line-JSON over stdin/stdout."""

from __future__ import annotations

# First, like every entry point: stdio, import-path and environ-lifetime fixes (hermes_bootstrap).
# Only as ``python -m``: tests import this module, and the bootstrap's TMPDIR/scratch exports
# must not fire in a library importer.
if __name__ == "__main__":
    import hermes_bootstrap

import argparse
import atexit
import concurrent.futures
import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Collection, NoReturn

from agent.deadline import poll_until
from hermes_cli.config_backend import ConfigBackendUnavailable
from tui_gateway.host_supervisor import MUTATOR_ROUTE_TABLE, _build_sha
from tui_gateway.turn_claim import TurnClaim


def now_ns() -> int:
    return time.perf_counter_ns()


class _HostTransport:
    def __init__(self, emit: Callable[[dict[str, Any]], None]) -> None:
        self._emit = emit

    def write(self, obj: dict) -> bool:
        sid = ""
        with contextlib.suppress(Exception):
            if obj.get("method") == "event":
                sid = str(((obj.get("params") or {}).get("session_id")) or "")
        self._emit({"type": "rpc", "sid": sid, "message": obj})
        return True

    def close(self) -> None:
        return None


# Slice of ``ComputeHost.shutdown``'s budget held back for the post-drain finalize: the
# supervisor SIGKILLs the host 10s (= default ``wait``) after SIGTERM, so a drain that ate
# the whole budget would leave the flush racing that kill and persist nothing.
_FLUSH_RESERVE_SECS = 1.0

# Fallback control.error text when a routed server method returns an error without a message.
_CONTROL_FAILURES = {
    "session.save": "session save failed", "session.compress": "session compression failed"}


class ComputeHost:
    # frame ``type`` -> handler method name (resolved per call so monkeypatches take effect).
    _FRAME_HANDLERS: dict[str, str] = {
        "turn.start": "_handle_turn_start", "interrupt": "_handle_interrupt",
        "respond": "_handle_respond", "reload_mcp": "_handle_reload_mcp",
        "control": "_handle_control", "shutdown": "_handle_shutdown"}

    def __init__(
        self, *, stdout: Any = None, max_workers: int | None = None,
        heartbeat_secs: float | None = None) -> None:
        self._stdout = stdout or sys.stdout
        self._write_lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers or _default_workers(), thread_name_prefix="compute-host-turn")
        self._closed = threading.Event()
        self._parent_pid = os.getppid()
        self._boot_id = uuid.uuid4().hex
        self._progress_counter = 0
        self._progress_lock = threading.Lock()
        # Future -> the ``sid`` whose turn it runs; ``shutdown`` leaves live sids unfinalized.
        self._turn_futures: dict[concurrent.futures.Future, str] = {}
        self._turn_futures_lock = threading.Lock()
        # Each received turn's claim until _run_real_turn installs it (agent build, borrowed lease), and the Stops
        # that arrived while the sid had no session yet. One lock orders "is there a session?" with both.
        self._starting: dict[str, list[TurnClaim]] = {}
        self._missed_stops: dict[str, int] = {}
        self._starting_lock = threading.Lock()
        self._transport = _HostTransport(self.emit)
        self._heartbeat_secs = (
            float(heartbeat_secs) if heartbeat_secs is not None
            else float(os.environ.get("HERMES_COMPUTE_HOST_HEARTBEAT_SECS") or "15"))
        if self._heartbeat_secs > 0:
            for target, name in (
                (self._heartbeat_loop, "compute-host-heartbeat"),
                (self._parent_guard_loop, "compute-host-ppid-guard")):
                threading.Thread(target=target, name=name, daemon=True).start()

    def emit(self, frame: dict[str, Any]) -> None:
        frame.setdefault("host_ns", now_ns())
        data = json.dumps(frame, separators=(",", ":"), ensure_ascii=False)
        with self._write_lock:
            print(data, file=self._stdout, flush=True)

    def _reply(self, kind: str, sid: str, request_id: Any, **extra: Any) -> None:
        """Emit a per-session frame keyed by the request it answers."""
        self.emit({"type": kind, "sid": sid, "request_id": request_id, **extra})

    def close(self) -> None:
        self._closed.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
        # Every caller exits next: a foreground command still running in its own process group
        # would outlive the host. The hard kill (no TERM grace, 0.5 s budget) keeps a
        # SIGTERM-ignoring command from spending the flush reserve below.
        with contextlib.suppress(Exception):
            from terminal_backends.environment_foreground import kill_live_foreground_processes
            kill_live_foreground_processes(now=True)
        # ...and the opt-in shared-metrics rows that atexit hook would have written (bounded).
        from hermes_cli.observability.shared_metrics_process import flush_before_hard_exit
        flush_before_hard_exit()

    def shutdown(self, *, reason: str = "shutdown", wait: float = 10.0) -> None:
        """Drain in-flight turns, then finalize every session.

        ``_finalize_session`` is a one-shot latch, so finalizing before the drain would spend
        it mid-turn and release the lease. ``_FLUSH_RESERVE_SECS`` (at most half of ``wait``)
        is withheld from the drain so the flush still runs when turns outlast the window.
        Sessions still running at the deadline are skipped (unfinalized keeps them
        recoverable; atexit ``server._shutdown_sessions`` may re-finalize them).
        """
        self._closed.set()
        budget = max(0.0, wait)
        poll_until(lambda: not self._live_turns(), budget - min(_FLUSH_RESERVE_SECS, budget / 2.0), 0.05)
        with self._turn_futures_lock:
            live_sids = {sid for f, sid in self._turn_futures.items() if sid and not f.done()}
        self.flush_all_sessions(reason=reason, skip_sids=live_sids)
        self.close()

    def flush_all_sessions(
        self, *, reason: str = "shutdown", skip_sids: Collection[str] | None = None) -> None:
        """Finalize every server session except ``skip_sids`` (turn still live)."""
        try:
            from tui_gateway import server
        except Exception:
            return
        skip = set(skip_sids or ())
        for sid, session in list(server._sessions.items()):
            if sid in skip:
                continue
            with contextlib.suppress(Exception):
                server._finalize_session(session, end_reason=f"compute_host_{reason}")

    def handle_frame(self, frame: dict[str, Any]) -> None:
        kind = str(frame.get("type") or "")
        handler = self._FRAME_HANDLERS.get(kind)
        if handler is None:
            self.emit({
                "type": "error", "request_id": frame.get("request_id"),
                "message": f"unknown frame type: {kind}"})
        else:
            getattr(self, handler)(frame)

    def _handle_shutdown(self, frame: dict[str, Any]) -> None:
        self.emit({"type": "shutdown.ack", "request_id": frame.get("request_id")})
        # Explicit shutdown is a clean close; SIGTERM and orphan paths do the durability flush.
        self.close()

    def _track_turn_future(self, future: concurrent.futures.Future, sid: str) -> None:
        """Track an in-flight turn; the done callback pops it or the map grows forever."""
        with self._turn_futures_lock:
            self._turn_futures[future] = sid
        future.add_done_callback(self._untrack_turn_future)

    def _untrack_turn_future(self, future: concurrent.futures.Future) -> None:
        with self._turn_futures_lock:
            self._turn_futures.pop(future, None)

    def _handle_turn_start(self, frame: dict[str, Any]) -> None:
        sid = str(frame.get("sid") or "")
        claim = TurnClaim()  # this turn's claim from turn.start on: a Stop while it starts up cancels it
        with self._starting_lock:
            self._starting.setdefault(sid, []).append(claim)
        try:
            future = self._executor.submit(self._run_real_turn, dict(frame), claim)
        except BaseException:
            self._forget_starting(sid, claim)
            raise
        self._track_turn_future(future, sid)

    def _forget_starting(self, sid: str, claim: TurnClaim) -> None:
        """Drop a starting turn's claim; the Stops missed for ``sid`` go once no turn for it is still starting."""
        with self._starting_lock:
            self._drop_starting(sid, claim, take_missed=False)

    def _drop_starting(self, sid: str, claim: TurnClaim, *, take_missed: bool) -> int:
        """Under ``_starting_lock``. ``take_missed``: return the Stops missed for ``sid`` (counted once)."""
        starting = self._starting.get(sid) or []
        if claim in starting:
            starting.remove(claim)
        if not starting:
            self._starting.pop(sid, None)
        return self._missed_stops.pop(sid, 0) if take_missed or not starting else 0

    def _take_queue_generation(self, sid: str, session: dict, claim: TurnClaim, baseline: Any) -> int:
        """Under ``history_lock``: the session's queue generation once this turn stops starting up. The parent
        owns the queue, so a session not yet seeded starts from the parent's generation (``baseline``, read when
        the frame was built); a Stop that reached a starting turn before the session was seeded (it is
        missed) counts once on top, as the parent's latch counted it. A seeded session counts its own Stops."""
        with self._starting_lock:  # the seeded flag flips under the lock _handle_interrupt counts missed Stops in
            missed = self._drop_starting(sid, claim, take_missed=True)
            seeded = bool(session.get("_queue_generation_seeded"))
            own = int(session.get("_queued_prompt_generation", 0))
            current = (int(baseline) if baseline is not None and not seeded else own) + missed
            session["_queued_prompt_generation"], session["_queue_generation_seeded"] = current, True
            return current

    def _guarded(
        self, frame: dict[str, Any], error_kind: str, body: Callable, *,
        on_error: Callable[[str], None] | None = None, **error_extra: Any) -> None:
        """Run ``body(server, sid, request_id)``; any exception becomes an ``error_kind`` reply."""
        sid = str(frame.get("sid") or "")
        request_id = frame.get("request_id")
        try:
            from tui_gateway import server
            body(server, sid, request_id)
        except (Exception, ConfigBackendUnavailable) as exc:  # health: allow BLE001 -- the frame's one reply (the outage is a SystemExit)
            if on_error is not None:
                on_error(sid)
            self._reply(error_kind, sid, request_id, **error_extra, message=str(exc))

    def _handle_interrupt(self, frame: dict[str, Any]) -> None:
        # A busy correction (``stop: false``) only interrupts the live turn: the parent's generation stayed put and
        # a turn still starting up runs, as in process (the drained correction follows it).
        stop = frame.get("stop") is not False

        def body(server: Any, sid: str, request_id: Any) -> None:
            with self._starting_lock:
                session = server._sessions.get(sid)
                starting = list(self._starting.get(sid) or ()) if stop else []
                missed = bool(starting) and (session is None or not session.get("_queue_generation_seeded"))
                if missed:
                    # The parent's Stop latch bumped its queue generation; seeding the session counts it
                    # (_take_queue_generation), so the session's own latch below must not count it again.
                    self._missed_stops[sid] = self._missed_stops.get(sid, 0) + 1
            for claim in starting:  # a turn still starting up never runs its body
                claim.cancel("session interrupted", tool_reason=None)
            if session is None:
                self._reply("interrupt.ack", sid, request_id, applied=bool(starting),
                            **({"applied_ns": now_ns()} if starting else {}))
                return
            # In the child the shared helper interrupts the local agent and releases this
            # process's pending clarify Event (the parent only has a metadata mirror).
            server._interrupt_session_turn(sid, session, advance_queue_generation=stop and not missed)
            self._reply("interrupt.ack", sid, request_id, applied=True, applied_ns=now_ns())
        self._guarded(frame, "interrupt.ack", body, applied=False)

    def _handle_respond(self, frame: dict[str, Any]) -> None:
        """Resolve a server→client request this host owns: ``params.frame`` is the client's JSON-RPC response
        frame relayed by the parent; ``params.lock`` is one batch-clarify lock (answered with ``clarify.lock``'s
        result so the parent can ack the client); ``params.cancel`` withdraws this session's open requests of
        one ``method`` (the parent's own cancel never reaches a wait owned here)."""
        def body(server: Any, sid: str, request_id: Any) -> None:
            params = frame.get("params")
            error = ("session not found" if sid not in server._sessions
                     else None if isinstance(params, dict) else "response params must be an object")
            if error:
                self._reply("respond.error", sid, request_id, message=error)
                return
            from tui_gateway import server_requests
            if isinstance(params, dict) and isinstance(params.get("lock"), dict):
                response = server._methods["clarify.lock"](request_id, params["lock"])
            elif isinstance(cancel := params.get("cancel"), dict):
                withdrawn = server_requests.cancel(sid, str(cancel.get("reason") or "resolved"), method=str(cancel["method"]))
                response = {"jsonrpc": "2.0", "id": request_id, "result": {"cancelled": withdrawn}}
            else:
                response_frame = params.get("frame") if isinstance(params.get("frame"), dict) else params
                resolved = server_requests.resolve_response(response_frame)
                response = {"jsonrpc": "2.0", "id": request_id, "result": {"status": "ok" if resolved else "expired"}}
            self._reply("respond.ack", sid, request_id, response=response)
        self._guarded(frame, "respond.error", body)

    def _run_real_turn(self, frame: dict[str, Any], claim: TurnClaim | None = None) -> None:
        sid = str(frame.get("sid") or "")
        request_id = str(frame.get("request_id") or uuid.uuid4().hex)
        if not sid:
            self._reply("turn.error", sid, request_id, message="sid required")
            return
        claim = claim if claim is not None else TurnClaim()
        try:
            from tui_gateway import server
            session = self._ensure_server_session(server, frame)
            # #101416: the parent already holds this session's active-session lease (claimed in
            # prompt.submit before routing here). Install the inert borrow BEFORE the turn runs, or
            # _admit_prompt_turn re-claims from this child pid and is fenced out by the parent's own
            # registry entry ("already has a live owner"). Unknown flag (parent predates the field):
            # no borrow, legacy self-claim path, unchanged behaviour.
            server._install_borrowed_lease(sid, session, frame)
            text = frame["text"] if "text" in frame else frame.get("prompt", "")
            inflight = frame["text"] if "text" in frame else frame.get("prompt")
            with session["history_lock"]:
                current_gen = self._take_queue_generation(sid, session, claim, frame.get("queue_generation"))
                queued_gen = frame.get("queued_prompt_generation")
                if queued_gen is not None and current_gen != int(queued_gen):
                    self._reply("turn.end", sid, request_id, interrupted=True, ended_ns=now_ns())
                    return
                if session.get("running"):
                    self._reply("turn.error", sid, request_id, message="session busy")
                    return
                # The claim a Stop during startup already cancelled: the admission gate settles it unrun.
                session.update(
                    running=True,
                    _turn_cancel_requested=claim.reason is not None,
                    _turn_claim=claim,
                    last_active=time.time(),
                )
                server._start_inflight_turn(session, inflight)
                turn_started_at = time.time()
            self._reply("turn.started", sid, request_id, started_ns=now_ns())
            with contextlib.suppress(Exception):
                server._ensure_session_db_row(session)
                # #85303: the parent's prompt.submit reopened this row before dispatching here (or
                # the turn would not have been admitted), but an old parent predating that fix --
                # or a synthesized re-entry -- must not strand the child's transcript writes in a
                # row still marked ended_at. Same best-effort shape as the row binding above.
                with server._session_db(session) as db:
                    if db is not None:
                        server._reopen_if_finalized(db, str(session.get("session_key") or ""))
            with contextlib.suppress(Exception):
                import hermes_undo
                hermes_undo.on_user_message_appended(session["session_key"])
            with contextlib.suppress(Exception):
                server._persist_branch_seed(session)
            # JSON turns the queue's (submission time, text) tuples into lists. Only
            # queue frames carry this projection; ordinary rich input stays ordinary input.
            reply = frame.get("goal_reply", "" if frame.get("display_kind") else text)
            if queued_gen is not None:
                reply = tuple(reply) if isinstance(reply, list) and "goal_reply" in frame else ()
            server._run_prompt_submit(
                request_id, sid, session, text, display_kind=frame.get("display_kind") or None,
                goal_reply=reply,
                display_metadata=(frame.get("display_metadata")
                                  if isinstance(frame.get("display_metadata"), dict) else None))
            run_thread = session.get("_run_thread")
            if run_thread is not None and hasattr(run_thread, "join"):
                while run_thread.is_alive():
                    run_thread.join(timeout=1.0)
                    if run_thread.is_alive() and frame.get("turn_id"):
                        self._emit_turn_activity(sid, session, frame["turn_id"], turn_started_at)
            with session["history_lock"]:
                meta = _history_meta(session)
                interrupted = bool(session.get("_turn_cancel_requested"))
            session_info = server._session_info(session.get("agent"), session)
            with self._progress_lock:
                self._progress_counter += 1
            self._reply(
                "turn.end", sid, request_id, **meta, interrupted=interrupted, ended_ns=now_ns(),
                session_info=session_info, session_info_emitted=True)
        except (Exception, ConfigBackendUnavailable) as exc:  # health: allow BLE001 -- the turn's one reply (the outage is a SystemExit)
            with contextlib.suppress(Exception):
                from tui_gateway import server
                session = server._sessions.get(sid)
                if session is not None:
                    with session.get("history_lock", threading.Lock()):
                        session["running"] = False
                        server._clear_inflight_turn(session)
            self._reply("turn.error", sid, request_id, reason="exception", message=str(exc))
        finally:
            self._forget_starting(sid, claim)

    def _emit_turn_activity(self, sid: str, session: dict, turn_id: str, started_at: float) -> None:
        # Observe the agent clock, never the host heartbeat. A reused agent's last
        # turn must not lend its activity to a new turn that has not made progress.
        activity_ns = None
        try:
            summary = session["agent"].get_activity_summary()
            stamped_at = summary.get("last_activity_at")
            elapsed = summary.get("seconds_since_activity")
            if stamped_at is not None and stamped_at >= started_at and elapsed is not None and elapsed >= 0:
                activity_ns = now_ns() - int(elapsed * 1_000_000_000)
        except Exception:
            logging.getLogger(__name__).debug("compute host activity unavailable sid=%s", sid, exc_info=True)
        # perf_counter is shared across local processes; queued frames and cached
        # samples age without requiring synchronized wall clocks in the parent.
        self._transport.write({"jsonrpc": "2.0", "method": "compute_host.activity", "params": {
            "session_id": sid, "turn_id": turn_id, "activity_ns": activity_ns}})

    def _ensure_server_session(self, server: Any, frame: dict[str, Any]) -> dict:
        sid = str(frame.get("sid") or "")
        session = server._sessions.get(sid)
        if session is not None:
            session["transport"] = self._transport
            if frame.get("cols") is not None:
                session["cols"] = int(frame.get("cols") or 80)
            for key in ("cwd", "profile_home"):
                if frame.get(key):
                    session[key] = str(frame[key])
            if "explicit_cwd" in frame:
                session["explicit_cwd"] = bool(frame["explicit_cwd"])
        else:
            session = self._build_server_session(server, frame, sid)
        for key in ("attached_images", "attached_media"):
            if isinstance(frame.get(key), list):
                session[key] = list(frame.get(key) or [])
        # A model switch queued on the host side while this session was busy rides
        # the turn frame; adopt it here so the child's turn thread applies it via
        # _apply_pending_model_switch — in the child the live agent exists.
        if frame.get("pending_model_switch"):
            session["pending_model_switch"] = dict(frame["pending_model_switch"])
        return session

    def _build_server_session(self, server: Any, frame: dict[str, Any], sid: str) -> dict:
        """Build the agent under the frame's profile scope and register the session."""
        key = str(frame.get("session_key") or sid)
        history = frame.get("history") if isinstance(frame.get("history"), list) else []
        profile_home = str(frame.get("profile_home") or "")
        session_db = persistence = home_token = secret_token = None
        owns_db = False
        try:
            if profile_home:
                from hermes_constants import set_hermes_home_override
                from agent.secret_scope import build_profile_secret_scope, set_secret_scope
                from hermes_cli.env_loader import hydrate_profile_secret_sources
                from persistence_assembly import open_persistence, profile_scope
                home_token = set_hermes_home_override(profile_home)
                # External sources first (1Password / Bitwarden / secrets.command): this isolated
                # turn process never ran the launch dotenv path for the routed profile, so without
                # hydration the scope is built on an empty external snapshot and a vault-only
                # provider key fails closed. Same order as gateway/run.py::_load_profile_secret_scope
                # and tui_gateway/model_switch.py::_profile_runtime_scope_tokens (#119521).
                hydrate_profile_secret_sources(Path(profile_home))
                secret_token = set_secret_scope(
                    build_profile_secret_scope(Path(profile_home)), profile_home=profile_home)
                # DEDICATED handle — ours only until _make_agent succeeds, then the agent owns
                # it. A RAISING _make_agent is the one path where nothing takes it (``owns_db``).
                session_db = open_persistence(profile_scope(home=Path(profile_home)), eager=True)
                owns_db = True
                persistence = server._persistence_beside(session_db)
            agent = server._make_agent(
                sid, key, session_id=key, model_override=frame.get("model_override"),
                reasoning_config_override=frame.get("reasoning_config_override"),
                service_tier_override=frame.get("service_tier_override"),
                platform_override=frame.get("source"),
                cwd_override=str(frame.get("cwd") or "") or None,
                context_cwd_is_launch_artifact=bool(
                    frame.get("context_cwd_is_launch_artifact", False)),
                session_db=session_db, persistence=persistence, auth_user_id=frame.get("auth_user_id"))
            if server._transfer_db_to_agent(agent, session_db):
                owns_db = False
        finally:
            if owns_db and session_db is not None:
                with contextlib.suppress(Exception):
                    session_db.close()
                server._release_persistence(persistence)
            if home_token is not None:
                with contextlib.suppress(Exception):
                    from hermes_constants import reset_hermes_home_override
                    from agent.secret_scope import reset_secret_scope
                    reset_hermes_home_override(home_token)
                    reset_secret_scope(secret_token)
        try:
            from tui_gateway.transport import bind_transport, reset_transport
            token = bind_transport(self._transport)
            try:
                server._init_session(
                    sid, key, agent, list(history), cols=int(frame.get("cols") or 80),
                    cwd=str(frame.get("cwd") or "") or None, session_db=session_db,
                    source=frame.get("source"), explicit_cwd=bool(frame.get("explicit_cwd")))
            finally:
                reset_transport(token)
        except Exception:
            # _init_session's side machinery (slash worker, approval notify) unavailable: keep a
            # minimal host-owned session rather than failing after the expensive agent build.
            server._sessions[sid] = {
                "agent": agent, "session_key": key, "history": list(history),
                "history_lock": threading.Lock(),
                "history_version": int(frame.get("history_version") or 0), "inflight_turn": None,
                "created_at": time.time(), "last_active": time.time(), "running": False,
                "attached_images": [], "image_counter": 0,
                "cwd": str(frame.get("cwd") or os.getcwd()), "cols": int(frame.get("cols") or 80),
                "explicit_cwd": bool(frame.get("explicit_cwd")),
                "slash_worker": None, "show_reasoning": server._load_show_reasoning(),
                "tool_progress_mode": server._load_tool_progress_mode(), "edit_snapshots": {},
                "tool_started_at": {}, "model_override": frame.get("model_override"),
                "source": server._resolve_session_source(frame.get("source")),
                "transport": self._transport}
        session = server._sessions[sid]
        session["transport"] = self._transport
        # The host pipe names no login; the record carries the one the gateway stamped at creation.
        session["auth_user_id"] = frame.get("auth_user_id")
        session["profile_home"] = profile_home or session.get("profile_home")
        if frame.get("model_override") is not None:
            session["model_override"] = frame.get("model_override")
        # See _ensure_server_session's existing-session branch — a queued model
        # switch crosses the process boundary and applies at this child's turn start.
        if frame.get("pending_model_switch"):
            session["pending_model_switch"] = dict(frame["pending_model_switch"])
        return session

    def _handle_reload_mcp(self, frame: dict[str, Any]) -> None:
        def body(server: Any, sid: str, request_id: Any) -> None:
            resp = server.handle_request({
                "id": request_id, "method": "reload.mcp",
                "params": {"session_id": sid, "confirm": True}})
            self._reply("reload_mcp.ack", sid, request_id, response=resp)
        self._guarded(frame, "control.error", body)

    def _handle_control(self, frame: dict[str, Any]) -> None:
        route_name = str(frame.get("route_name") or "")

        def body(server: Any, sid: str, request_id: Any) -> None:
            route = MUTATOR_ROUTE_TABLE.get(route_name)
            session = server._sessions.get(sid)
            error = (f"unclassified route: {route_name}" if route is None
                     else "session not found" if session is None
                     else "session busy" if route == "idle-gated" and session.get("running")
                     else None)
            if error:
                self._reply("control.error", sid, request_id, message=error)
            elif route_name == "reload.mcp":
                self._handle_reload_mcp({**frame, "type": "reload_mcp"})
            else:
                ack = self._control_ack(server, frame, session)
                if "error" in ack:
                    self._reply("control.error", sid, request_id, message=ack["error"],
                                **({"code": c} if (c := ack.get("code")) else {}))
                else:
                    self._reply("control.ack", sid, request_id, route_name=route_name, **ack)

        def on_error(sid: str) -> None:
            if route_name in {"session.compress", "slash.compress"}:
                # The compress mirror defers the context-engine boundary notification until the
                # host commits; discard it so it can't fire against a rejected boundary later
                # (finalize is exactly-once, so a no-op if the mirror already emitted it).
                with contextlib.suppress(Exception):
                    from tui_gateway import server as _server
                    from agent.compaction.conversation_compression import (
                        finalize_context_engine_compression_notification as _finalize)
                    _agent = (_server._sessions.get(sid) or {}).get("agent")
                    if _agent is not None:
                        _finalize(_agent, committed=False)
        self._guarded(frame, "control.error", body, on_error=on_error)

    def _control_ack(self, server: Any, frame: dict[str, Any], session: dict) -> dict:
        """control.ack payload for one classified route, or ``{"error": message}``."""
        sid = str(frame.get("sid") or "")
        route_name = str(frame.get("route_name") or "")
        command = str(frame.get("command") or "")
        if route_name in {"session.save", "session.compress"}:
            params = {"session_id": sid}
            if route_name == "session.compress":
                focus_topic = command.removeprefix("/compress").strip()
                if focus_topic:
                    params["focus_topic"] = focus_topic
            response = server._methods[route_name](frame.get("request_id"), params)
            if "error" in response:
                failure = _CONTROL_FAILURES[route_name]
                return {"error": str(response["error"].get("message") or failure), "code": response["error"].get("code")}
            ack = {"result": response.get("result") or {}}
            if route_name == "session.save":
                return ack
            with session["history_lock"]:
                ack.update(_history_meta(session))
        else:
            if route_name == "slash.refine":
                parts = command.lstrip("/").split(maxsplit=1)
                focus = parts[1] if len(parts) > 1 else ""
                output = server._live_slash_command_output(sid, session, "refine", focus) or ""
            else:
                output = server._mirror_slash_side_effects(sid, session, command) if command else ""
            with session["history_lock"]:
                messages = server._history_to_messages(list(session.get("history") or []), profile_home=session.get("profile_home"))
                ack = {"output": output, **_history_meta(session), "messages": messages}
        ack["session_info"] = server._session_info(session.get("agent"), session)
        return ack

    def _live_turns(self) -> list[concurrent.futures.Future]:
        with self._turn_futures_lock:
            return [f for f in self._turn_futures if not f.done()]

    def _heartbeat_loop(self) -> None:
        while not self._closed.wait(self._heartbeat_secs):
            active_turns = len(self._live_turns())
            with self._progress_lock:
                counter = self._progress_counter
            self.emit({
                "type": "hb", "active_turns": active_turns, "progress_counter": counter,
                "rss_mb": _rss_mb(os.getpid())})

    def _parent_guard_loop(self) -> None:
        while not self._closed.wait(1.0):
            ppid = os.getppid()
            if ppid in {0, 1} or (self._parent_pid and ppid != self._parent_pid):
                self.emit({"type": "orphan", "old_ppid": self._parent_pid, "ppid": ppid})
                self.shutdown(reason="orphan")
                os._exit(0)


def _history_meta(session: dict) -> dict[str, Any]:
    """Transcript identity for turn.end / control.ack frames; caller holds history_lock."""
    return {
        "session_key": str(session.get("session_key") or ""),
        "history_version": int(session.get("history_version", 0)),
        "message_count": len(session.get("history") or [])}


def _rss_mb(pid: int) -> float:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)], text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2).strip()
        return int(out.splitlines()[-1].strip()) / 1024.0 if out else 0.0
    except Exception:
        return 0.0


def _default_workers() -> int:
    try:
        return max(2, int(os.environ.get("HERMES_TUI_RPC_POOL_WORKERS") or "8"))
    except (TypeError, ValueError):
        return 8


# Set once the process is on its way out (a hard exit started, or the interpreter reached its
# atexit hooks), so a late SIGTERM/SIGINT never starts a second, nested exit.
_exit_started = False


def _mark_exit_started() -> None:
    global _exit_started
    _exit_started = True


def _exit_without_finalizing(exc: BaseException | None = None) -> NoReturn:
    """End the process (status 0, or 1 after reporting ``exc``) without finalizing.

    The daemon ``compute-host-control-reader`` is parked in a blocking stdin read that holds the
    ``BufferedReader`` lock, so ``Py_Finalize`` closing ``sys.stdin`` dies in
    ``_enter_buffered_busy`` (SIGABRT on POSIX, an access violation on Windows) and a clean
    SIGTERM/SIGINT stop ends as a crash. atexit hooks still run and ``sys.stdout``/``sys.stderr``
    are flushed (frames are flushed per write); skipped are the join of non-daemon threads
    (``threading._shutdown``) and module teardown, as on the shutdown-frame and orphan paths.
    """
    _mark_exit_started()
    code = 0
    if exc is not None:  # escaped the main loop: report it as the interpreter would
        traceback.print_exception(exc)
        code = 1
    atexit._run_exitfuncs()  # reports a failing hook itself, like the interpreter's own exit
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    os._exit(code)


def _exit_on_late_signal(_signum, _frame) -> None:
    """SIGTERM/SIGINT once ``run_host``'s loop is over (``python -m`` only).

    Nothing polls the recorded signals any more, but the interpreter may still be joining a
    non-daemon turn thread that outlived the drain: end the process now instead of ignoring the
    signal. The main thread holds none of the host's locks by then and nothing is raised into it.
    """
    if not _exit_started:
        _exit_without_finalizing()


def run_host(stdin: Any = None, stdout: Any = None, *, exit_process: bool = False) -> None:
    """Serve frames until stdin closes, the host closes, or SIGTERM/SIGINT.

    ``exit_process`` (the ``python -m`` entry point) ends the process right after the shutdown
    flush when the control reader is still parked on stdin or a signal arrived, and on any
    SIGTERM/SIGINT after that; in-process callers get a return and their old signal handlers.
    """
    os.environ["HERMES_COMPUTE_HOST_CHILD"] = "1"
    # JSONL framing is byte-oriented; avoid text-stream read-ahead on Windows pipes.
    stdin = stdin if stdin is not None else getattr(sys.stdin, "buffer", sys.stdin)
    host = ComputeHost(stdout=stdout or sys.stdout)
    stop_signals: list[int] = []
    # No client is connected to this process: session-less broadcasts (``broadcast_plugin_event``
    # from a plugin tool/hook running in the isolated turn) ride the host pipe to the parent
    # gateway, which fans them out to its clients (compute_host_bridge._relay_compute_host_rpc).
    from tui_gateway import server
    server.register_live_transport(host._transport)

    def _signal_handler(signum, _frame) -> None:
        # Only record it: the handler runs on the main thread between two bytecodes of whatever
        # it interrupted. ``host.shutdown()`` here self-deadlocked when that was ``_closed.wait()``
        # holding the Event's lock, and a raised ``SystemExit`` could split ``Thread.start()``
        # or a ``Condition.wait()``. The loop below notices within one tick.
        stop_signals.append(signum)
    previous_handlers: dict[int, Any] = {}
    with contextlib.suppress(Exception):
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[sig] = signal.signal(sig, _signal_handler)
    host.emit({
        "type": "hello", "host_pid": os.getpid(), "boot_id": host._boot_id,
        "build_sha": _build_sha(), "cwd": os.getcwd(),
        "hermes_home": os.environ.get("HERMES_HOME", "")})

    def _reader() -> None:
        for raw in stdin:
            if host._closed.is_set():
                break
            try:
                frame = json.loads(raw)
            except json.JSONDecodeError as exc:
                host.emit({"type": "error", "message": f"invalid json: {exc}"})
                continue
            if not isinstance(frame, dict):
                host.emit({"type": "error", "message": "frame must be an object"})
                continue
            host.handle_frame(frame)
            if frame.get("type") == "shutdown":
                os._exit(0)
            if host._closed.is_set():
                break
    reader = threading.Thread(target=_reader, name="compute-host-control-reader", daemon=True)
    reader.start()
    try:
        while not stop_signals and not host._closed.wait(0.2):
            if not reader.is_alive():
                break
    finally:
        if stop_signals:
            host.shutdown(reason="sigterm")
        server.unregister_live_transport(host._transport)
        host.shutdown(reason="stdin_closed", wait=2.0)
        # Nothing polls ``stop_signals`` past here: hand the signals on (the entry point exits on
        # them, in-process callers get their old handlers back), then act on one already recorded.
        if exit_process:
            atexit.register(_mark_exit_started)  # LIFO: runs before the hooks registered so far
        for sig, previous in previous_handlers.items():
            with contextlib.suppress(Exception):
                signal.signal(sig, _exit_on_late_signal if exit_process else previous)
        if exit_process and (stop_signals or reader.is_alive()):
            _exit_without_finalizing(sys.exc_info()[1])


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Dashboard compute-host process").parse_args(argv)
    run_host(exit_process=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
