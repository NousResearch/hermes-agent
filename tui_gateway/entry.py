import os
import sys

# Stop a ``utils/``-style package in the launch directory from shadowing Hermes's own
# top-level modules; ``hermes_bootstrap``'s name can't collide, so importing it first is safe.
import hermes_bootstrap

hermes_bootstrap.harden_import_path()

import json
import logging
import signal
import threading
import time
import traceback
from contextlib import suppress

from tui_gateway._env import env_float
from tui_gateway._stdin_recovery import handle_spurious_eof

from tui_gateway import server
from tui_gateway.event_replay import replay_epoch
from tui_gateway.server import _CRASH_LOG, _err, dispatch, resolve_skin, write_json
from tui_gateway.transport import TeeTransport

logger = logging.getLogger(__name__)

# Discovery thread spawned by THIS module; None when delegated to the shared owner in
# hermes_cli.mcp_startup (current path). The wait/in-flight/join helpers consult both.
_mcp_discovery_thread = None
# Set once MCP servers are found configured so wait_for_mcp_discovery can re-invoke the
# idempotent spawn on later builds without a config re-probe.
_mcp_discovery_enabled = False


def _close_rpc_stdin_on_exec() -> None:
    """Keep stdio RPC requests out of children launched by the gateway.

    The TUI's stdin is the Node-to-Python JSON-RPC socketpair.  Standard
    descriptors survive subprocess execution unless they are explicitly
    close-on-exec, so a dependency that launches a child without ``stdin=``
    could otherwise consume a request before this process reads it.

    Windows has no close-on-exec for it: see ``_private_rpc_stdin_windows``.
    """
    if os.name == "nt":
        _private_rpc_stdin_windows()
        return
    if os.name != "posix":
        return
    try:
        os.set_inheritable(sys.stdin.fileno(), False)
    except (OSError, ValueError):
        # Embedded launchers can supply a stream without an inheritable file
        # descriptor. Keep gateway startup available when no guard is possible.
        logger.debug("could not mark TUI RPC stdin close-on-exec", exc_info=True)


def _private_rpc_stdin_windows() -> None:
    """Read RPC from a private handle and give the process a NUL standard input.

    ``subprocess`` hands a child launched without ``stdin=`` an inheritable
    duplicate of ``STD_INPUT_HANDLE`` (``Popen._get_handles``), so marking fd 0
    non-inheritable keeps nothing out. That duplicate is the RPC pipe: such a
    child can read requests meant for us, and a ``git`` child started while the
    main loop holds its synchronous ``readline`` on the pipe never returned (the
    version probe in ``_session_info``, past its 3 s timeout), so the session's
    agent build never finished and no turn ran.
    """
    import ctypes
    import msvcrt

    try:
        stdin = sys.stdin
        rpc = os.fdopen(os.dup(stdin.fileno()), "r", encoding=stdin.encoding,
                        errors=stdin.errors, newline=None)  # os.dup: non-inheritable
        null_fd = os.open(os.devnull, os.O_RDONLY)
    except (OSError, ValueError, AttributeError):
        logger.debug("could not give the TUI gateway a private RPC stdin", exc_info=True)
        return
    os.dup2(null_fd, 0)
    os.close(null_fd)
    ctypes.windll.kernel32.SetStdHandle(-10, msvcrt.get_osfhandle(0))  # type: ignore[attr-defined]  # STD_INPUT_HANDLE
    sys.stdin = rpc


def _install_sidecar_publisher() -> None:
    """Mirror every dispatcher emit to the dashboard sidebar via WS when set (best-effort)."""
    url = os.environ.get("HERMES_TUI_SIDECAR_URL")
    if not url:
        return
    from tui_gateway.event_publisher import WsPublisherTransport
    server._stdio_transport = TeeTransport(server._stdio_transport, WsPublisherTransport(url))


# Grace for orderly shutdown before ``os._exit(0)`` so a worker wedged mid-flush can't
# strand the process; ``HERMES_TUI_GATEWAY_SHUTDOWN_GRACE_S`` overrides.
_DEFAULT_SHUTDOWN_GRACE_S = 1.0


def _shutdown_grace_seconds() -> float:
    value = env_float("HERMES_TUI_GATEWAY_SHUTDOWN_GRACE_S", _DEFAULT_SHUTDOWN_GRACE_S)
    return value if value > 0 else _DEFAULT_SHUTDOWN_GRACE_S


def _mcp_startup_call(name: str, *args, default=None, log=None, **kwargs):
    """Call ``hermes_cli.mcp_startup.<name>`` (lazy import); ``default`` on any failure,
    optionally logged as ``(level, message)``."""
    try:
        from hermes_cli import mcp_startup
        return getattr(mcp_startup, name)(*args, **kwargs)
    except Exception:
        if log:
            getattr(logger, log[0])(log[1], exc_info=True)
        return default


def _spawn_discovery(log: tuple) -> None:
    _mcp_startup_call(
        "start_background_mcp_discovery", logger=logger, thread_name="tui-mcp-discovery", log=log)


def _append_crash_log(header: str, dump=None) -> None:
    """Best-effort ``=== header ===`` entry in the crash log; ``dump(f)`` adds detail."""
    with suppress(Exception):
        os.makedirs(os.path.dirname(_CRASH_LOG), exist_ok=True)
        with open(_CRASH_LOG, "a", encoding="utf-8") as f:
            f.write(f"\n=== {header} ===\n")
            if dump is not None:
                dump(f)


def _hard_exit() -> None:
    """The grace timer's ``os._exit``. The flush runs first and the graceful foreground kill
    (TERM, wait, KILL) after it, so a SIGTERM-ignoring command is usually still alive here:
    SIGKILL its tree now or it outlives us, reparented to init."""
    with suppress(Exception):  # only armed by a termination signal (a requested stop); os._exit skips atexit
        from hermes_cli.observability.shared_metrics_process import stamp_exit
        stamp_exit("clean")
    with suppress(Exception):
        from terminal_backends.environment_foreground import kill_live_foreground_processes
        kill_live_foreground_processes(now=True)
    os._exit(0)


def _log_signal(signum: int, frame) -> None:
    """Capture WHICH thread and WHERE a termination signal hit us, then exit. ``sys.exit(0)``
    alone raced the worker pool (a thread holding ``_stdout_lock`` mid-flush blocks interpreter
    shutdown), so: log all thread stacks, give the configured grace to drain, then ``os._exit``."""
    # SIGPIPE/SIGHUP don't exist on Windows — only look up attributes present.
    names = {int(sig): attr for attr in ("SIGPIPE", "SIGTERM", "SIGHUP", "SIGINT", "SIGBREAK")
             if (sig := getattr(signal, attr, None)) is not None}
    name = names.get(signum, f"signal {signum}")

    def _dump(f):
        if frame is not None:
            f.write("main-thread stack at signal delivery:\n")
            traceback.print_stack(frame, file=f)
        # All live threads — the signal may have come from a background writer.
        for tid, th in threading._active.items():
            f.write(f"\n--- thread {th.name} (id={tid}) ---\n")
            f.write("".join(traceback.format_stack(sys._current_frames().get(tid))))

    _append_crash_log(f"{name} received · {time.strftime('%Y-%m-%d %H:%M:%S')}", _dump)
    print(f"[gateway-signal] {name}", file=sys.stderr, flush=True)
    # ``os._exit`` skips atexit but breaks the mid-flush deadlock; the crash log is the trail.
    timer = threading.Timer(_shutdown_grace_seconds(), _hard_exit)
    timer.daemon = True
    timer.start()
    # atexit (_shutdown_sessions) can be blocked past the grace window by a worker holding
    # the GIL/_stdout_lock; finalize explicitly so unpersisted messages reach state.db first.
    with suppress(Exception):
        from tui_gateway.server import _shutdown_sessions
        _shutdown_sessions()
    # Unwind the main thread so atexit + finalisers run; the daemon timer is the safety net.
    sys.exit(0)


def _install_signal(signame, handler):
    """Install a signal handler if legal here: signal.signal() raises off the main thread
    (Desktop build path imports entry from a worker) and Windows lacks SIGPIPE/SIGHUP."""
    sig = getattr(signal, signame, None)
    if sig is None or threading.current_thread() is not threading.main_thread():
        return
    with suppress(ValueError, OSError, RuntimeError):  # platform rejected the handler
        signal.signal(sig, handler)


# SIGPIPE: ignore, don't exit — SIG_DFL killed the process silently whenever a background
# thread wrote to a pipe the TUI had gone quiet on; ignoring lets write_json see
# BrokenPipeError and exit via _log_exit. Terminal signals route through _log_signal so
# kills/hangups are diagnosable (SIGBREAK = Windows SIGHUP).
_install_signal("SIGPIPE", signal.SIG_IGN)
_install_signal("SIGTERM", _log_signal)
if hasattr(signal, "SIGHUP"):
    _install_signal("SIGHUP", _log_signal)
elif hasattr(signal, "SIGBREAK"):
    _install_signal("SIGBREAK", _log_signal)
# SIGINT: two-stage handler so a wedged process is recoverable from the
# keyboard.  Stage 1 (first Ctrl+C) logs the signal and gracefully
# interrupts every running session (agent interrupt + per-session pending
# prompt clear).  Stage 2 (second Ctrl+C) force-exits so the user isn't
# stuck hunting for a ``kill -9``.  The grace-window failsafe only fires if
# a session is genuinely still hung after the interrupt — once every
# interrupted session has drained, the failsafe is disarmed so a healthy
# recoverable session is never hard-killed.
#
# The old ``SIG_IGN`` made Ctrl+C a no-op unconditionally, which meant
# the only recovery from a runaway agent thread was ``kill -9 <pid>``
# from another terminal — the user's keyboard was useless even when the
# Node.js TUI parent was healthy but the Python gateway was stuck in a
# tight tool loop (#53362).
_sigint_stage: int = 0
_SIGINT_GRACE_S = 2.0


def _sessions_still_running() -> bool:
    """True when any TUI session is still marked running.

    After a stage-1 interrupt each session's agent loop drains and flips
    ``running`` back to False.  The grace-window failsafe consults this so it
    only hard-exits while a session is genuinely unresolved.
    """
    try:
        from tui_gateway.server import _sessions as _tui_sessions
        return any(
            _s.get("running")
            for _s in list(_tui_sessions.values())
        )
    except Exception:
        # If we can't inspect sessions, assume there may still be one hung
        # so the failsafe remains armed (fail closed toward recoverability).
        return True


def _handle_sigint(signum: int, frame) -> None:
    global _sigint_stage

    if _sigint_stage > 0:
        # Stage 2 (repeated Ctrl+C) — immediate hard exit.  No logging, no
        # session finalize: the user wants out as fast as possible.
        os._exit(0)

    _sigint_stage = 1

    # ── Stage 1: log, then gracefully interrupt ──────────────────────
    try:
        os.makedirs(os.path.dirname(_CRASH_LOG), exist_ok=True)
        with open(_CRASH_LOG, "a", encoding="utf-8") as f:
            f.write(
                f"\n=== SIGINT stage 1 · {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n"
            )
    except Exception:
        pass
    print("[gateway-signal] SIGINT stage 1: interrupting sessions...",
          file=sys.stderr, flush=True)

    # Best-effort interrupt of every running session so the agent's
    # conversation loop breaks at the top of its next iteration (the
    # ``_interrupt_requested`` check).  This lets the user recover the
    # session instead of losing it to a full gateway restart.  Pending
    # prompts are cleared PER SESSION (not globally) so one Ctrl+C cannot
    # dismiss clarify/sudo/secret prompts on unrelated live sessions.
    try:
        from tui_gateway.server import _sessions as _tui_sessions
        from tui_gateway.server import _clear_pending as _tui_clear_pending
        for _sid, _s in list(_tui_sessions.items()):
            try:
                if _s.get("running") and hasattr(_s.get("agent"), "interrupt"):
                    _s["agent"].interrupt()
                _tui_clear_pending(_sid)
            except Exception:
                pass
    except Exception:
        pass

    # ── Conditional failsafe: hard-exit only if a session is hung ─────
    # The failsafe is armed only when at least one session is still running
    # after the interrupt.  It re-checks at expiry so a session that drains
    # before the grace window elapses (the normal first-stage recovery path)
    # is never hard-killed.  A clean, fully-drained state disarms it entirely.
    import threading as _sigint_threading

    if _sessions_still_running():

        def _failsafe() -> None:
            if _sessions_still_running():
                os._exit(0)

        _sigint_threading.Timer(_SIGINT_GRACE_S, _failsafe).start()


_install_signal("SIGINT", _handle_sigint)


def _log_exit(reason: str) -> None:
    """Record why the gateway exits (every path is a silent sys.exit(0) otherwise)."""
    _append_crash_log(f"gateway exit · {time.strftime('%Y-%m-%d %H:%M:%S')} · reason={reason}")
    print(f"[gateway-exit] {reason}", file=sys.stderr, flush=True)


def wait_for_mcp_discovery(timeout: float | None = None) -> None:
    """Block until background MCP discovery finishes, up to the resolved bound (config
    ``mcp_discovery_timeout``; ``timeout`` overrides). The agent snapshots its tool list ONCE
    at build time, so this bounded join lets already-spawning servers land."""
    thread = _mcp_discovery_thread
    if thread is not None and thread.is_alive():
        fallback = timeout if timeout is not None else 0.75
        bound = _mcp_startup_call("_resolve_discovery_timeout", timeout, default=fallback)
        thread.join(timeout=bound)
        return
    # Shared-owner path: re-invoke the idempotent spawn first so a zero-connected run gets
    # its retry instead of latching the process MCP-less (runs under the CALLER's profile).
    # Discovery is spawned via the shared owner (ensure_mcp_discovery_started → hermes_cli.mcp_startup);
    # wait on it so the first agent build still catches fast servers. Re-invoke the idempotent spawn first:
    # if the previous run finished with zero connected servers, start_background_mcp_discovery's
    # retry-after-zero-connected allowance kicks off a fresh discovery run here instead of leaving the
    # process latched MCP-less for the session. In multi-profile processes this retry runs under the
    # CALLER's profile context (agent build binds the session profile's HERMES_HOME first), so a launch
    # profile with no mcp_servers no longer starves selected profiles of discovery (#67605). Gated on
    # _mcp_discovery_enabled so non-MCP sessions never pay the tools.mcp.client import on the per-agent-build
    # wait path.
    if not _mcp_discovery_enabled:
        return
    _spawn_discovery(("debug", "TUI MCP discovery retry-spawn failed"))
    _mcp_startup_call("wait_for_mcp_discovery", timeout)


def mcp_discovery_in_flight() -> bool:
    """True if ANY background MCP discovery thread is still running: the late-refresh
    scheduler calls this regardless of surface, so it MUST consult both owners.

    There are two independent discovery-thread owners by surface: the stdio ``hermes --tui`` path spawns ITS
    thread here (``_mcp_discovery_thread``), while the desktop app + dashboard WebSocket sidecar
    (``tui_gateway/ws.py``) and ``hermes dashboard`` spawn theirs via
    ``hermes_cli.mcp_startup.start_background_mcp_discovery``. The late-refresh scheduler imports this
    function regardless of surface, so it MUST consult both — checking only the entry thread left the
    desktop/dashboard surfaces with no late refresh, so a slow MCP server's tools never surfaced for the
    whole session (#51587).
    """
    thread = _mcp_discovery_thread
    if thread is not None and thread.is_alive():
        return True
    return _mcp_startup_call("mcp_discovery_in_flight", default=False)


def join_mcp_discovery(timeout: float | None = None) -> bool:
    """Join both discovery owners; True once neither is alive. Accepts an unbounded wait
    (off-critical-path late-refresh waiter); ``timeout`` bounds EACH join, entry thread first.

    Joins both discovery-thread owners (see ``mcp_discovery_in_flight``): the entry thread first, then the
    ``hermes_cli.mcp_startup`` thread used by the desktop/dashboard surfaces. See #51587.
    """
    entry_done = True
    thread = _mcp_discovery_thread
    if thread is not None:
        thread.join(timeout=timeout)
        entry_done = not thread.is_alive()
    return entry_done and _mcp_startup_call("join_mcp_discovery", timeout=timeout, default=True)


# Spurious stdin-EOF recovery tracker (shared open-file-description O_NONBLOCK flip).
_recovery_times: list[float] = []


def _has_configured_mcp_servers() -> bool:
    """Delegate to the shared native and portable MCP startup gate."""
    from hermes_cli.mcp_startup import _has_configured_mcp_servers as configured
    return configured()


def ensure_mcp_discovery_started() -> None:
    """Start background MCP discovery for the current profile context, once per profile home.
    ``main()`` calls this for stdio; ``server._start_agent_build`` also calls it AFTER binding the
    session profile's HERMES_HOME.

    WebSocket/Desktop entrypoints can accept sessions without running ``main()``, so the agent-build path
    (``server._start_agent_build``) also calls it AFTER binding the session profile's HERMES_HOME override —
    the shared owner in ``hermes_cli.mcp_startup`` captures the caller's context-local override and
    propagates it into the discovery thread, so discovery reads the SELECTED profile's ``mcp_servers``, not
    the launch profile's. The discovery slot in ``hermes_cli.mcp_startup`` is keyed by profile home, so
    every profile a shared backend serves discovers its own ``mcp_servers`` (#67605).
    """
    global _mcp_discovery_enabled
    if not _has_configured_mcp_servers():
        return
    _mcp_discovery_enabled = True
    _spawn_discovery(("warning", "Background MCP tool discovery failed to start"))


def _write_or_exit(payload: dict, reason: str) -> None:
    if not write_json(payload):
        _log_exit(reason)
        sys.exit(0)


def _claim_launch_home():
    """Reserve the launch home exactly as the gateway does, or None when it is already owned.

    No product surface launches this standalone stdio server any more: Ink and Desktop attach to
    the profile's gateway over WS (``ui-tui/scripts/gateway_bootstrap.py``). Dev harnesses still
    run it against a sandbox home (``apps/desktop/e2e/real-session-builder.ts``), and it opens that
    home's ``state.db`` as a writer, so it must be the home's only owner: the gateway's
    ``gateway.lock`` reservation refuses it beside a live gateway (or a second entry), and holding
    that lock keeps a gateway from starting on the home while this process writes."""
    from gateway.runtime_ownership import OwnershipConflict, process_ownership
    home = server._launch_home()
    try:
        process_ownership.reserve([home])
    except OwnershipConflict:
        return None
    return home


def main():
    home = _claim_launch_home()
    if home is None:
        _log_exit(f"refused: {server._launch_home()} is owned by a running gateway; attach to it instead")
        sys.exit(1)
    try:
        _serve()
    finally:
        from gateway.runtime_ownership import process_ownership
        process_ownership.release(home)


def _serve():
    # stdout is this process's JSON-RPC client channel: peer-less global broadcasts belong on it.
    server._stdio_is_rpc_channel = True
    try:
        server.install_tui_message_injector()
    except Exception:
        logger.warning("TUI message injector did not install", exc_info=True)
    _close_rpc_stdin_on_exec()
    _install_sidecar_publisher()
    from hermes_cli.observability.shared_metrics_process import begin_process

    begin_process("tui")
    from hermes_cli.observability.shared_metrics_disabled import set_process_surface
    set_process_surface("tui_gateway")

    # One TLS authority: trust the OS store process-wide before any
    # outbound call resolves a CA bundle (see agent/ssl_verify.py).
    try:
        from agent.ssl_verify import install_truststore

        install_truststore()
    except Exception:
        logger.debug("truststore install skipped", exc_info=True)

    # The heartbeat row lets the orphan sweep tell "live but idle" from "truly orphaned",
    # so it must start BEFORE the sweep.
    for start, what in (
            (server._start_backend_heartbeat_refresher, "backend heartbeat refresher start"),
            (server._schedule_startup_orphan_sweep, "startup orphan sweep scheduling"),
            (server._start_cache_expiry_compactor, "cache-expiry compactor start")):
        try:
            start()
        except Exception:
            logger.warning("%s failed", what, exc_info=True)

    # Backgrounded so a dead MCP server can't freeze startup; _make_agent briefly joins it.
    ensure_mcp_discovery_started()

    # change_events: clients demote legacy polls; replay_epoch: WS restart detection.
    _write_or_exit({
        "jsonrpc": "2.0", "method": "event",
        "params": {"type": "gateway.ready", "payload": {
            "skin": resolve_skin(), "change_events": True, "replay_epoch": replay_epoch()}}},
        "startup write failed (broken stdout pipe before first event)")

    # Live-apply skins Hermes activates mid-conversation.
    server._ensure_skin_watcher()

    # Warm the /model picker's provider-models cache in this idle window (fire-and-forget).
    try:
        from hermes_cli.model_switch_providers import prewarm_picker_cache_async
        prewarm_picker_cache_async()
    except Exception:
        logger.debug("picker cache prewarm (tui) failed to start", exc_info=True)

    while True:
        raw = sys.stdin.readline()
        if not raw:
            # Spurious (child flipped O_NONBLOCK on the shared description) or genuine EOF?
            if not handle_spurious_eof(_recovery_times, _log_exit):
                break
            continue
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            _write_or_exit(
                {"jsonrpc": "2.0", "error": {"code": -32700, "message": "parse error"}, "id": None},
                "parse-error-response write failed (broken stdout pipe)")
            continue

        method = req.get("method") if isinstance(req, dict) else None
        try:
            resp = dispatch(req)
        except Exception as exc:
            # Pool-routed handlers already turn failures into this response; keep an
            # inline handler from taking down the stdio reader before it can reply.
            rid = req.get("id") if isinstance(req, dict) else None
            logger.exception("inline RPC handler failed for method=%r id=%r", method, rid)
            # The crash log is where "gateway exited" forensics start; a survived crash
            # must leave the same trail or the degraded reply looks like a client bug.
            _append_crash_log(
                f"inline dispatch crash · {time.strftime('%Y-%m-%d %H:%M:%S')} · method={method!r}",
                lambda f: f.write(traceback.format_exc()))
            resp = _err(rid, -32000, f"handler error: {exc}")
        if resp is not None:
            _write_or_exit(
                resp, f"response write failed for method={method!r} (broken stdout pipe)")


if __name__ == "__main__":
    main()
