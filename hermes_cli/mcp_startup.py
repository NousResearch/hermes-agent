"""Shared CLI/TUI-safe helpers for background MCP discovery."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, Optional, Set

from hermes_constants import hermes_home_key
from hermes_platform.host.facts import os_family

_mcp_discovery_lock = threading.Lock()
# Discovery slot per profile home (``hermes_home_key()`` follows the context-local HERMES_HOME
# override): a shared Desktop/dashboard backend serving several profiles runs one discovery per
# profile instead of the first profile to build an agent claiming the slot for everybody (#67605).
# A single-profile process has exactly one key, so behaviour is the old single-slot form.
_mcp_discovery_started: set[str] = set()
_mcp_discovery_thread: dict[str, threading.Thread] = {}
_mcp_discovery_deferred: Optional[threading.Timer] = None
# Process-wide MCP server-name allowlist derived from ``-t/--toolsets``.
# ``None`` = no filter (spawn every configured server). Set once at CLI
# startup by ``set_mcp_server_filter`` and honored by every discovery path
# in this module (inline, background, deferred), so a ``-t terminal``
# oneshot never cold-starts MCP subprocesses it cannot use.
_mcp_server_filter: Optional[list[str]] = None


@dataclass
class BootDiscovery:
    """A served profile's first discovery, owed since the gateway started serving it. ``run`` binds the
    profile itself and ``context`` is the gateway's, so a turn that starts it lends it nothing."""

    run: Callable[[], None]
    home: Optional[Path] = None
    context: Context = field(default_factory=copy_context)
    interrupted: bool = False  # the gateway is stopping: what waited for this must not start work


_boot_discoveries: dict[str, BootDiscovery] = {}
_WAIT_NOTICE_AFTER_S = 2.0
# An agent waits this long for servers whose tools nobody knows yet, counted from when discovery began, so later
# agents do not pay again. Healthy ones take well under a second, a first package download about three. A longer
# ``mcp_discovery_timeout`` of the user's wins.
_ANSWER_LIMIT_S = 5.0
_discovery_began: dict[str, float] = {}  # profile home -> when its latest discovery started
_one_turn_process = False  # a managed worker: the next turn's process connects anew
# Told to end. The interrupt bit alone is not enough: a discovery pass clears it just before it connects.
_stopped_discoveries: weakref.WeakSet[threading.Thread] = weakref.WeakSet()


def set_mcp_server_filter(toolsets: object) -> Optional[list[str]]:
    """Derive the MCP spawn allowlist from a ``-t/--toolsets`` value.

    Built-in toolset names in the list are harmless (they never match a
    configured ``mcp_servers`` key). ``all``/``*`` or an empty/absent value
    clears the filter. Returns the stored list for logging/tests.
    """
    global _mcp_server_filter
    names: list[str] = []
    if isinstance(toolsets, str):
        names = [t.strip() for t in toolsets.split(",") if t.strip()]
    elif isinstance(toolsets, (list, tuple, set)):
        for item in toolsets:
            names.extend(t.strip() for t in str(item).split(",") if t.strip())
    if not names or "all" in names or "*" in names:
        _mcp_server_filter = None
    else:
        _mcp_server_filter = names
    return _mcp_server_filter


def get_mcp_server_filter() -> Optional[list[str]]:
    return _mcp_server_filter


# Cap per-server causes so one pathological error (a wrapped traceback, a
# provider dump) cannot turn a startup warning into a log flood.
_CAUSE_MAX_CHARS = 160
_CAUSE_MAX_SERVERS = 10


def _format_zero_connected_causes(status: list) -> str:
    """Render per-server causes for the zero-connected discovery warning.

    ``get_mcp_status()`` already carries why each configured server is not
    connected — ``status`` ("failed" / "connecting" / "disabled" /
    "configured") plus a recorded ``error`` for failures — and the warning
    threw all of it away, leaving operators a generic line and no way to tell
    an auth failure from a server that never started.

    Returns ``""`` when there is nothing to add, so the caller's message is
    unchanged in that case. Never raises: a diagnostics helper must not be
    able to break startup.
    """
    try:
        parts: list[str] = []
        for entry in status or []:
            if not isinstance(entry, dict) or entry.get("connected"):
                continue
            name = str(entry.get("name") or "?")
            state = str(entry.get("status") or "unknown")
            cause = entry.get("error")
            if cause:
                text = str(cause).strip().replace("\n", " ")
                try:
                    from agent.redact import redact_sensitive_text

                    text = redact_sensitive_text(text)
                except Exception:
                    # Redaction unavailable — drop the body rather than risk
                    # writing a token into the log.
                    text = "(error withheld: redaction unavailable)"
                if len(text) > _CAUSE_MAX_CHARS:
                    text = text[:_CAUSE_MAX_CHARS - 1] + "\u2026"
                parts.append(f"{name} [{state}]: {text}")
            else:
                parts.append(f"{name} [{state}]")
        if not parts:
            return ""
        shown = parts[:_CAUSE_MAX_SERVERS]
        omitted = len(parts) - len(shown)
        rendered = "; ".join(shown)
        if omitted > 0:
            rendered += f"; (+{omitted} more)"
        return f" — {rendered}"
    except Exception:
        return ""


def _has_configured_mcp_servers() -> bool:
    """Cheap config probe so non-MCP users avoid importing the MCP stack."""
    try:
        from hermes_cli.config import read_raw_config

        raw_config = read_raw_config() or {}
        if isinstance(raw_config.get("mcp_servers"), dict) and raw_config["mcp_servers"]:
            return True
        from hermes_cli.agent_plugins import has_enabled_agent_plugin_mcp

        return has_enabled_agent_plugin_mcp(raw_config)
    except Exception:
        return True  # conservative: still try discovery in the background; startup can't block


def _discovery_registered_servers(status) -> bool:
    """True when a discovery run left servers usable: a live session OR a lazy registration.

    A ``lazy: true`` server never connects until first use, so an all-lazy config (the
    memory-saving setup the feature exists for) looked like a run that achieved nothing:
    the zero-connected warning fired on every startup and the retry path re-ran discovery
    on every later call (#111717).
    """
    return any(entry.get("connected") or entry.get("status") == "lazy" for entry in (status or []))


def _any_mcp_connected() -> bool:
    from tools.mcp.manager import get_mcp_status

    return _discovery_registered_servers(get_mcp_status() or [])


def _servers_awaiting_connect() -> list[str]:
    from tools.mcp.manager import mcp_servers_awaiting_connect

    pending = mcp_servers_awaiting_connect()
    return pending if _mcp_server_filter is None else [n for n in pending if n in _mcp_server_filter]


def start_background_mcp_discovery(*, logger, thread_name: str) -> None:
    """Spawn one background MCP discovery thread per profile home.

    If the first run exits without connecting any server (e.g. startup cancellation / OOM restart),
    later calls may retry instead of pinning the profile in "already started" with zero MCP tools.
    Likewise a server added to ``mcp_servers`` after that run (``hermes mcp add`` against a running
    Desktop backend) is connected by the next call, which every agent build makes, so a new session
    gets its tools without a reload (#76954). Discovery is additive: live servers are untouched.
    """
    home_key = hermes_home_key()
    with _mcp_discovery_lock:
        if home_key in _mcp_discovery_started:
            thread = _mcp_discovery_thread.get(home_key)
            if thread is not None and thread.is_alive():
                return
            try:
                connected = _any_mcp_connected()
                pending = _servers_awaiting_connect() if connected else []
            except Exception:
                return
            if connected and not pending:
                return
            if connected:
                logger.info("MCP server(s) %s not connected yet; running discovery", ", ".join(pending))
            else:
                logger.warning(
                    "Background MCP discovery previously exited with no connected "
                    "servers; retrying discovery thread"
                )
            _mcp_discovery_started.discard(home_key)
            _mcp_discovery_thread.pop(home_key, None)

        _mcp_discovery_started.add(home_key)
        if not _has_configured_mcp_servers():
            return

        # Bare threads start from an empty context: run discovery under a copy of the caller's, so
        # the context-local HERMES_HOME override (multi-profile dashboard/desktop backends, #67605)
        # AND the profile's secret scope reach it. Without the scope a session switched to profile
        # X would discover the LAUNCH profile's mcp_servers, and ``${TOKEN}`` interpolation / the
        # stdio child env would fail closed (multiplex) or resolve the launch profile's value.
        # The config gate above already runs on the caller's thread, so it sees the same context.
        def _discover() -> None:
            try:
                _discover_mcp_tools_without_interactive_oauth()
                try:
                    if not _any_mcp_connected():
                        from tools.mcp_tool_discovery import get_mcp_status

                        logger.warning(
                            "Background MCP discovery completed with zero "
                            "connected servers%s",
                            _format_zero_connected_causes(get_mcp_status() or []),
                        )
                except Exception:
                    logger.debug("Failed to inspect MCP status after background discovery", exc_info=True)
            except Exception:
                logger.debug("Background MCP tool discovery failed", exc_info=True)

        _spawn_discovery(home_key, _discover, copy_context(), thread_name)


def _spawn_discovery(home_key: str, discover: Callable[[], None], context: Context, name: str) -> threading.Thread:
    """Run *discover* in *home_key*'s slot. The caller holds ``_mcp_discovery_lock``."""
    from tools.context import set_interrupt

    def _run() -> None:
        try:
            discover()
        finally:
            with _mcp_discovery_lock:
                if _mcp_discovery_thread.get(home_key) is thread:  # a stopped one may have a successor
                    del _mcp_discovery_thread[home_key]
                    _boot_discoveries.pop(home_key, None)
            # The interrupt is keyed by thread ident, which the next thread started can reuse.
            set_interrupt(False)

    thread = threading.Thread(target=context.run, args=(_run,), name=name, daemon=True)  # health: allow HX012 -- runs in *context*
    _mcp_discovery_started.add(home_key)
    _mcp_discovery_thread[home_key] = thread
    _discovery_began[home_key] = time.monotonic()
    thread.start()
    return thread


def _resolve_discovery_timeout(explicit: float | None, *, single_query: bool = False) -> float:
    """Resolve the MCP discovery wait bound: explicit arg > config.yaml > ``DEFAULT_CONFIG``.

    Lazy and fail-safe: a missing/invalid value or broken config falls back to a short bound so
    startup can never hang or crash.
    """
    if explicit is not None:
        return explicit
    key = "mcp_single_query_discovery_timeout" if single_query else "mcp_discovery_timeout"
    fallback = 15.0 if single_query else 1.5
    try:
        from hermes_cli.config import load_config, DEFAULT_CONFIG

        default = float(DEFAULT_CONFIG.get(key, fallback))
    except Exception:
        return fallback
    try:
        val = float((load_config() or {}).get(key, default))
        return val if val > 0 else default
    except Exception:
        return default


# GIL budget for discovery: the discovery thread does bursty CPU work (mcp/pydantic imports,
# JSON-RPC schema parsing, tool registration) that, at the default 5 ms switch interval, rides
# the GIL convoy effect and can starve concurrent threads — the agent-build thread and the main
# event loop — for tens of seconds (#60371: "agent initialization timed out" after a serve
# restart, _wait_agent(30s) error 5032). While discovery runs we drop the switch interval so its
# CPU bursts are sliced finely enough that waiters stay responsive, then restore it.
_DISCOVERY_SWITCH_INTERVAL_S = 0.001 if os_family() == "win32" else 0.0005  # Windows rounds down to whole ms; 0 would spin
_gil_budget_lock = threading.Lock()
_gil_budget_holders = 0
_gil_budget_prev = 0.0


@contextmanager
def _discovery_gil_budget() -> Iterator[None]:
    """Temporarily lower the interpreter switch interval so discovery's CPU work can't
    monopolize the GIL against concurrent threads (see _DISCOVERY_SWITCH_INTERVAL_S). Profiles
    discover side by side: the first in saves the interval and the last out restores it."""
    global _gil_budget_holders, _gil_budget_prev
    with _gil_budget_lock:
        if not _gil_budget_holders:
            _gil_budget_prev = sys.getswitchinterval()
            sys.setswitchinterval(_DISCOVERY_SWITCH_INTERVAL_S)
        _gil_budget_holders += 1
    try:
        yield
    finally:
        with _gil_budget_lock:
            _gil_budget_holders -= 1
            if not _gil_budget_holders:
                sys.setswitchinterval(_gil_budget_prev)


def _discover_mcp_tools_without_interactive_oauth() -> None:
    """Run MCP discovery without letting OAuth read from the user's stdin."""
    try:
        from tools.mcp.auth import suppress_interactive_oauth
    except Exception:
        suppress_interactive_oauth = nullcontext

    with _discovery_gil_budget(), suppress_interactive_oauth():
        from tools.mcp.manager import discover_mcp_tools

        # Only pass the kwarg when a filter is set: many tests (and any
        # out-of-tree caller) stub discover_mcp_tools with a zero-arg
        # callable, and the unfiltered call shape is unchanged.
        if _mcp_server_filter is None:
            discover_mcp_tools()
        else:
            discover_mcp_tools(allowed_mcp_names=_mcp_server_filter)


def defer_background_mcp_discovery(*, logger, thread_name: str, delay: float | None) -> None:
    """Arm ``start_background_mcp_discovery`` to run ``delay`` seconds from now.

    Used by the Desktop ``serve`` backend after its socket is announced: the thread's first act is
    the ~350ms ``mcp`` SDK import, which would hold the GIL against the renderer's connect + first
    hydration reads (or the web_server import) if started earlier.

    ``delay=None`` arms without a clock: the standalone dashboard fires it from the first ``/api/ws``
    client (``start_deferred_mcp_discovery_now``) or the first agent build (``wait_for_mcp_discovery``),
    so an idle, unvisited dashboard never spawns the configured stdio MCP servers (#58733).
    """
    global _mcp_discovery_deferred
    with _mcp_discovery_lock:
        if hermes_home_key() in _mcp_discovery_started or _mcp_discovery_deferred is not None:
            return

        def _fire() -> None:
            global _mcp_discovery_deferred
            with _mcp_discovery_lock:
                _mcp_discovery_deferred = None
            start_background_mcp_discovery(logger=logger, thread_name=thread_name)

        # ``None`` builds the Timer only as the holder of ``_fire``; it is never started and
        # ``start_deferred_mcp_discovery_now`` runs ``timer.function()`` directly.
        timer = threading.Timer(0 if delay is None else delay, _fire)
        timer.daemon = True
        timer.name = f"{thread_name}-deferred"
        _mcp_discovery_deferred = timer
        if delay is not None:
            timer.start()


def start_deferred_mcp_discovery_now() -> None:
    """Run an armed deferred start immediately (idempotent, thread-safe)."""
    global _mcp_discovery_deferred
    with _mcp_discovery_lock:  # take the slot atomically: two racing first clients fire once
        timer, _mcp_discovery_deferred = _mcp_discovery_deferred, None
    if timer is None:
        return
    timer.cancel()
    timer.function()


def wait_for_mcp_discovery(timeout: float | None = None, *, single_query: bool = False) -> None:
    """Before the first tool snapshot: register the tools each server had last time, then wait for background MCP
    discovery only while a server without saved tools has neither answered nor failed.

    ``single_query`` uses ``mcp_single_query_discovery_timeout`` (15s vs 1.5s) because one-shot
    sessions have no second turn to recover.
    """
    start_deferred_mcp_discovery_now()
    thread = _current_home_thread()
    if thread is not None and thread.is_alive():
        limit = _resolve_discovery_timeout(timeout, single_query=single_query)
        _wait_for_unknown_servers(thread, time.monotonic() + limit)


def _wait_for_unknown_servers(thread: threading.Thread, give_up_at: float,
                              go_on: Callable[[list[str]], bool] = lambda _names: True) -> list[str]:
    """Offer the saved tools, then wait for *thread* while a server without any is still to answer. Returns those
    that did not. *go_on* gets their names every round and ends the wait with False."""
    from tools.mcp import manager
    try:
        waiting = manager.offer_saved_tools(_mcp_server_filter)
    except Exception:
        logging.getLogger(__name__).warning("Saved MCP tool lists could not be offered", exc_info=True)
        waiting = None
    # None: no server to go by, and discovery ends by itself.
    while waiting != [] and thread.is_alive() and time.monotonic() < give_up_at and go_on(waiting or []):
        thread.join(0.05)
        waiting = waiting and manager.mcp_servers_unanswered(waiting)
    return waiting if waiting and thread.is_alive() else []


def first_connection_wait() -> float:
    """Seconds a tool call may wait for its server's first connection. A chat can call again later. A one-shot run
    and a scheduled job cannot: there the call may wait as long as the start of the run did before."""
    from approval.context import _is_cron_approval_context
    from gateway.session_finite import is_finite_turn
    if _is_cron_approval_context():
        return float("inf")  # the connect limits end it
    if not (is_finite_turn() or _one_turn_process):
        return 1.0
    limit = _resolve_discovery_timeout(None, single_query=True)
    return max(1.0, _discovery_began.get(hermes_home_key(), 0.0) + limit - time.monotonic())


def _current_home_thread() -> Optional[threading.Thread]:
    """Discovery thread for the profile home the caller is scoped to, if any."""
    return _mcp_discovery_thread.get(hermes_home_key())


def mcp_discovery_in_flight() -> bool:
    """True if THIS module's discovery thread (for the current profile home) is still running.

    Mirrors ``tui_gateway.entry.mcp_discovery_in_flight``; surfaces that start discovery here
    (desktop, dashboard sidecar) populate this thread, so the late-refresh scheduler consults both.

    Those processes populate THIS module's ``_mcp_discovery_thread``, not ``tui_gateway.entry``'s, so the
    late-refresh scheduler must consult both to decide whether a slow server's tools are still pending (see
    #51587).
    """
    thread = _current_home_thread()
    return thread is not None and thread.is_alive()


def join_mcp_discovery(timeout: float | None = None) -> bool:
    """Block up to ``timeout`` for THIS module's discovery; True once complete, False if still
    running. For the off-critical-path late-refresh waiter (accepts a long wait, reports outcome)."""
    thread = _current_home_thread()
    if thread is None:
        return True
    thread.join(timeout=timeout)
    return not thread.is_alive()


def queue_boot_mcp_discovery(runs: dict[str, BootDiscovery]) -> dict[str, BootDiscovery]:
    """Return the pending discovery for each home, shared by early waiters and adapter startup."""
    with _mcp_discovery_lock:
        return {key: _boot_discoveries.setdefault(key, boot) for key, boot in runs.items()}


def drop_boot_mcp_discovery(queued: Mapping[str, BootDiscovery]) -> None:
    """A slow sibling can keep this batch alive past removal and re-addition of a home."""
    with _mcp_discovery_lock:
        for key, boot in queued.items():
            if _boot_discoveries.get(key) is boot:
                del _boot_discoveries[key]


def start_boot_mcp_discovery(home_key: str, boot: BootDiscovery) -> Optional[threading.Thread]:
    """Start or join only the discovery this caller queued or observed."""
    with _mcp_discovery_lock:
        if _boot_discoveries.get(home_key) is not boot:
            return None
        thread = _mcp_discovery_thread.get(home_key)
        if thread is not None:
            return thread
        return _spawn_discovery(home_key, boot.run, boot.context, "gateway-mcp-discovery")


def discovery_stopped() -> bool:
    """Whether the calling thread is a discovery that was told to end, however long ago."""
    return threading.current_thread() in _stopped_discoveries


def stop_boot_mcp_discovery(home_key: str, timeout: float = 5.0) -> None:
    """Drop the home's discovery and interrupt a running one, so a profile being removed gets no
    late connection, not even from a discovery that outlives *timeout*. Blocks up to *timeout*."""
    from tools.context import set_interrupt
    with _mcp_discovery_lock:
        _boot_discoveries.pop(home_key, None)
        thread = _mcp_discovery_thread.pop(home_key, None)  # the profile served again starts its own
        if thread is None:
            return
        _stopped_discoveries.add(thread)
    set_interrupt(True, thread.ident)
    thread.join(timeout)
    set_interrupt(False, thread.ident)


def interrupt_boot_mcp_discovery() -> None:
    """The whole gateway is stopping and its grace is spent: end every discovery, and with it the waits
    of turns that have no agent to interrupt yet."""
    from tools.context import set_interrupt
    with _mcp_discovery_lock:
        for boot in _boot_discoveries.values():
            boot.interrupted = True
        running = [_mcp_discovery_thread.get(key) for key in _boot_discoveries]
        _boot_discoveries.clear()
        # Under the lock a discovery needs to leave its slot: none can exit before its interrupt is set.
        for thread in running:
            if thread is not None:
                _stopped_discoveries.add(thread)
                set_interrupt(True, thread.ident)


def wait_for_boot_mcp_discovery(on_status: Callable[[str], None], stopped: Callable[[], bool] = lambda: False) -> bool:
    """:func:`settle_boot_mcp_discovery` ahead of a build: whether the caller may go on."""
    return settle_boot_mcp_discovery(on_status, stopped)[0]


def settle_boot_mcp_discovery(on_status: Callable[[str], None],
                              stopped: Callable[[], bool] = lambda: False) -> tuple[bool, list[str]]:
    """Before an agent fixes its tool list, while this profile's own first discovery runs (ahead of any profile
    queued before it): offer the saved tools and wait only for servers without any, ``_ANSWER_LIMIT_S`` at most.
    Returns whether the caller may go on, and the servers its agent starts without. It may not when *stopped* ended
    its wait (not the discovery others share), or the gateway is stopping. No-op once discovery is done, and outside
    a gateway. A wait someone would notice names the servers through *on_status*. Never blocks an event loop.
    """
    home_key = hermes_home_key()
    boot = _boot_discoveries.get(home_key)
    if boot is None or asyncio._get_running_loop() is not None:
        return True, []
    thread = start_boot_mcp_discovery(home_key, boot)
    if thread is None:
        return not boot.interrupted, []
    notice_at = time.monotonic() + _WAIT_NOTICE_AFTER_S

    def go_on(names: list[str]) -> bool:
        nonlocal notice_at
        # A background build has no agent to interrupt while discovery waits for a lock.
        if boot.interrupted or stopped():
            return False
        if time.monotonic() >= notice_at:
            from tools.mcp.manager import get_mcp_status
            names = names or [row["name"] for row in get_mcp_status() if row["status"] == "connecting"]
            on_status(f"Waiting for MCP servers to connect{': ' + ', '.join(names) if names else ''}")
            notice_at = float("inf")
        return True

    limit = max(_ANSWER_LIMIT_S, _resolve_discovery_timeout(None))
    lacks = _wait_for_unknown_servers(thread, _discovery_began.get(home_key, time.monotonic()) + limit, go_on)
    return not (boot.interrupted or stopped()), lacks


def connect_for_one_turn_process(allowed: list[str], *, logger) -> None:
    """A managed worker's servers, limited to *allowed*: a fresh interpreter with one turn to use them."""
    global _mcp_server_filter, _one_turn_process
    _mcp_server_filter, _one_turn_process = allowed, True
    ensure_mcp_discovery_before_agent_build(
        logger=logger, timeout=max(_ANSWER_LIMIT_S, _resolve_discovery_timeout(None)), thread_name="worker-mcp-discovery")


def ensure_mcp_discovery_before_agent_build(
    *,
    logger,
    timeout: float | None = None,
    single_query: bool = False,
    thread_name: str = "cli-mcp-discovery") -> None:
    """Give configured MCP tools a bounded chance to register before AIAgent.

    A scheduled job or a managed worker can construct ``AIAgent`` before any path started discovery, and
    ``wait_for_mcp_discovery()`` only joins an existing thread — so start discovery if needed, then
    wait up to the bound for servers without saved tools.
    """
    try:
        start_background_mcp_discovery(logger=logger, thread_name=thread_name)
        wait_for_mcp_discovery(timeout=timeout, single_query=single_query)
    except Exception:
        logger.debug("MCP discovery readiness check failed before agent build", exc_info=True)
