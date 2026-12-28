"""Supervised dashboard retirement once it pins a superseded dependency generation.

The container's dashboard (``docker/s6-rc.d/dashboard/run``) boots once and runs for the life of the
container. Every dependency rebuild after that (a plugin install, a lazy extra) publishes a new
generation, but the dashboard keeps its boot-time lease on the old one, so the collector can never
reclaim it and each superseded 1.5-2 GB generation stays on the volume (#137116).

Armed only with ``--external-supervisor`` (the s6 run script passes it; a foreground ``hermes
dashboard`` never does), this watchdog polls :func:`pm.generation_retirement.superseded_reason`.
Once this process pins a generation the install no longer selects, and nothing a user is in the
middle of lives in it, it retires through the same admission fence as the SSH code-skew watchdog
(``web_server_skew_exit``): no turn, cron job, delegation or pending human input, admission closed
before the exit. s6 restarts the dashboard on the selected generation; that process's watchdog then
collects what the old one pinned.

"Nothing a user is in the middle of" also covers what the fence's idle proof does not see: an open
browser connection (any WebSocket: chat terminal, console, chat sidebar, audio stream), a chat or
host terminal kept alive for a reattach (its PTY child, the embedded TUI and any ``tui_gateway`` it
started, is a separate process the exit would kill), an attached in-process chat session, and a
background process an agent started. These are checked once more while the fence holds admission
frozen, and a new terminal or console command reserves admission before it starts, so nothing can
start between that check and the exit. Every unreadable probe keeps the dashboard up.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from hermes_cli.web_server_skew_exit import DEFAULT_SKEW_POLL_S, _run_retirement_watchdog
from pm.generation_retirement import collect_unused, superseded_reason

_log = logging.getLogger(__name__)

# A restarted dashboard reclaims what its predecessor pinned on its first poll, then at most hourly:
# the collector keeps day-young generations, so a later pass reclaims those once they age out.
COLLECT_INTERVAL_S = 3600.0


def user_session_open() -> Optional[str]:
    """Name what a user still has open in this process, ``""`` when nothing, None when unreadable."""
    try:
        import tui_gateway.server as gateway
        from hermes_cli.web_server import app
        from hermes_cli.web_server_chat import PTY_REGISTRY
        from hermes_cli.web_server_mcp import pending_oauth_flow_count
        from terminal_backends.process_registry import process_registry

        sockets = getattr(app.state, "live_sockets", None)  # counted at the ASGI boundary when supervised
        if sockets is not None and sockets.live_count():
            return "browser connection"
        if PTY_REGISTRY.open_count():
            return "chat terminal"
        if any(registry.open_count() for registry in list(getattr(app.state, "_host_terminal_registries", ()))):
            return "host terminal"
        with gateway._sessions_lock:
            if gateway._sessions:
                return "chat session"
        if process_registry.has_any_active() or process_registry.pending_watchers:
            return "background process"
        if pending_oauth_flow_count():
            return "MCP sign-in"
        return ""
    except Exception:  # health: allow BLE001 -- an unreadable session table keeps the dashboard up
        _log.debug("dashboard session probe failed; staying up", exc_info=True)
        return None


class GenerationObserver:
    """``observe`` callback for ``_run_retirement_watchdog``: the retirement reason, or None to stay."""

    def __init__(self, project_root: Path, *, reason: Callable[[Path], Optional[str]] = superseded_reason,
                 sessions: Callable[[], Optional[str]] = user_session_open,
                 collect: Callable[[Path], object] = collect_unused,
                 now: Callable[[], float] = time.monotonic) -> None:
        self._root = project_root
        self._reason = reason
        self._sessions = sessions
        self._collect = collect
        self._now = now
        self._next_collect = 0.0
        self._held_by: Optional[str] = None

    def __call__(self) -> Optional[str]:
        reason = self._reason(self._root)
        if reason is None:
            if self._now() >= self._next_collect:
                self._next_collect = self._now() + COLLECT_INTERVAL_S
                self._collect(self._root)
            return None
        held_by = self._sessions()
        if held_by != "":
            if held_by != self._held_by:
                _log.info("dashboard restart for a new dependency generation waits: %s open",
                          held_by or "an unreadable session table")
            self._held_by = held_by
            return None
        return f"Dashboard: {reason}."

    def confirm(self) -> bool:
        """Still superseded (an update or publication may have started since) and nothing open, read
        again while the fence holds admission frozen."""
        return self._reason(self._root) is not None and self._sessions() == ""


def start_generation_watchdog(server, *, project_root: Path, observe: Optional[GenerationObserver] = None,
                              fence=None, poll_s: float = DEFAULT_SKEW_POLL_S,
                              max_polls: Optional[int] = None) -> threading.Thread:
    """Daemon thread that sets ``server.should_exit`` once the dashboard pins a superseded generation
    and is provably idle. Call only for a dashboard whose supervisor restarts it."""
    observer = observe or GenerationObserver(project_root)
    return _run_retirement_watchdog(server, observe=observer, fence=fence, poll_s=poll_s, max_polls=max_polls,
                                    thread_name="dependency-generation-watchdog", confirm=observer.confirm)
