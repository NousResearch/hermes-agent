"""``gateway run --sessions-only``: a session owner that wakes no messaging bot and no cron ticker.

A standalone ``hermes dashboard``/``hermes serve`` hands its chats to the gateway through the session
relay, which starts an on-demand ``gateway run --idle-exit`` when none runs. For a user who never
installed or started a gateway, that daemon must serve sessions only: the local API and WebSocket, the
control socket, the session store, approvals and the dashboard's manual Run now. It must not connect
the profile's messaging platforms (Telegram, Discord, Slack, ...) or start the scheduled cron ticker,
which that user never asked to run.

The mode is published live on the control socket (``identify``/``status`` carry ``sessions_only: true``)
and in ``gateway.pid``'s ``argv``; never in ``gateway_state.json``, whose snapshot is merged across lives.
A client that wants the full gateway (``ensure_gateway_runtime`` with ``idle_exit`` and ``sessions_only``
both False: Desktop, ``hermes webapp``) replaces a sessions-only owner instead of attaching to it.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SESSIONS_ONLY_FLAG = "--sessions-only"

# Process-wide: one gateway process runs one mode, and ``identify`` has no runner to ask.
_active = False


def enable_sessions_only(runner: Any) -> None:
    """Mark this process (and *runner*) as a sessions-only gateway; called once, before ``runner.start``."""
    global _active
    _active = True
    runner._sessions_only = True
    logger.info("Sessions-only gateway: messaging platforms and the cron ticker stay off "
                "(manual Run now still works)")


def apply_sessions_only(runner: Any, sessions_only: bool) -> None:
    """The bootstrap's one call: enable the mode when ``gateway run --sessions-only`` asked for it."""
    if sessions_only:
        enable_sessions_only(runner)


def reset_sessions_only() -> None:
    """Forget the mode (tests, and a later in-process run that is not sessions-only)."""
    global _active
    _active = False


def sessions_only_active() -> bool:
    return _active


def runner_sessions_only(runner: Any) -> bool:
    """Whether *runner* serves sessions only (no messaging adapters may start)."""
    return getattr(runner, "_sessions_only", False) is True


def identity_fields() -> dict[str, Any]:
    """Extra ``identify``/``status`` fields: absent for a full gateway, so existing readers see no change."""
    return {"sessions_only": True} if _active else {}


def running_gateway_is_sessions_only(home: Path | None = None, pid: int | None = None) -> bool:
    """This profile's live gateway (or *home*'s gateway *pid*) is a ``gateway run --sessions-only`` (its
    PID record's argv): a full gateway the user starts replaces it instead of refusing as a duplicate."""
    from gateway.status import _read_pid_record, get_running_pid
    pid_path = Path(home) / "gateway.pid" if home is not None else None
    try:
        pid = pid if pid is not None else get_running_pid(pid_path)
        record = _read_pid_record(pid_path) if pid is not None else None
    except (OSError, ValueError, TypeError):
        return False
    argv = record.get("argv") if isinstance(record, dict) and record.get("pid") == pid else None
    return isinstance(argv, list) and SESSIONS_ONLY_FLAG in argv


def owner_is_sessions_only(home: Path, expected_pid: int | None = None) -> bool:
    """The live gateway answering for *home* runs ``--sessions-only`` (so it ticks no cron): *home*'s own
    gateway, else the default root's, which serves a satellite that has no gateway.pid of its own.
    ``get_running_pid`` proves that gateway from ``gateway.lock``'s record when ``gateway.pid`` is gone;
    the lock record carries the same argv, so the mode is read from the record that proved it live."""
    from gateway.status import _get_gateway_lock_path, _read_gateway_lock_record, get_running_pid
    from hermes_constants import get_default_hermes_root
    try:
        for owner in (Path(home), Path(get_default_hermes_root(home=home))):
            pid = get_running_pid(owner / "gateway.pid", cleanup_stale=False)
            if pid is not None and (expected_pid is None or pid == expected_pid):
                lock = _read_gateway_lock_record(_get_gateway_lock_path(owner / "gateway.pid")) or {}
                argv = lock.get("argv") if lock.get("pid") == pid else None
                return running_gateway_is_sessions_only(owner, pid) or (
                    isinstance(argv, list) and SESSIONS_ONLY_FLAG in argv)
    except (OSError, ValueError, TypeError):  # an unreadable owner proves nothing, as above
        return False
    return False


SESSIONS_ONLY_FIRE_ERROR = ("this gateway serves sessions only (started on demand for the dashboard or a "
                            "one-shot chat) and runs no scheduled jobs; start the full gateway to run them")

SESSIONS_ONLY_RECONCILE_ERROR = (
    "this gateway serves sessions only (started on demand for the dashboard or a one-shot chat); to run "
    "messaging platforms and scheduled jobs, start the full gateway: `hermes gateway run`, or `hermes gateway install` to run it as a service")
