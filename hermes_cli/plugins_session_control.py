"""Host routing for ``PluginContext.list_running_sessions`` / ``interrupt_session``.

Only the live messaging gateway runs session turns that can be enumerated or paused (a classic CLI
REPL or a TUI process has no cross-session runner), so both operations fail closed when no gateway
session-control host is published — the plugin gets ``[]`` / ``False``, never an exception. Mirrors
``plugins_injection.py``: the manager's immutable home is the plugin's profile, and the gateway
re-checks ownership per session key before acting."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("hermes_cli.plugins")


def list_running_sessions(ctx: Any) -> list[dict]:
    """Sessions of the calling plugin's profile with a turn in flight, each as
    ``{"session_key": str, "session_id": str | None, "model": str | None,
    "platform": str | None, "pending": bool}``.

    ``pending: True`` marks a queued follow-up still adopting its agent — no model or platform to
    report yet (both ``None``), but work in flight, so a plugin waiting for a true idle boundary
    sees it. Interrupts still refuse pending keys (a queued message is not a running turn).

    ``[]`` when no live gateway can answer (classic CLI / TUI-only process), and when the gateway
    enumeration itself fails — a plugin that needs to tell the two apart watches
    ``manager.has_gateway_session_control``."""
    manager = ctx._manager
    if not manager.has_gateway_session_control:
        logger.debug("list_running_sessions: no live gateway is available")
        return []
    control_kwargs = {
        "op": "list",
        "session_key": None,
        "plugin_home": manager.home_path,
        "plugin_id": ctx.plugin_id,
    }
    try:
        entries = manager.gateway_session_control(**control_kwargs)
    except Exception:
        logger.warning("list_running_sessions: gateway enumeration failed for plugin %s",
                       ctx.plugin_id, exc_info=True)
        return []
    return [dict(entry) for entry in (entries or []) if isinstance(entry, dict)]


def interrupt_session(ctx: Any, session_key: str) -> bool:
    """Request a hard interrupt of ``session_key``'s running turn on the live gateway.

    The same Stop a user sends: the turn is paused, not lost — its context is kept, and the next
    message in that chat resumes it. ``True`` means the gateway accepted the request (the interrupt
    itself runs asynchronously, generation-checked); ``False`` (logged) when no gateway is live,
    the plugin has not opted in with ``plugins.entries.<id>.allow_gateway_session_control: true``,
    the key names no running turn (queued ``pending`` turns are refused too — a queued message is
    not a running turn), or the session belongs to another profile."""
    manager = ctx._manager
    if not manager.has_gateway_session_control:
        logger.warning("interrupt_session: no live gateway is available")
        return False
    if not ctx._gateway_session_control_allowed():
        logger.warning(
            "interrupt_session: session control denied for plugin %s; set "
            "plugins.entries.%s.allow_gateway_session_control: true to allow it",
            ctx.plugin_id, ctx.plugin_id,
        )
        return False
    control_kwargs = {
        "op": "interrupt",
        "session_key": session_key,
        "plugin_home": manager.home_path,
        "plugin_id": ctx.plugin_id,
    }
    try:
        return bool(manager.gateway_session_control(**control_kwargs))
    except Exception:
        logger.warning("interrupt_session: gateway scheduling failed for plugin %s",
                       ctx.plugin_id, exc_info=True)
        return False
