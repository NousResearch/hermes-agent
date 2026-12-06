"""Hermes lifecycle dispatch for first-party observers and plugins."""

from __future__ import annotations

import logging
from typing import Any, List

logger = logging.getLogger(__name__)


def _observe(hook_name: str, **kwargs: Any) -> None:
    from agent.safe_worker_policy import safe_worker_enabled

    if safe_worker_enabled():
        return
    try:
        from hermes_cli.observability import observe_lifecycle

        observe_lifecycle(hook_name, **kwargs)
    except Exception:
        logger.warning("Built-in observability hook failed", exc_info=True)


def _plugin_hooks(hook_name: str, **kwargs: Any) -> list[Any]:
    from hermes_cli import plugins

    return plugins.invoke_hook(hook_name, **kwargs)


def invoke_hook(hook_name: str, **kwargs: Any) -> list[Any]:
    """Notify first-party observers, then invoke compatibility plugin hooks."""
    from agent.safe_worker_policy import safe_worker_enabled

    if safe_worker_enabled():
        return []
    _observe(hook_name, **kwargs)
    return _plugin_hooks(hook_name, **kwargs)


def invoke_policy_hook(hook_name: str, **kwargs: Any) -> tuple[list[Any], list[Any]]:
    """:func:`invoke_hook` for policy hooks that must be able to fail closed.

    Returns ``(results, failed_callbacks)``: the non-``None`` callback results and
    the callbacks that raised or timed out (bounded fail-closed hooks inject a
    block directive into ``results`` AND appear in ``failed_callbacks``, so a
    caller can tell "the policy decided no" from "the policy never decided").
    """
    from agent.safe_worker_policy import safe_worker_enabled

    if safe_worker_enabled():
        return [], []
    _observe(hook_name, **kwargs)
    from hermes_cli import plugins

    return plugins.invoke_policy_hook(hook_name, **kwargs)


async def ainvoke_hook(hook_name: str, **kwargs: Any) -> list[Any]:
    """:func:`invoke_hook` for callers on an event loop: same observers-then-plugins
    composition, with ``async def`` plugin callbacks awaited on that loop."""
    _observe(hook_name, **kwargs)
    from hermes_cli import plugins

    return await plugins.ainvoke_hook(hook_name, **kwargs)


def has_hook(hook_name: str) -> bool:
    """Return whether a first-party observer or plugin consumes a hook."""
    from agent.safe_worker_policy import safe_worker_enabled

    if safe_worker_enabled():
        return False
    try:
        from hermes_cli.observability import handles_hook

        if handles_hook(hook_name):
            return True
    except Exception:
        logger.warning("Unable to inspect built-in observability hooks", exc_info=True)

    from hermes_cli import plugins

    return plugins.has_hook(hook_name)


def hook_known_unused(hook_name: str) -> bool:
    """True when nothing in the active profile can consume *hook_name*, decided without loading
    plugins or reading config, so an event loop may ask before spending a thread on it: safe mode,
    or this profile's plugins already loaded with none registered for a hook no first-party observer
    handles. False means it may be consumed: ask :func:`has_hook` off the loop."""
    from agent.safe_worker_policy import safe_worker_enabled

    if safe_worker_enabled():
        return True
    from hermes_cli.observability.relay_shared_metrics import HANDLED_HOOKS

    if hook_name in HANDLED_HOOKS:
        return False
    from hermes_cli import plugins

    return plugins.hook_unused_nowait(hook_name)


def session_end_messages(results: Any) -> list[str]:
    """User-facing text from ``on_session_finalize`` results: a non-empty ``str`` or ``{"message": str}``.

    Surfaces show these out-of-band (CLI print, TUI system line, gateway chat send) — never as a model
    turn. ``on_session_end`` is per-turn and stays observer-only."""
    messages: list[str] = []
    for result in results or ():
        text = result.get("message") if isinstance(result, dict) else result
        if isinstance(text, str) and text.strip():
            messages.append(text.strip())
    return messages


def finalize_session(**kwargs: Any) -> list[Any]:
    """Notify observers and hard-close one core-owned Relay conversation."""
    _observe("on_session_finalize", **kwargs)

    session_id = str(kwargs.get("session_id") or "")
    if session_id:
        try:
            from agent import relay_runtime

            relay_runtime.SESSION_COORDINATOR.finalize_conversation(
                profile_key=relay_runtime.current_profile_key(),
                session_id=session_id,
            )
        except Exception:
            logger.warning("Core Relay session finalization failed", exc_info=True)

    return _plugin_hooks("on_session_finalize", **kwargs)
