"""Host routing for ``PluginContext.inject_message``: classic CLI REPL, Ink TUI / desktop, messaging
gateway (existing ``session_key`` or a new session at ``origin``)."""
from __future__ import annotations

import concurrent.futures
import inspect
import logging
import time
from collections.abc import Mapping
from typing import Any, Optional

logger = logging.getLogger("hermes_cli.plugins")


def inject_plugin_message(
    ctx: Any, content: str, role: str, *, session_key: Optional[str],
    origin: Optional[Mapping[str, Any]],
) -> bool:
    manager = ctx._manager
    msg = content if role == "user" else f"[{role}] {content}"
    cli = manager._cli_ref
    # An origin names a messaging chat; the local REPL is never that chat.
    if cli is not None and origin is None:
        queue_ = cli._interrupt_queue if getattr(cli, "_agent_running", False) else cli._pending_input
        from hermes_cli.cli_loops_mixin import AutomaticPrompt
        queue_.put(AutomaticPrompt(msg))
        return True
    if session_key and origin is not None:
        logger.warning("inject_message: pass session_key or origin, not both")
        return False
    # Neither: the live gateway picks the chat (gateway/plugin_keyless_inject.py) from the session this
    # call works for, read here on the caller's own context; no gateway keeps main's refusal.
    keyless = not session_key and origin is None
    if keyless and not manager.has_gateway_message_injector:
        logger.warning("inject_message: gateway mode requires an existing session_key or an origin")
        return False
    if origin is not None and not isinstance(origin, Mapping):
        logger.warning("inject_message: origin must be a mapping in the SessionSource.to_dict() shape")
        return False
    if not ctx._gateway_injection_allowed():
        logger.warning("inject_message: gateway injection denied for plugin %s; set "
                       "plugins.entries.%s.allow_gateway_injection: true to allow it",
                       ctx.plugin_id, ctx.plugin_id)
        return False
    # TUI/desktop host is a different slot. It accepts only when it owns this
    # session_key; a miss falls through so a co-resident messaging gateway
    # still receives its own keys. An exception fails closed — do not also
    # hand the same text to the gateway.
    if session_key and manager.has_tui_message_injector:
        try:
            if manager.inject_tui_message(session_key=session_key, content=msg, plugin_id=ctx.plugin_id):
                return True
        except Exception:
            logger.warning("inject_message: TUI scheduling failed for plugin %s", ctx.plugin_id, exc_info=True)
            return False
    if not manager.has_gateway_message_injector:
        logger.warning("inject_message: no live gateway is available")
        return False
    # The manager's immutable home is the plugin's profile: the gateway creates an origin's session
    # there or nowhere, and a keyed local session must belong to it (never the ambient HERMES_HOME
    # of whatever thread called us).
    if keyless:
        from gateway.session_context import bound_session_key
        target: dict[str, Any] = {"keyless": True, "calling_session_key": bound_session_key(),
                                  "plugin_home": manager.home_path}
    elif origin is None:
        target = {"session_key": session_key, "plugin_home": manager.home_path}
    else:
        target = {"origin": dict(origin), "plugin_home": manager.home_path}
    try:
        return bool(manager.inject_gateway_message(**target, content=msg, plugin_id=ctx.plugin_id))
    except Exception:
        logger.warning("inject_message: gateway scheduling failed for plugin %s", ctx.plugin_id, exc_info=True)
        return False


_DURABLE_TIMEOUT_S = 30.0
_DURABLE_POLL_S = 0.25  # how often a waiting thread checks that the gateway loop is still there


def inject_plugin_message_durable(ctx: Any, content: str, *, session_key: str, delivery_id: str) -> bool:
    """``PluginContext.inject_message_durable``: only the live gateway's session authority answers.

    ``True`` is the authority's committed admission of ``(plugin, delivery_id)`` for this session key and
    body, created by this call or already there. Everything else is ``False`` and leaves nothing behind
    in another host: no classic CLI queue, TUI host or unkeyed adapter path stands in, because none of
    them can commit the keyed row. ``False`` after scheduling (timeout, the loop stopping) may still
    have committed; retrying the same id and body answers from that row."""
    if not ctx._gateway_injection_allowed():
        logger.warning("inject_message_durable: gateway injection denied for plugin %s; set "
                       "plugins.entries.%s.allow_gateway_injection: true to allow it", ctx.plugin_id, ctx.plugin_id)
        return False
    from hermes_cli.plugin_messages import _gateway_loop, _on_gateway_loop
    runner, loop = _gateway_loop()
    admit = getattr(runner, "_admit_durable_plugin_injection", None)
    if admit is None or loop is None:
        logger.warning("inject_message_durable: no live gateway with durable admission is available")
        return False
    if _on_gateway_loop():
        logger.warning("inject_message_durable: called from the gateway event loop; call it from a worker thread")
        return False
    from hermes_cli.plugin_cards import _schedule
    coro = admit(content=content, session_key=session_key, delivery_id=delivery_id,
                 plugin_id=ctx.plugin_id, plugin_home=ctx._manager.home_path)
    future = _schedule(runner, loop, coro)
    if future is None:
        return False
    deadline = time.monotonic() + _DURABLE_TIMEOUT_S
    while True:
        try:
            return future.result(max(0.0, min(_DURABLE_POLL_S, deadline - time.monotonic()))) is True
        except concurrent.futures.TimeoutError:
            if loop.is_closed():
                future.cancel()
                if inspect.getcoroutinestate(coro) == inspect.CORO_CREATED:
                    coro.close()  # the loop dropped its callbacks without ever starting the task
                return False
            if time.monotonic() >= deadline:
                logger.warning("inject_message_durable: no answer within %.0fs for plugin %s; retry the same "
                               "delivery id", _DURABLE_TIMEOUT_S, ctx.plugin_id)
                return False
        except concurrent.futures.CancelledError:
            return False
        except Exception:  # the admission's own failure: not committed as far as this call can tell
            logger.warning("inject_message_durable: admission failed for plugin %s", ctx.plugin_id, exc_info=True)
            return False
