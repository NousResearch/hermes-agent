"""A request that fails before the gateway runs a turn says why, in the JSON-RPC error itself.

The SDK answers any exception with ``-32603 Internal error`` and ``str(exc)`` in ``data.details``: empty for a
timeout, an internal code (``not_found``) for a refusal. Here the error's ``message`` becomes a sentence, and
``data`` gains the ``error_surface`` a failed turn already carries (``gateway_server._turn_failed``). The
JSON-RPC code and a non-empty ``details`` stay as they were, for clients that match on them.
"""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from typing import Any

import acp

from agent.error_surface import LAYER_GATEWAY
from hermes_cli.gateway_client import (
    DISCONNECTED, NO_ANSWER, NOT_SENT, GatewayClientError, GatewayUnavailableError, _bounded_reason,
)

#: Whether the running ``session/prompt`` may have reached the gateway, in this send or in the lost one it repeats.
#: From then on no failure proves that the message did not arrive, except the answers in ``_REFUSED``.
SENT: ContextVar[bool] = ContextVar("acp_prompt_sent", default=False)

#: The gateway did not take the message. It looks for an earlier send of the same message before it answers so, which
#: makes them true for a repeat too. ``unknown_execution`` says itself what was kept.
_REFUSED = frozenset({"session_busy", "queue_full", "unknown_execution"})
_RETRYABLE = frozenset({"session_busy", "queue_full", "storage_unavailable"})
_NOT_READY = {
    "starting": "Hermes' background gateway did not become ready in time. Wait a moment and try again; "
                "if it keeps happening, run `hermes gateway restart`.",
    "draining": "Hermes' background gateway is restarting. Try again in a moment.",
}
_UNAVAILABLE = "Hermes' background gateway could not be started or reached. Run `hermes doctor` to see why."
_NOT_FOUND = ("Hermes cannot find this chat; it may have been closed or deleted. "
              "Open it again from your chat list or start a new one.")
_LOST = ("The connection to Hermes' background gateway was lost, and it is not known whether this finished. "
         "Check the chat before you try again.")
_UNSENT_TIMEOUT = "Hermes is taking too long to answer. Your message was not sent; try again in a moment."
#: How the sentence starts once the message may have arrived: the cause, without a verdict on the message.
_AFTER_SENDING = {
    "gateway_timeout": NO_ANSWER,
    "gateway_connection": "The connection to Hermes' background gateway was lost.",
    "gateway_unavailable": "Hermes' background gateway cannot be reached right now. "
                           "If it stays that way, run `hermes doctor` to see why.",
}
_MAYBE_SENT = " Your message may already have reached it. Check the chat before you send it again."


def _config_problem() -> str | None:
    """The gateway names no reason when config.yaml cannot be read; this process reads the same file."""
    from hermes_cli.config_read_errors import unreadable_config_issue
    issue = unreadable_config_issue()
    return f"{issue.message} {issue.hint}" if issue is not None else None


def _explain(exc: Exception) -> tuple[str, str, bool]:
    """``(sentence, error_surface code, retryable)``. Blocking: it may read config.yaml."""
    text = str(exc)
    if isinstance(exc, TimeoutError):
        return NO_ANSWER, "gateway_timeout", True
    if isinstance(exc, GatewayUnavailableError):
        return _NOT_READY.get(exc.state, _UNAVAILABLE), "gateway_unavailable", exc.state in _NOT_READY
    if text == "not_found":
        return _NOT_FOUND, text, False
    if text == "request_failed" and (problem := _config_problem()):
        return problem, "config_invalid", False
    if _bounded_reason(text):
        return f"Hermes did not accept this request ({text}).", text, text in _RETRYABLE
    if text.startswith("unknown_execution: "):
        return text.removeprefix("unknown_execution: "), "unknown_execution", False
    if text == DISCONNECTED:
        return _LOST, "gateway_connection", False
    connection = text == NOT_SENT or text.startswith("Gateway connection")
    return text, "gateway_connection" if connection else "request_failed", connection


def request_error(exc: Exception, *, prompt: bool) -> acp.RequestError:
    sentence, code, retryable = _explain(exc)
    if prompt and SENT.get():
        if code not in _REFUSED:
            cause = _AFTER_SENDING.get(code, f"Hermes could not confirm what happened to this request ({code}).")
            sentence, retryable = cause + _MAYBE_SENT, False
    elif prompt and sentence == _LOST:
        sentence, retryable = NOT_SENT, True
    elif prompt and code == "gateway_timeout":
        sentence = _UNSENT_TIMEOUT
    elif prompt and sentence != NOT_SENT and code != "unknown_execution":  # those two say it themselves
        sentence += " Your message was not sent."
    surface = {"layer": LAYER_GATEWAY, "code": code, "retryable": retryable, "message": sentence}
    return acp.RequestError(-32603, sentence, {"details": str(exc) or sentence, "error_surface": surface})


class ExplainedErrors:
    """The connection's handler; a gateway failure it lets through is answered with its explanation."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler

    async def __call__(self, method: Any, params: Any, is_notification: bool) -> Any:
        try:
            return await self._handler(method, params, is_notification)
        except (GatewayClientError, TimeoutError) as exc:
            if is_notification or str(exc).startswith("{"):  # an admitted turn's own error data
                raise
            # ``to_thread`` carries this request's ``SENT`` along.
            raise await asyncio.to_thread(request_error, exc, prompt=method == "session/prompt") from exc


def install_explained_errors(connection: Any) -> None:
    """Wrap the live ``acp`` connection's handler (a test double without one is left alone)."""
    handler = getattr(connection, "_handler", None)
    if callable(handler) and not isinstance(handler, ExplainedErrors):
        connection._handler = ExplainedErrors(handler)
