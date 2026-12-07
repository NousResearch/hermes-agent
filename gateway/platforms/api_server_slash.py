"""Slash-command dispatch for the native api_server session-chat routes.

The session-chat routes (``POST /api/sessions/{session_id}/chat`` and ``.../chat/stream``) used to
pass every user message to the agent verbatim, so HTTP chat clients got no slash-command behaviour
while every messaging platform (``gateway/slash_commands.py``, TUI, Telegram, ...) does. This module
owns the minimal, safe subset the HTTP surface guarantees and is the one place those routes consult
before starting a turn.

Design mirrors the gateway's dominant pattern: a handler returns a plain reply string, the route
sends it as the assistant message, and the reply is NEVER persisted as agent output (the gateway
sends handler output directly; only agent turns write history). Unknown or platform-unsupported
commands get a clear plain-text refusal, so a leading ``/`` is never silently forwarded to the model
as free text. Genuine non-commands (``/Users/x/file.md``, ``//host``) fall through unchanged.

Commands needing live agent state that a fresh HTTP turn lacks (``/context``'s full gauge, ``/tools``
writes) degrade to what can be read statically rather than failing the route.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from agent.i18n import t

logger = logging.getLogger("gateway.platforms.api_server")

#: Commands the HTTP session-chat surface dispatches. Keep minimal and side-effect-light: read-only
#: introspection (``/help``, ``/context``, ``/tools``) plus the existing session model-lock
#: machinery (``/model``). Any other slash command is refused, never sent to the model.
SUPPORTED_COMMANDS = frozenset({"help", "model", "context", "tools"})


def detect_slash_command(message: str) -> Optional[tuple[str, str]]:
    """``(command, args)`` when *message* is a Hermes slash command, else None.

    Uses the repo's canonical detector (``hermes_cli.slash_detect.looks_like_slash_command``): a
    command's first word has no further ``/``, so file paths (``/Users/x/file.md``) and
    scheme-relative URLs (``//host``) stay plain text and reach the agent unchanged. A known
    command's name is canonicalized through the shared registry so aliases (``/ctx``) dispatch like
    their canonical command.
    """
    if not isinstance(message, str):
        return None
    # Cheap pre-check so the common non-slash turn skips the import entirely; the authoritative
    # decision is still the shared, dependency-free detector (never the interactive CLI module).
    if not message.startswith("/"):
        return None
    from hermes_cli.slash_detect import looks_like_slash_command
    if not looks_like_slash_command(message):
        return None
    parts = message.strip().split(None, 1)
    raw = parts[0][1:].lower().split("@", 1)[0]
    if not raw:
        return None
    from hermes_cli.commands import resolve_command
    definition = resolve_command(raw)
    return (definition.name if definition is not None else raw), (
        parts[1].strip() if len(parts) > 1 else "")


async def dispatch_session_slash_command(
    adapter: Any, *, session_id: str, message: str, gateway_session_key: Optional[str] = None,
) -> Optional[str]:
    """Dispatch *message* as a slash command and return the assistant reply text.

    Returns None when *message* is not a slash command, so the caller runs the agent turn exactly as
    before (byte-identical non-slash behaviour). Never raises for a bad or unknown command: the
    refusal string is itself the reply.
    """
    parsed = detect_slash_command(message)
    if parsed is None:
        return None
    command, args = parsed
    handler = _HANDLERS.get(command)
    if handler is None:
        return _refusal_reply(command)
    try:
        return await handler(adapter, session_id=session_id, args=args)
    except Exception:
        logger.exception("[api_server] session-chat slash command /%s failed", command)
        return f"Failed to run /{command}. Check the server logs for details."


# --------------------------------------------------------------------------- command handlers


async def _handle_help(adapter: Any, *, session_id: str, args: str) -> str:
    """``/help`` — the shared gateway catalog (built by the one registry-owned executor)."""
    from hermes_cli.slash_exec import CommandContext, execute_command
    return execute_command("help", CommandContext(surface="gateway", args=args)).text


async def _handle_tools(adapter: Any, *, session_id: str, args: str) -> str:
    """``/tools`` — read-only listing of the toolsets the api_server agent exposes.

    The CLI's ``/tools disable|enable`` mutates config for an interactive session; over HTTP only
    the read-only listing is safe, so any subcommand is ignored and the list is always shown.
    """
    return await asyncio.to_thread(_tools_listing)


def _tools_listing() -> str:
    from hermes_cli.config import load_config
    from tools.toolsets import _get_platform_tools, resolve_toolset
    try:
        config = load_config()
        enabled = _get_platform_tools(config, "api_server", include_default_mcp_servers=False)
    except Exception:
        logger.exception("[api_server] /tools listing failed")
        return "Could not enumerate tools."
    if not enabled:
        return "No toolsets are enabled for the api_server platform."
    lines = ["Enabled tools (api_server):"]
    for name in sorted(enabled):
        try:
            names = sorted(set(resolve_toolset(name)))
        except Exception:
            names = []
        lines.append(f"  {name}: " + (", ".join(names) if names else "(no tools)"))
    return "\n".join(lines)


async def _handle_context(adapter: Any, *, session_id: str, args: str) -> str:
    """``/context`` — context-window estimate from the persisted transcript.

    A fresh HTTP turn has no live agent to read the provider's exact occupancy from, so this is the
    same last-resort transcript estimate the gateway falls back to.
    """
    history = await adapter._conversation_history_for_session(session_id)
    if not history:
        return t("gateway.context.no_data")
    from gateway.slash_commands_status import _fmt, _transcript_estimate
    approx, count = _transcript_estimate(history)
    return "\n".join([
        t("gateway.context.header"), "",
        t("gateway.context.estimated", count=_fmt(approx), messages=count),
        t("gateway.context.detail_after_first")])


async def _handle_model(adapter: Any, *, session_id: str, args: str) -> str:
    """``/model`` — switch this session's model through the existing session-model-lock machinery.

    Reuses ``parse_model_switch_args`` (single-owner parser) and the adapter's runtime-lock
    persistence so the pick survives into the next turn exactly like the ``POST
    /api/sessions/{id}/model`` endpoint. ``reset`` clears the persisted lock.
    """
    from hermes_cli.model_switch import parse_model_switch_args
    request = parse_model_switch_args(args)
    if request.errors:
        return "\n".join(request.error_messages())
    if request.is_reset:
        return await _reset_session_model(adapter, session_id)
    if not request.target and not request.explicit_provider:
        return "Usage: /model <model|reset> [--provider <name>] [--reasoning <level>] [--once]"
    body: dict[str, Any] = {
        "model": request.target, "provider": request.explicit_provider, "require_model_lock": True}
    if request.reasoning_effort:
        body["model_options"] = {"reasoning": {"effort": request.reasoning_effort}}
    runtime_request = adapter._session_runtime_request_from_body(body)
    runtime_request["require_model_lock"] = True
    if adapter._runtime_lock_error(runtime_request) is not None:
        return "Could not switch model: the requested model or provider is not routable."
    if not await asyncio.to_thread(adapter._persist_session_runtime_lock, session_id, runtime_request):
        return "Could not persist the requested model for this session."
    model, provider = adapter._requested_ids(runtime_request.get("requested"))
    label = f"{provider}/{model}" if provider and model else (model or provider or request.target)
    return f"Model switched to `{label}` for this session."


async def _reset_session_model(adapter: Any, session_id: str) -> str:
    """Clear this session's persisted runtime lock so the configured default applies again."""
    from persistence.conversation.sessions import RuntimeLock
    store = adapter._store_beside(await adapter._ensure_store_async())
    if store is None:
        return "Could not reset the session model: the session database is unavailable."
    try:
        await asyncio.to_thread(
            store.sessions.set_runtime_lock, session_id,
            RuntimeLock(model=None, provider=None, model_options={}, route_source="", confirmed=False))
    except Exception:
        logger.exception("[api_server] /model reset failed for %s", session_id)
        return "Could not reset the session model."
    return "Session model reset to the configured default."


# --------------------------------------------------------------------------- refusal / wiring


def _refusal_reply(command: str) -> str:
    """Clear plain-text refusal for a command this surface does not dispatch.

    Mirrors the gateway's unknown-command notice for a name the registry does not know, and names
    the supported set for a known command the HTTP surface has not enabled yet.
    """
    from hermes_cli.commands import resolve_command
    if resolve_command(command) is None:
        return t("gateway.unknown_command", command=command)
    supported = ", ".join(f"/{name}" for name in sorted(SUPPORTED_COMMANDS))
    return f"/{command} is not available on the session chat endpoint yet. Supported commands: {supported}."


_HANDLERS = {
    "help": _handle_help,
    "model": _handle_model,
    "context": _handle_context,
    "tools": _handle_tools,
}
