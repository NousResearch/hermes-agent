#!/usr/bin/env python3
"""Connection lifecycle tool for hosted gateway accounts and plain MCP servers.

Disconnecting hosted accounts remains a portal-only user decision; plain MCP servers
can be installed, inspected, enabled, disabled, authorized, and removed behind user consent.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from tools.cards.run import CardChannel, channel_for
from tools.connectors.catalog_tool import MANAGE_CATALOG_SCHEMA, manage_catalog
from tools.connectors.gateway import config as gateway_config
from tools.connectors.grants import PERMISSIONS, permissions_from, request_access
from tools.connectors.managed import run_managed_action
from tools.connectors.mcp import run_mcp_operation
from tools.connectors.mcp_ops import build_mcp_status_rows
from tools.connectors.watches import list_watches, start_watch, stop_watch
from tools.connectors.targets import (
    ALIAS_PATTERN,
    ALL_ACTIONS,
    HostedTarget,
    MCP_ACTIONS,
    MCP_NAME_PATTERN,
    McpTarget,
    STATUS_KINDS,
    STATUS_STATES,
    normalize_targets,
    parse_status_filter,
    status_query_matches,
    validate_action,
)
from gateway.session_context import get_session_env
from tools.registry import registry, tool_error


def _filter_hosted_rows(rows: list[dict[str, Any]], *, state: Optional[str], query: Optional[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        name = str(row.get("connector") or row.get("name") or "")
        connected = bool(row.get("connected"))
        if state == "connected" and not connected:
            continue
        if state in ("needs_auth", "not_connected") and connected:
            continue
        if state in ("disabled", "error"):
            continue
        if query and not status_query_matches(query, name):
            continue
        out.append(row)
    return out


def _unified_status(
    managed: list[HostedTarget],
    mcp_targets: list[McpTarget],
    args: dict[str, Any],
    *,
    client_factory: Optional[Callable[[], Any]],
    session_id: Optional[str],
    tool_call_id: Optional[str],
    turn_id: Optional[str],
    connectors_available: Optional[Callable[[], bool]],
) -> str:
    flt, filter_error = parse_status_filter(args)
    if filter_error:
        return tool_error(filter_error)

    want_mcp = flt.kind in ("all", "mcp") or bool(mcp_targets)
    want_hosted = flt.kind in ("all", "hosted") and not (mcp_targets and not managed and flt.kind == "all")
    hosted_ready = True if connectors_available is None else bool(connectors_available())

    if flt.kind == "hosted" and not hosted_ready:
        return tool_error(
            "Hosted connectors are not available in this session (sign in to Nous Portal). "
            "Plain MCP servers can be checked with kind='mcp'."
        )

    payload: dict[str, Any] = {}
    if want_hosted and hosted_ready:
        raw_hosted = run_managed_action(
            "status", managed, args,
            client_factory=client_factory, session_id=session_id, tool_call_id=tool_call_id, turn_id=turn_id,
            connectors_available=connectors_available,
        )
        parsed = json.loads(raw_hosted)
        if "error" in parsed and not want_mcp:
            return raw_hosted
        if "error" in parsed:
            payload["hosted_error"] = parsed["error"]
        else:
            hosted_rows = parsed.get("connectors") or []
            if flt.state or flt.query:
                hosted_rows = _filter_hosted_rows(hosted_rows, state=flt.state, query=flt.query)
            payload["connectors"] = hosted_rows
            if parsed.get("unknown"):
                payload["unknown"] = parsed["unknown"]
            if parsed.get("hint"):
                payload["hint"] = parsed["hint"]
    elif want_hosted:
        payload["hosted_available"] = False

    if want_mcp:
        mcp_filter_names = [t.name for t in mcp_targets] or ([t.name for t in managed] if flt.kind == "mcp" else [])
        payload["mcp_servers"] = build_mcp_status_rows(mcp_filter_names, flt)
        payload.setdefault(
            "hint",
            "Use action 'install' with url or command to add a plain MCP server, "
            "'enable'/'disable'/'remove' to manage configured ones, or 'authorize' for OAuth.",
        )

    return json.dumps(payload, ensure_ascii=False)


def manage_connections(
    args: dict[str, Any],
    *,
    client_factory: Optional[Callable[[], Any]] = None,
    mcp_backend: Optional[Any] = None,
    session_id: Optional[str] = None,
    tool_call_id: Optional[str] = None,
    turn_id: Optional[str] = None,
    connectors_available: Optional[Callable[[], bool]] = None,
    card_surface: bool = False,
    client_redirect_uri: Optional[str] = None,
    card_channel: Optional[Callable[[], Optional[CardChannel]]] = None,
) -> str:
    action = str(args.get("action") or "status").strip().lower()
    managed, mcp_targets, target_error = normalize_targets(args.get("connectors"))
    if target_error:
        return tool_error(target_error)
    action_error = validate_action(action, managed, mcp_targets)
    if action_error:
        return tool_error(action_error)

    if action == "status":
        return _unified_status(
            managed, mcp_targets, args,
            client_factory=client_factory, session_id=session_id, tool_call_id=tool_call_id, turn_id=turn_id,
            connectors_available=connectors_available,
        )

    if action in MCP_ACTIONS:
        return run_mcp_operation(
            mcp_targets, action, backend=mcp_backend,
            channel=channel_for("connect", card_channel), session_id=session_id, tool_call_id=tool_call_id,
            client_redirect_uri=client_redirect_uri,
        )

    if action in _WATCH_ACTIONS:
        if connectors_available is not None and not connectors_available():
            return tool_error("Connectors are not available in this session.")
        return _WATCH_ACTIONS[action](args, managed, card_channel, tool_call_id)

    if action == "request_access":
        if connectors_available is not None and not connectors_available():
            return tool_error("Connectors are not available in this session.")
        if not gateway_config.connector_allowed(managed[0].name):
            return tool_error(f"{managed[0].name} is turned off for this agent. Only the user can turn it on "
                              "for this agent, in its Connections settings.")
        permissions, access_error = permissions_from(args.get("permissions"))
        if access_error:
            return tool_error(access_error)
        return request_access(managed[0].name, permissions, args.get("reason"),
                              channel=channel_for("grant", card_channel), tool_call_id=tool_call_id)

    return run_managed_action(
        action, managed, args,
        client_factory=client_factory, session_id=session_id, tool_call_id=tool_call_id, turn_id=turn_id,
        channel=channel_for("connect", card_channel), connectors_available=connectors_available,
        card_surface=card_surface,
    )


def _watch(args: dict[str, Any], managed: list[HostedTarget], card_channel: Optional[Callable[[], Optional[CardChannel]]],
           tool_call_id: Optional[str]) -> str:
    if not gateway_config.connector_allowed(managed[0].name):
        return tool_error(f"{managed[0].name} is turned off for this agent. Only the user can turn it on "
                          "for this agent, in its Connections settings.")
    return start_watch(managed[0], args.get("watch"), session_key=get_session_env("HERMES_SESSION_KEY", ""),
                       card_channel=card_channel, tool_call_id=tool_call_id)


_WATCH_ACTIONS: dict[str, Callable[..., str]] = {
    "watch": _watch,
    "unwatch": lambda args, *_context: stop_watch(args.get("watch_id")),
    "watches": lambda *_context: list_watches(),
}


MANAGE_CONNECTIONS_GUIDANCE = (
    "If the current agent already has this connector's tools, use them without offering setup. When a "
    "task clearly needs one disconnected app (for example Gmail), call 'connect' directly so the Connect "
    "card appears on the first request instead of an extra \"Want to connect?\" turn. Showing the card "
    "is not consent: the user's click starts the existing authorization flow. For advice or comparisons, "
    "explain the tradeoffs instead of showing a Connect card; use a built-in tool when one suffices. "
    "Respect a skipped row and never reopen it without being asked."
)

MANAGE_CONNECTIONS_SCHEMA: dict[str, Any] = {
    "name": "manage_connections",
    "description": (
        "Connect the user's app accounts and install MCP servers. " + MANAGE_CONNECTIONS_GUIDANCE + " "
        "Action 'status' inspects hosted connectors (Nous Portal) and plain MCP servers (every install; cached; "
        "supports kind/state/query). "
        "Hosted actions: display, connect, reconnect, rename (disconnecting is portal/desktop-only), request_access "
        "(a connector call was refused because this agent has no access to the app: ask the user for it), "
        "watch (events in an app wake this conversation; start with a broad rule, and call it again to change the rule), "
        "watches (list), unwatch. "
        "Plain MCP actions (require mcp:true): install (add/update HTTP/OAuth or stdio server; pass url or "
        "command/args/cwd/headers/env/env_keys/auth; list secrets in env_keys and reference ${VAR} — never raw "
        "tokens or mcp-remote), enable, disable, remove, authorize. Plugin MCP servers are not modified here. "
        "Mutations require explicit user consent; Cron/headless runs are read-only. Connected tools are callable "
        "immediately via tool_describe/tool_call. Do not re-ask after a skip or timeout unless asked again."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(ALL_ACTIONS),
                "description": (
                    "status checks hosted connectors and/or plain MCP servers; connect, reconnect, display, "
                    "rename, request_access and watch take hosted slugs; install, enable, disable, remove and authorize take mcp:true targets."
                ),
                "default": "status",
            },
            "connectors": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "string"},
                        {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "mcp": {
                                    "type": "boolean",
                                    "description": (
                                        "true = a plain MCP server in mcp_servers; absent, false or a bare slug = "
                                        "a hosted connector account."
                                    ),
                                },
                                "url": {
                                    "type": "string",
                                    "description": "MCP install (remote HTTP/OAuth): https:// endpoint (or http://localhost).",
                                },
                                "command": {
                                    "type": "string",
                                    "description": "MCP install (local stdio): executable name (never mcp-remote).",
                                },
                                "args": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "MCP install (stdio): command arguments.",
                                },
                                "cwd": {
                                    "type": "string",
                                    "description": "MCP install (stdio): optional working directory.",
                                },
                                "headers": {
                                    "type": "object",
                                    "additionalProperties": {"type": "string"},
                                    "description": "MCP install (remote): HTTP headers using ${VAR} placeholders for secrets.",
                                },
                                "env": {
                                    "type": "object",
                                    "additionalProperties": {"type": "string"},
                                    "description": "MCP install (stdio): non-secret environment variables (no raw tokens).",
                                },
                                "env_keys": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "MCP install: secret env var names to collect via masked card into .env.",
                                },
                                "auth": {
                                    "type": "string",
                                    "enum": ["oauth", "none"],
                                    "description": "MCP install (remote): set 'oauth' for OAuth 2.1 PKCE.",
                                },
                                "alias": {
                                    "type": "string",
                                    "description": (
                                        "Hosted only: the account's name. One aliased target per call."
                                    ),
                                },
                                "to": {
                                    "type": "string",
                                    "pattern": ALIAS_PATTERN,
                                    "description": "Hosted rename only: the new account name.",
                                },
                            },
                            "required": ["name"],
                            "additionalProperties": False,
                        },
                    ]
                },
                "description": (
                    "Targets. Required for every action except status and display "
                    f"(plain MCP names match {MCP_NAME_PATTERN})."
                ),
            },
            "kind": {
                "type": "string",
                "enum": list(STATUS_KINDS),
                "description": "status only: filter by 'all' (default), 'hosted', or 'mcp'.",
            },
            "state": {
                "type": "string",
                "enum": list(STATUS_STATES),
                "description": "status only: filter by connection state.",
            },
            "query": {
                "type": "string",
                "description": "status only: case-insensitive substring filter on server/connector name.",
            },
            "force": {
                "type": "boolean",
                "description": "reconnect only: restart authorization even if connected (account switch).",
            },
            "permissions": {
                "type": "array",
                "items": {"type": "string", "enum": list(PERMISSIONS)},
                "description": "request_access only: the least the task needs (default read).",
            },
            "reason": {
                "type": "string",
                "description": "request_access only: one short line the user reads on the card.",
            },
            "watch": {
                "type": "object",
                "description": (
                    "watch only. rule: {field, op: eq|in|lt|gt|contains|prefix|suffix, value}, {all|any: [rules]}, "
                    "{not: rule}, {became: rule} or {added: list field, where: rule}; fields are dotted paths into the "
                    "event. No rule = every event. became and added need item_field, the path of the item's id."
                ),
                "properties": {
                    "trigger": {"type": "string", "description": "The app's trigger, e.g. GITHUB_ISSUE_ADDED_EVENT."},
                    "what": {"type": "string", "description": "What to watch for, as one short line the user reads."},
                    "config": {"type": "object", "description": "The trigger's own settings."},
                    "rule": {"type": "object"},
                    "item_field": {"type": "string"},
                },
                "required": ["trigger", "what"],
            },
            "watch_id": {"type": "string", "description": "unwatch only: from action watches."},
        },
        "required": [],
    },
}


registry.register(
    name="manage_connections",
    toolset="connections",
    schema=MANAGE_CONNECTIONS_SCHEMA,
    handler=lambda args, **kw: manage_connections(
        args, session_id=kw.get("session_id"), tool_call_id=kw.get("tool_call_id"),
        connectors_available=gateway_config.connectors_available,
    ),
    emoji="🔗",
)

# Registry dispatch has no card callback, so it answers with the CLI pointer.
registry.register(
    name="manage_catalog",
    toolset="catalog",
    schema=MANAGE_CATALOG_SCHEMA,
    handler=lambda args, **kw: manage_catalog(args, session_id=kw.get("session_id")),
    emoji="🧩",
)
