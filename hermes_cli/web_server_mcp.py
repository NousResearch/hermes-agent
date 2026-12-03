"""MCP dashboard helpers: create-payload normalisation, env redaction/summary, dashboard-driven MCP OAuth worker.

Wraps the same config layer the CLI uses (hermes_cli.mcp_config); stdio ``env``
secrets are redacted on read.
"""

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional
import urllib.parse

if TYPE_CHECKING:  # pragma: no cover - annotation only
    from tools.mcp.dashboard_oauth import DashboardOAuthFlow
from hermes_cli.config import redact_key
from hermes_cli.web_models import MCPServerCreate


def normalize_mcp_server_create(body: MCPServerCreate) -> tuple[str, dict[str, Any], Optional[str]]:
    """Validate a Dashboard MCP create request and build its safe config.

    The returned config never contains the Bearer token; callers persist it via
    the shared Bearer helper once inside the intended profile scope. Shared by
    the MCP page and the Profile Builder so both enforce one transport/auth contract.
    """
    from hermes_cli.mcp_config import _bearer_auth_headers, _bearer_auth_token_ref, _strip_bearer_prefix
    from hermes_cli.mcp_security import validate_mcp_server_entry

    name = (body.name or "").strip()
    if not name:
        raise ValueError("Server name is required")

    url = (body.url or "").strip()
    command = (body.command or "").strip()
    auth = (body.auth or "none").strip().lower()
    bearer_token = body.bearer_token.get_secret_value() if body.bearer_token is not None else None

    if bool(url) == bool(command):
        raise ValueError("Provide exactly one of URL (HTTP/SSE) or command (stdio)")
    if auth not in {"none", "header", "query", "oauth"}:
        raise ValueError(f"Unsupported auth mode: {auth}")

    server_config: dict[str, Any] = {}
    if url:
        if body.args:
            raise ValueError("Arguments are only supported for stdio MCP servers")
        if body.env:
            raise ValueError("Environment variables are only supported for stdio MCP servers")
        if auth in {"header", "query"}:
            normalized = _strip_bearer_prefix(bearer_token) if bearer_token else ""
            if not normalized or normalized.lower() == "bearer":
                raise ValueError("Bearer token is required")
            if auth == "header":
                server_config["headers"] = _bearer_auth_headers(name)
            else:
                server_config["auth"] = "query"
                server_config["token"] = _bearer_auth_token_ref(name)
        elif body.bearer_token is not None:
            raise ValueError("Bearer token requires header or query authentication")

        server_config["url"] = url
        if auth == "oauth":
            server_config["auth"] = "oauth"
    else:
        if auth != "none" or body.bearer_token is not None:
            raise ValueError("HTTP authentication is not supported for stdio MCP servers")
        server_config["command"] = command
        if body.args:
            server_config["args"] = list(body.args)
        if body.env:
            server_config["env"] = dict(body.env)

    issues = validate_mcp_server_entry(name, server_config)
    if issues:
        raise ValueError(f"Server '{name}' rejected: {'; '.join(issues)}")
    return name, server_config, bearer_token


_MCP_REDACTED_QUERY_KEYS = frozenset({"token", "api_key", "key", "access_token"})


def _redact_mcp_url(url: Any) -> Any:
    """Mask common secret query parameters in a saved MCP URL for display.

    Redacts only the JSON response; the stored config is left untouched so the
    real token remains on disk and the MCP client can use it at runtime.
    """
    if not isinstance(url, str) or "?" not in url:
        return url
    try:
        scheme, netloc, path, query, fragment = urllib.parse.urlsplit(url)
    except (ValueError, TypeError):
        return "<invalid URL>"
    params = urllib.parse.parse_qsl(query, keep_blank_values=True)
    parts: list[str] = []
    for k, v in params:
        if v is None:
            v = ""
        if k.lower() in _MCP_REDACTED_QUERY_KEYS:
            v = "<redacted>"
        # Quote keys/values manually so the literal ``<redacted>`` placeholder
        # is not percent-encoded, while still producing a valid query string.
        parts.append(
            f"{urllib.parse.quote(k, safe='')}={v if v == '<redacted>' else urllib.parse.quote(v, safe='')}"
        )
    query = "&".join(parts)
    return urllib.parse.urlunsplit((scheme, netloc, path, query, fragment))


def _redact_mcp_env(env: dict[str, Any]) -> dict[str, str]:
    """Mask secret-shaped MCP env values for read responses."""
    out: dict[str, str] = {}
    for k, v in (env or {}).items():
        try:
            out[str(k)] = redact_key(str(v)) if v else ""
        except Exception:
            out[str(k)] = "***"
    return out


def _mcp_server_summary(name: str, cfg: dict[str, Any], plugin: str | None = None) -> dict[str, Any]:
    from tools.mcp.common import mcp_server_enabled

    transport = "http" if cfg.get("url") else ("stdio" if cfg.get("command") else "unknown")
    auth = cfg.get("auth")
    headers = cfg.get("headers") or {}
    if not auth and isinstance(headers, dict) and any(str(key).lower() == "authorization" for key in headers):
        auth = "header"
    return {
        "name": name,
        "transport": transport,
        "url": _redact_mcp_url(cfg.get("url")),
        "command": cfg.get("command"),
        "args": list(cfg.get("args") or []),
        "env": _redact_mcp_env(cfg.get("env") or {}),
        "auth": auth,
        "enabled": mcp_server_enabled(cfg),
        # Tool selection: list of enabled tool names, or None = all.
        "tools": cfg.get("tools"),
        "source": "plugin" if plugin is not None else "config",
        "plugin": plugin,
    }


_mcp_oauth_flows: "dict[str, DashboardOAuthFlow]" = {}
_mcp_oauth_transactions: dict[tuple[str, str], threading.Lock] = {}
_mcp_oauth_transactions_lock = threading.Lock()


def pending_oauth_flow_count() -> int:
    """Sign-ins whose worker still waits on its callback; the callback state lives only in this process."""
    return sum(not flow.worker_done for flow in list(_mcp_oauth_flows.values()))


def _mcp_oauth_transaction(flow) -> threading.Lock:
    key = (flow.hermes_home, flow.server_name)
    with _mcp_oauth_transactions_lock:
        return _mcp_oauth_transactions.setdefault(key, threading.Lock())


def _run_dashboard_mcp_oauth(flow, cfg: dict) -> None:
    """Run the normal MCP probe with dashboard redirect/callback handlers."""
    from hermes_cli.mcp_config import _oauth_tokens_present, _probe_single_server, _save_mcp_server
    try:
        from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        from tools.mcp.dashboard_oauth import dashboard_oauth_flow
        from tools.mcp.oauth import HermesTokenStorage, login_connect_timeout
        from tools.mcp.oauth_manager import get_manager
        from tools.mcp.oauth_provider import interactive_login

        home_token = secret_token = None
        try:
            home_token = set_hermes_home_override(flow.hermes_home)
            secret_token = set_secret_scope(
                build_profile_secret_scope(Path(flow.hermes_home)), profile_home=flow.hermes_home)
            transaction = _mcp_oauth_transaction(flow)
            with transaction, interactive_login(), dashboard_oauth_flow(flow):
                manager = get_manager()
                storage = HermesTokenStorage(flow.server_name)
                backup = storage.snapshot()
                previous_entry = None
                try:
                    previous_entry = manager.remove(flow.server_name, hermes_home=flow.hermes_home)
                    tools = _probe_single_server(
                        flow.server_name, cfg, connect_timeout=login_connect_timeout(cfg)
                    )
                    if not _oauth_tokens_present(flow.server_name):
                        raise RuntimeError(
                            "The server responded, but no OAuth token was obtained — "
                            "this provider may require a manually-registered OAuth client."
                        )
                    _save_mcp_server(flow.server_name, cfg)
                    flow.tools = [{"name": t, "description": d} for t, d in tools]
                    flow.mark_approved()
                    if flow.reconnect_live:
                        from tools.mcp.loop import reconnect_mcp_server

                        reconnect_mcp_server(flow.server_name)
                except Exception:
                    storage.restore(backup, only_if_absent=True)
                    manager.restore_entry(flow.server_name, previous_entry, hermes_home=flow.hermes_home)
                    raise
        finally:
            if secret_token is not None:
                reset_secret_scope(secret_token)
            if home_token is not None:
                reset_hermes_home_override(home_token)
    except Exception as exc:
        from tools.mcp.dashboard_oauth import exception_message

        msg = exception_message(exc)
        # Providers gating RFC 7591 registration to pre-approved clients 403 the
        # register call before any auth URL exists; say so, not "403 Forbidden".
        try:
            from tools.mcp.oauth import humanize_oauth_registration_error

            humanized = humanize_oauth_registration_error(
                flow.server_name, exc, server_url=cfg.get("url") if isinstance(cfg, dict) else None
            )
            if humanized:
                msg = humanized
        except Exception:
            pass
        flow.mark_error(msg)
    finally:
        flow.mark_worker_done()
