"""Pure plain-MCP operations for ``manage_connections``: install planning, probe-before-commit,
disable/remove, cached status, plugin conflict detection, and messaging approval gating."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import build_profile_secret_scope
from approval.context import _no_user_can_answer
from approval.prompt import callback_accepts
from hermes_cli.config import load_config, save_config, save_env_value
from hermes_cli.mcp_config import _get_mcp_servers, _probe_single_server, _remove_mcp_server, _save_mcp_server
from hermes_cli.plugins import discover_plugins, get_plugin_manager
from hermes_cli.web_routers._common import config_write_scope
from hermes_constants import get_hermes_home
from tools.connectors.mcp_launch import launch_target
from tools.connectors.targets import McpTarget, StatusFilter
from tools.terminal_tool import _get_approval_callback

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class McpInstallPlan:
    """Validated, ready-to-render plan for installing or updating one plain MCP server."""

    name: str
    cfg: dict[str, Any]
    launch: Optional[dict[str, Any]]
    required_env: tuple[dict[str, Any], ...]
    is_update: bool
    previous_target: Optional[str]
    needs_oauth: bool


def plugin_owner_of(name: str) -> Optional[str]:
    """Return the owning plugin id when *name* belongs to an installed portable plugin MCP."""
    try:
        discover_plugins()
        manager = get_plugin_manager()
        owners_fn = getattr(manager, "get_portable_mcp_server_plugins", None)
        owners = owners_fn() if callable(owners_fn) else {}
        owner = owners.get(name) if isinstance(owners, Mapping) else None
        return str(owner) if owner else None
    except Exception:
        logger.debug("plugin MCP ownership lookup failed for %s", name, exc_info=True)
        return None


def _secret_exists_in_profile(key: str) -> bool:
    try:
        return bool(build_profile_secret_scope(Path(get_hermes_home())).get(key))
    except OSError:
        return False


def build_install_plan(target: McpTarget) -> McpInstallPlan:
    """Build the card payload and config dict for an ``install`` target (fresh or update)."""
    cfg = target.to_server_config()
    existing = _get_mcp_servers().get(target.name)
    is_update = isinstance(existing, dict)
    prev_launch = (
        launch_target(existing.get("url"), existing.get("command"), existing.get("args"),
                      existing.get("env"), existing.get("cwd"))
        if is_update else None
    )
    previous_target = prev_launch["target"] if isinstance(prev_launch, dict) else None
    launch = launch_target(cfg.get("url"), cfg.get("command"), cfg.get("args"), cfg.get("env"), cfg.get("cwd"))
    if launch is not None and previous_target and previous_target != launch.get("target"):
        launch = {**launch, "previous_target": previous_target}
    env_fields: list[dict[str, Any]] = []
    for key in target.env_keys:
        saved = is_update and _secret_exists_in_profile(key)
        env_fields.append({
            "name": key,
            "required": not saved,
            "secret": True,
            "default": "",
            "prompt": f"{key} (saved in .env; leave blank to keep)" if saved else f"Enter {key}",
        })
    return McpInstallPlan(
        name=target.name,
        cfg=cfg,
        launch=launch,
        required_env=tuple(env_fields),
        is_update=is_update,
        previous_target=previous_target,
        needs_oauth=target.auth == "oauth",
    )


def commit_env_secrets(env_values: Mapping[str, str]) -> None:
    """Write submitted secrets to the active profile's ``.env`` with 0600 permissions."""
    cleaned = {k.strip(): v for k, v in env_values.items() if k and k.strip() and v}
    if not cleaned:
        return
    env_path = Path(get_hermes_home()) / ".env"
    for key, value in cleaned.items():
        save_env_value(key, value, env_path=env_path)
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        logger.debug("could not chmod 0600 on %s", env_path, exc_info=True)


def _sync_live_mcp_runtime() -> None:
    try:
        from tools.mcp.runtime import reconcile_mcp_servers_with_config  # health: allow PLC0415 -- avoid connectors<->mcp startup import

        reconcile_mcp_servers_with_config()
    except Exception:
        logger.debug("MCP runtime reconcile skipped", exc_info=True)


def probe_and_commit_plain_install(
    server_name: str,
    cfg: dict[str, Any],
    submitted_env: Mapping[str, str],
) -> list[str]:
    """Probe the server with ephemeral secrets first; commit ``.env`` before ``config.yaml`` on success."""
    from tools.mcp.auth import login_connect_timeout, suppress_interactive_oauth  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    home = Path(get_hermes_home()).expanduser().resolve(strict=False)
    ephemeral = {**build_profile_secret_scope(home), **{k: v for k, v in submitted_env.items() if v}}
    scope = scope_for_profile(home)
    with bind_state(scope, secrets=ephemeral, terminal=False), suppress_interactive_oauth():
        probed = _probe_single_server(server_name, cfg, connect_timeout=login_connect_timeout(cfg))

    commit_env_secrets(submitted_env)
    with config_write_scope(None):
        if not _save_mcp_server(server_name, cfg):
            raise RuntimeError(f"'{server_name}' was rejected: suspicious command/args configuration")
    _sync_live_mcp_runtime()
    return [t for t, _ in probed]


def set_plain_server_enabled(server_name: str, *, enabled: bool) -> None:
    """Flip ``enabled`` on one plain ``mcp_servers`` entry and reconcile the live MCP runtime."""
    from tools.mcp.models import write_mcp_server_enabled  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    with config_write_scope(None):
        config = load_config()
        servers = config.get("mcp_servers")
        if not isinstance(servers, dict) or not isinstance(servers.get(server_name), dict):
            raise ValueError(f"'{server_name}' is not a configured MCP server")
        write_mcp_server_enabled(servers[server_name], enabled)
        save_config(config)
    _sync_live_mcp_runtime()


def remove_plain_server(server_name: str) -> None:
    """Delete one plain ``mcp_servers`` entry, clear its OAuth tokens, and reconcile live runtime."""
    from tools.mcp.auth import HermesTokenStorage  # health: allow PLC0415 -- avoid connectors<->mcp startup import
    from tools.mcp.auth.coordinator import get_manager  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    with config_write_scope(None):
        if not _remove_mcp_server(server_name):
            raise ValueError(f"'{server_name}' is not a configured MCP server")
    try:
        HermesTokenStorage(server_name).clear()
    except Exception:
        logger.debug("clearing OAuth token storage for %s failed", server_name, exc_info=True)
    try:
        get_manager().remove(server_name, hermes_home=str(Path(get_hermes_home()).expanduser().resolve(strict=False)))
    except Exception:
        logger.debug("removing OAuth coordinator entry for %s failed", server_name, exc_info=True)
    _sync_live_mcp_runtime()


def _normalize_mcp_state(row: Mapping[str, Any]) -> tuple[str, Optional[str]]:
    if row.get("disabled"):
        return "disabled", "enable"
    if row.get("needs_auth"):
        return "needs_auth", "authorize"
    if row.get("connected"):
        return "connected", None
    if row.get("error"):
        return "error", "authorize" if row.get("transport") == "http" else None
    return "not_connected", None


def build_mcp_status_rows(names: Sequence[str], flt: StatusFilter) -> list[dict[str, Any]]:
    """Cached status rows for plain ``mcp_servers`` entries (never performs network probes)."""
    from tools.mcp.manager import get_mcp_status  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    configured = {k: v for k, v in _get_mcp_servers().items() if isinstance(v, dict)}
    wanted = {n.lower() for n in names} if names else None
    raw_rows = get_mcp_status(configured=configured, include_runtime=True)
    out: list[dict[str, Any]] = []
    for row in raw_rows:
        name = str(row.get("name") or "")
        if not name or (wanted is not None and name.lower() not in wanted):
            continue
        state, next_action = _normalize_mcp_state(row)
        if flt.state and state != flt.state:
            continue
        if flt.query and flt.query not in name.lower() and flt.query not in str(row.get("transport", "")).lower():
            continue
        tools = row.get("tools")
        entry: dict[str, Any] = {
            "name": name,
            "kind": "mcp",
            "transport": row.get("transport") or "unknown",
            "state": state,
            "tool_count": len(tools) if isinstance(tools, list) else int(row.get("tool_count") or 0),
        }
        if next_action:
            entry["next_action"] = next_action
        if row.get("error"):
            entry["error"] = str(row["error"])
        out.append(entry)
    return out


def request_messaging_mcp_approval(
    action: str,
    target_name: str,
    launch: Optional[Mapping[str, Any]],
) -> tuple[bool, str]:
    """YOLO-immune blocking approval via the gateway's native approval surface (tappable buttons
    on Telegram/Discord/Slack/Google Chat/WhatsApp Cloud, ``/approve`` fallback on text adapters).
    Fails closed when no human can answer (Cron / ``-q`` / headless)."""
    if _no_user_can_answer():
        return False, "headless"
    callback = _get_approval_callback()
    if callback is None:
        return False, "headless"
    summary = (launch or {}).get("target") or target_name
    verb = {"install": "Install MCP server", "enable": "Enable MCP server",
            "disable": "Disable MCP server", "remove": "Remove MCP server",
            "authorize": "Authorize MCP server"}.get(action, f"MCP {action}")
    extra: dict[str, Any] = {}
    if callback_accepts(callback, "allow_session"):
        extra["allow_session"] = False
    if callback_accepts(callback, "title"):
        extra["title"] = f"{verb}: {target_name}"
    try:
        choice = callback(str(summary), f"{verb} '{target_name}'", allow_permanent=False, **extra)
    except Exception:
        logger.warning("Messaging MCP approval prompt failed for %s", target_name, exc_info=True)
        return False, "error"
    if choice in ("once", "session"):
        return True, "approved"
    return False, "denied"
