"""Pure plain-MCP operations for ``manage_connections``: install planning, probe-before-commit,
disable/remove, cached status, plugin conflict detection, and messaging approval gating."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import build_profile_secret_scope
from approval import gate as approval_gate
from approval.context import (
    _get_session_platform,
    _is_cron_approval_context,
    _is_gateway_approval_context,
    _is_single_query_approval_context,
    _no_user_can_answer,
    get_current_session_key,
)
from approval.prompt import request_elicitation_consent
from hermes_cli.config import load_config, require_env_writable, save_config, save_env_value
from hermes_cli.mcp_config import _get_mcp_servers, _probe_single_server, _remove_mcp_server, _save_mcp_server
from hermes_cli.plugins import discover_plugins, get_plugin_manager
from hermes_cli.web_routers._common import config_write_scope
from hermes_constants import get_hermes_home
from tools.connectors.mcp_launch import launch_target
from tools.connectors.mcp_oauth import fence_server_mutation
from tools.connectors.targets import McpTarget, StatusFilter
from tools.terminal_tool import _get_approval_callback

logger = logging.getLogger(__name__)

# Launch/transport fields replaced on an install update; non-launch settings (tools.include,
# timeout, tool_costs, spend_limit, protocol, etc.) are preserved from the existing entry.
_LAUNCH_CONFIG_KEYS = frozenset({"url", "command", "args", "cwd", "headers", "env", "auth"})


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


def _merge_update_config(existing: Mapping[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Preserve non-launch settings (tools filter, timeouts, spend limits) when updating a server."""
    preserved = {k: v for k, v in existing.items() if k not in _LAUNCH_CONFIG_KEYS}
    return {**preserved, **incoming}


def build_install_plan(target: McpTarget) -> McpInstallPlan:
    """Build the card payload and config dict for an ``install`` target (fresh or update)."""
    incoming = target.to_server_config()
    existing = _get_mcp_servers().get(target.name)
    is_update = isinstance(existing, dict)
    cfg = _merge_update_config(existing, incoming) if is_update else incoming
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


def validate_env_writable(env_values: Mapping[str, str]) -> dict[str, str]:
    """Strip blank values and enforce managed-install ``.env`` write locks before multi-file writes."""
    cleaned = {k.strip(): v for k, v in env_values.items() if k and k.strip() and v}
    for key in cleaned:
        require_env_writable(key, "set")
    return cleaned


def commit_env_secrets(env_values: Mapping[str, str]) -> None:
    """Write submitted secrets to the active profile's ``.env`` with 0600 permissions."""
    cleaned = validate_env_writable(env_values)
    if not cleaned:
        return
    env_path = Path(get_hermes_home()) / ".env"
    for key, value in cleaned.items():
        save_env_value(key, value, env_path=env_path)
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        logger.debug("could not chmod 0600 on %s", env_path, exc_info=True)


@dataclass(frozen=True)
class McpInstallOutcome:
    """Result of probing, committing, and reconciling a plain MCP install."""

    probed_tools: tuple[str, ...]
    registered: bool
    registration_error: str = ""


def sync_live_mcp_runtime() -> bool:
    try:
        from tools.mcp.runtime import reconcile_mcp_servers_with_config  # health: allow PLC0415 -- avoid connectors<->mcp startup import

        reconcile_mcp_servers_with_config()
        return True
    except Exception:
        logger.debug("MCP runtime reconcile skipped", exc_info=True)
        return False


def reconcile_and_register_server(name: str, config: dict[str, Any]) -> None:
    """Reconcile config changes first; when *name* was not added/restarted by reconcile (e.g. an
    unchanged-config server parked on rejected credentials), run ``register_mcp_servers`` to wake it."""
    from tools.mcp.manager import register_mcp_servers  # health: allow PLC0415 -- avoid connectors<->mcp startup import
    from tools.mcp.runtime import reconcile_mcp_servers_with_config  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    diff = reconcile_mcp_servers_with_config()
    if name not in (diff.get("added") or ()):
        register_mcp_servers({name: config})


def _live_server_registration_state(
    server_name: str,
    cfg: dict[str, Any],
    *,
    wait_seconds: float = 10.0,
) -> tuple[bool, str]:
    """Wait for any in-flight connection of *server_name* and check live registration state
    (succeeds cleanly even when ``tools.include: []`` intentionally registers 0 tools)."""
    from tools.mcp.manager import get_mcp_status  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    deadline = time.monotonic() + wait_seconds
    while True:
        rows = get_mcp_status(configured={server_name: cfg}, include_runtime=True)
        row = next((r for r in rows if str(r.get("name") or "") == server_name), None)
        if row is None:
            return False, "Live MCP server was not found after saving configuration; retry enable to reload."
        if row.get("connected") or row.get("status") == "lazy":
            return True, ""
        if row.get("error") or row.get("status") == "failed":
            return False, str(row.get("error") or "Live MCP registration failed; retry enable to reload.")
        if row.get("status") == "connecting" and time.monotonic() < deadline:
            time.sleep(0.05)
            continue
        return False, "Live MCP registration did not complete after saving configuration; retry enable to reload."


def probe_and_commit_plain_install(
    server_name: str,
    cfg: dict[str, Any],
    submitted_env: Mapping[str, str],
) -> McpInstallOutcome:
    """Probe the server with ephemeral secrets first; commit ``.env`` before ``config.yaml`` on success."""
    from tools.mcp.auth import login_connect_timeout, suppress_interactive_oauth  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    cleaned_env = validate_env_writable(submitted_env)
    home = Path(get_hermes_home()).expanduser().resolve(strict=False)
    ephemeral = {**build_profile_secret_scope(home), **cleaned_env}
    scope = scope_for_profile(home)
    with bind_state(scope, secrets=ephemeral, terminal=False), suppress_interactive_oauth():
        probed = _probe_single_server(server_name, cfg, connect_timeout=login_connect_timeout(cfg))

    commit_env_secrets(cleaned_env)
    with config_write_scope(None):
        if not _save_mcp_server(server_name, cfg):
            raise RuntimeError(f"'{server_name}' was rejected: suspicious command/args configuration")
    reconciled = sync_live_mcp_runtime()
    if not reconciled:
        return McpInstallOutcome(
            tuple(t for t, _ in probed),
            registered=False,
            registration_error="Live MCP reconciliation failed after saving configuration; retry enable to reload.",
        )
    registered, reg_err = _live_server_registration_state(server_name, cfg)
    return McpInstallOutcome(tuple(t for t, _ in probed), registered=registered, registration_error=reg_err)


def _resolved_home_str() -> str:
    return str(Path(get_hermes_home()).expanduser().resolve(strict=False))


def set_plain_server_enabled(server_name: str, *, enabled: bool) -> None:
    """Flip ``enabled`` on one plain ``mcp_servers`` entry and reconcile the live MCP runtime."""
    from tools.mcp.models import write_mcp_server_enabled  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    def mutate() -> None:
        with config_write_scope(None):
            config = load_config()
            servers = config.get("mcp_servers")
            if not isinstance(servers, dict) or not isinstance(servers.get(server_name), dict):
                raise ValueError(f"'{server_name}' is not a configured MCP server")
            write_mcp_server_enabled(servers[server_name], enabled)
            save_config(config)

    if not enabled:
        fence_server_mutation(server_name, _resolved_home_str(), mutate)
    else:
        mutate()
    sync_live_mcp_runtime()


def remove_plain_server(server_name: str) -> None:
    """Cancel pending OAuth attempts, delete one plain ``mcp_servers`` entry, clear tokens, and reconcile."""
    from tools.mcp.auth import HermesTokenStorage  # health: allow PLC0415 -- avoid connectors<->mcp startup import
    from tools.mcp.auth.coordinator import get_manager  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    home_str = _resolved_home_str()

    def mutate() -> None:
        with config_write_scope(None):
            if not _remove_mcp_server(server_name):
                raise ValueError(f"'{server_name}' is not a configured MCP server")

    fence_server_mutation(server_name, home_str, mutate)
    try:
        HermesTokenStorage(server_name).clear()
    except Exception:
        logger.debug("clearing OAuth token storage for %s failed", server_name, exc_info=True)
    try:
        get_manager().remove(server_name, hermes_home=home_str)
    except Exception:
        logger.debug("removing OAuth coordinator entry for %s failed", server_name, exc_info=True)
    sync_live_mcp_runtime()


def _normalize_mcp_state(row: Mapping[str, Any]) -> tuple[str, Optional[str]]:
    if row.get("disabled"):
        return "disabled", "enable"
    if row.get("needs_auth"):
        return "needs_auth", "authorize"
    if row.get("connected") or row.get("status") == "lazy":
        return "connected", None
    if row.get("error"):
        return "error", "authorize" if row.get("transport") == "http" else None
    return "not_connected", None


def _row_tool_count(row: Mapping[str, Any]) -> int:
    tools = row.get("tools")
    if isinstance(tools, list):
        return len(tools)
    if isinstance(tools, int) and not isinstance(tools, bool):
        return tools
    return int(row.get("tool_count") or 0)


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
        entry: dict[str, Any] = {
            "name": name,
            "kind": "mcp",
            "transport": row.get("transport") or "unknown",
            "state": state,
            "tool_count": _row_tool_count(row),
        }
        if next_action:
            entry["next_action"] = next_action
        if row.get("error"):
            entry["error"] = str(row["error"])
        out.append(entry)
    return out


def _has_interactive_approver() -> bool:
    """True when an interactive human approval surface is reachable (gateway notify_cb or CLI callback)."""
    if _is_single_query_approval_context() or _is_cron_approval_context():
        return False
    api_run_context = _get_session_platform() == "api_server"
    if _is_gateway_approval_context() or api_run_context:
        try:
            session_key = get_current_session_key()
        except Exception:
            logger.debug("MCP approval session key lookup failed", exc_info=True)
            return False
        return approval_gate._gateway_notify_cb(session_key) is not None
    if _no_user_can_answer():
        return False
    return _get_approval_callback() is not None


def request_messaging_mcp_approval(
    action: str,
    target_name: str,
    launch: Optional[Mapping[str, Any]],
) -> tuple[bool, str]:
    """Route one-shot, YOLO-immune approval through the canonical ``request_elicitation_consent``
    helper (native tappable buttons on Messaging via ``register_gateway_notify``, CLI callback on
    CLI, fail-closed ``headless`` when no human responder is attached)."""
    if not _has_interactive_approver():
        return False, "headless"
    summary = (launch or {}).get("target") or target_name
    verb = {"install": "Install MCP server", "enable": "Enable MCP server",
            "disable": "Disable MCP server", "remove": "Remove MCP server",
            "authorize": "Authorize MCP server"}.get(action, f"MCP {action}")
    decision = request_elicitation_consent(
        str(summary),
        f"{verb} '{target_name}'",
        surface="mcp-manage-connections",
        title=f"{verb}: {target_name}",
    )
    if decision == "accept":
        return True, "approved"
    return False, "denied"
