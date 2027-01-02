from __future__ import annotations

import copy
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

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
from hermes_cli.config import (
    get_env_value_prefer_dotenv,
    load_config,
    read_raw_config_readonly,
    remove_env_value,
    require_env_writable,
    save_config,
    save_env_value,
    validate_env_var_name_for_write,
)
from hermes_cli.mcp_config import (
    _get_mcp_servers,
    _mcp_server_entry,
    _probe_single_server,
    _remove_mcp_server,
    _restore_mcp_server_entry,
    _save_mcp_server,
)
from hermes_cli.plugins import discover_plugins, get_plugin_manager
from hermes_cli.web_routers._common import config_write_scope
from hermes_constants import get_hermes_home
from tools.connectors.mcp_launch import launch_target
from tools.connectors.mcp_oauth import fence_server_mutation, server_mutation_guard
from tools.connectors.targets import McpTarget, StatusFilter, env_var_refs, status_query_matches
from tools.terminal_tool import _get_approval_callback

logger = logging.getLogger(__name__)

_LAUNCH_KEYS = frozenset({"url", "command", "args", "cwd", "headers", "env", "auth"})
_APPROVAL_VERBS = {
    "install": "Install MCP server",
    "enable": "Enable MCP server",
    "disable": "Disable MCP server",
    "remove": "Remove MCP server",
    "authorize": "Authorize MCP server",
}


@dataclass(frozen=True)
class McpInstallPlan:
    name: str
    cfg: dict[str, Any]
    launch: Optional[dict[str, Any]]
    required_env: tuple[dict[str, Any], ...]
    is_update: bool
    previous_target: Optional[str]
    needs_oauth: bool
    # ``authorize`` on a saved server's ``${VAR}`` secrets: .env is rewritten, config.yaml never is.
    rotate_secrets: bool = False


@dataclass(frozen=True)
class McpInstallOutcome:
    probed_tools: tuple[str, ...]
    registered: bool
    registration_error: str = ""


def plugin_owner_of(name: str) -> Optional[str]:
    try:
        discover_plugins()
        owners_fn = getattr(get_plugin_manager(), "get_portable_mcp_server_plugins", None)
        owners = owners_fn() if callable(owners_fn) else {}
        owner = owners.get(name) if isinstance(owners, Mapping) else None
        return str(owner) if owner else None
    except Exception:
        logger.debug("plugin MCP ownership lookup failed for %s", name, exc_info=True)
        return None


def build_install_plan(target: McpTarget) -> McpInstallPlan:
    incoming = target.to_server_config()
    existing = _get_mcp_servers().get(target.name)
    is_update = isinstance(existing, dict)
    cfg = ({k: v for k, v in existing.items() if k not in _LAUNCH_KEYS} | incoming) if is_update else incoming
    prev_launch = (
        launch_target(existing.get("url"), existing.get("command"), existing.get("args"), existing.get("env"), existing.get("cwd"))
        if is_update else None
    )
    previous_target = prev_launch["target"] if isinstance(prev_launch, dict) else None
    launch = launch_target(cfg.get("url"), cfg.get("command"), cfg.get("args"), cfg.get("env"), cfg.get("cwd"))
    if launch is not None and previous_target and previous_target != launch.get("target"):
        launch = {**launch, "previous_target": previous_target}
    secrets = build_profile_secret_scope(Path(get_hermes_home())) if is_update and target.env_keys else {}
    env_fields = _env_fields(target.env_keys, secrets)
    return McpInstallPlan(target.name, cfg, launch, env_fields, is_update, previous_target, target.auth == "oauth")


def _env_fields(keys: Sequence[str], saved: Mapping[str, str], *, always_required: bool = False) -> tuple[dict[str, Any], ...]:
    """The card's masked fields: a key already saved in .env may be left blank to keep it, unless
    *always_required* (a rotation whose only key is the one being replaced)."""
    def keep(key: str) -> bool:
        return not always_required and bool(saved.get(key))

    return tuple(
        {
            "name": key,
            "required": not keep(key),
            "secret": True,
            "default": "",
            "prompt": f"{key} (saved in .env; leave blank to keep)" if keep(key) else f"Enter {key}",
        }
        for key in keys
    )


def _saved_raw_server(name: str) -> Optional[dict[str, Any]]:
    """``mcp_servers.<name>`` exactly as written: ``${VAR}`` placeholders unexpanded."""
    servers = read_raw_config_readonly().get("mcp_servers")
    cfg = servers.get(name) if isinstance(servers, dict) else None
    return copy.deepcopy(cfg) if isinstance(cfg, dict) else None


def build_secret_rotation_plan(name: str) -> Optional[McpInstallPlan]:
    """The plan for ``authorize`` on a saved non-OAuth server whose env or headers reference
    ``${VAR}`` secrets: the card asks for those values again. None means authorize is OAuth."""
    cfg = _saved_raw_server(name)
    if cfg is None or str(cfg.get("auth") or "").lower() == "oauth":
        return None
    keys = _rotatable_env_refs(cfg)
    if not keys:
        return None
    saved = build_profile_secret_scope(Path(get_hermes_home()))
    launch = launch_target(cfg.get("url"), cfg.get("command"), cfg.get("args"), cfg.get("env"), cfg.get("cwd"))
    # One key: approving with it blank would reconnect with the value that just failed.
    fields = _env_fields(keys, saved, always_required=len(keys) == 1)
    return McpInstallPlan(name, cfg, launch, fields, True, None, False, rotate_secrets=True)


def _rotatable_env_refs(cfg: Mapping[str, Any]) -> list[str]:
    """The ``.env`` names a saved server's url, env and headers reference."""
    values = [cfg["url"]] if isinstance(cfg.get("url"), str) else []
    values += [v for section in ("env", "headers") if isinstance(cfg.get(section), dict)
               for v in cfg[section].values() if isinstance(v, str)]
    return env_var_refs(values)


def validate_env_writable(env_values: Mapping[str, str]) -> dict[str, str]:
    """The non-empty submitted values, or ``ValueError`` before any write when one key is locked or
    on the writer denylist (``save_env_value`` would refuse it after earlier keys were written)."""
    cleaned = {k.strip(): v for k, v in env_values.items() if k and k.strip() and v}
    for key in cleaned:
        validate_env_var_name_for_write(key)
        require_env_writable(key, "set")
    return cleaned


def _restore_env_secrets(previous: Mapping[str, Optional[str]]) -> None:
    """Put the touched ``.env`` keys back: the old value when there was one, removed otherwise.
    Best-effort per key: a failed restore warns rather than masking the error the rollback answers."""
    env_path = Path(get_hermes_home()) / ".env"
    for key, value in previous.items():
        try:
            if value is None:
                remove_env_value(key, only_if_stored=True)
            else:
                save_env_value(key, value, env_path=env_path)
        except Exception:
            logger.warning("MCP install rollback could not restore env %s", key, exc_info=True)


def commit_env_secrets(env_values: Mapping[str, str]) -> Callable[[], None]:
    """Validate and persist setup secrets, returning a rollback that restores what was there.

    Every key is validated before the first write, and a failure mid-write restores the keys
    already written, so a failed install leaves the previous ``.env`` state rather than a
    half-written set.
    """
    cleaned = validate_env_writable(env_values)
    if not cleaned:
        return lambda: None
    env_path = Path(get_hermes_home()) / ".env"
    previous = {key: get_env_value_prefer_dotenv(key) for key in cleaned}
    written: list[str] = []
    try:
        for key, value in cleaned.items():
            save_env_value(key, value, env_path=env_path)
            written.append(key)
    except Exception:
        _restore_env_secrets({key: previous[key] for key in written})
        raise
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        logger.debug("could not chmod 0600 on %s", env_path, exc_info=True)
    return lambda: _restore_env_secrets(previous)


def sync_live_mcp_runtime() -> bool:
    try:
        from tools.mcp.runtime import reconcile_mcp_servers_with_config  # health: allow PLC0415 -- avoid connectors<->mcp startup import

        reconcile_mcp_servers_with_config()
        return True
    except Exception:
        logger.debug("MCP runtime reconcile skipped", exc_info=True)
        return False


def reconcile_and_register_server(name: str) -> bool:
    from tools.mcp.manager import register_mcp_servers  # health: allow PLC0415 -- avoid connectors<->mcp startup import
    from tools.mcp.runtime import reconcile_mcp_servers_with_config  # health: allow PLC0415 -- avoid connectors<->mcp startup import
    from tools.mcp.transport import _load_mcp_config  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    from tools.registry import session_tool_scope  # health: allow PLC0415 -- avoid connectors<->registry startup import

    # A config server belongs to the profile. Connected under a session tool scope it would be a
    # second connection that closes with the session, and the editor's servers would be judged
    # against config.yaml.
    with server_mutation_guard(name), session_tool_scope(None):
        diff = reconcile_mcp_servers_with_config()
        current = _load_mcp_config().get(name)
        if not isinstance(current, dict) or current.get("enabled", True) is False:
            return False
        if name not in (diff.get("added") or ()):
            register_mcp_servers({name: current})
        return True


def _live_server_registration_state(server_name: str, cfg: dict[str, Any], *, wait_seconds: float = 10.0) -> tuple[bool, str]:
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


class _ConfigRejected(RuntimeError):
    failure_class = "config_rejected"


def _probe_with_submitted_env(server_name: str, cfg: dict[str, Any], cleaned_env: Mapping[str, str]) -> tuple[str, ...]:
    """Connect to *cfg* once with the submitted values over the profile's saved secrets; nothing is written."""
    from tools.mcp.auth import login_connect_timeout, suppress_interactive_oauth  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    home = Path(get_hermes_home()).expanduser().resolve(strict=False)
    ephemeral = {**build_profile_secret_scope(home), **cleaned_env}
    with bind_state(scope_for_profile(home), secrets=ephemeral, terminal=False), suppress_interactive_oauth():
        return tuple(t for t, _ in _probe_single_server(server_name, cfg, connect_timeout=login_connect_timeout(cfg)))


def probe_and_commit_plain_install(server_name: str, cfg: dict[str, Any], submitted_env: Mapping[str, str]) -> McpInstallOutcome:
    cleaned_env = validate_env_writable(submitted_env)
    probed = _probe_with_submitted_env(server_name, cfg, cleaned_env)
    previous_entry = _mcp_server_entry(server_name)
    rollback_env = commit_env_secrets(cleaned_env)
    try:
        with config_write_scope(None):
            if not _save_mcp_server(server_name, cfg):
                raise _ConfigRejected(f"'{server_name}' was rejected: suspicious command/args configuration")
    except Exception:
        _restore_mcp_server_entry(server_name, previous_entry)
        rollback_env()
        raise
    if not sync_live_mcp_runtime():
        return McpInstallOutcome(probed, False, "Live MCP reconciliation failed after saving configuration; retry enable to reload.")
    registered, reg_err = _live_server_registration_state(server_name, cfg)
    return McpInstallOutcome(probed, registered, reg_err)


def rotate_plain_server_secrets(server_name: str, cfg: dict[str, Any], submitted_env: Mapping[str, str]) -> McpInstallOutcome:
    """Probe the saved server *cfg* (raw, ``${VAR}`` unexpanded) with the new values, then write them
    to .env and reconnect it.

    The saved entry already references the values as ``${VAR}``, so config.yaml is never written: a
    rejected value leaves both files as they were, and an accepted one cannot clobber a field."""
    cleaned_env = validate_env_writable(submitted_env)
    probed = _probe_with_submitted_env(server_name, cfg, cleaned_env)

    with server_mutation_guard(server_name):
        commit_env_secrets(cleaned_env)
    try:
        if not reconcile_and_register_server(server_name):
            return McpInstallOutcome(probed, False, f"'{server_name}' is disabled; enable it to connect.")
    except Exception:
        logger.debug("MCP reconnect after secret rotation failed for %s", server_name, exc_info=True)
        return McpInstallOutcome(probed, False, "Live MCP reconnect failed after saving the new value(s); retry enable to reload.")
    registered, reg_err = _live_server_registration_state(server_name, cfg)
    if not registered:
        from tools.mcp.runtime import reconnect_mcp_server  # health: allow PLC0415 -- avoid connectors<->mcp startup import

        # Same transport identity (a kept value) leaves a parked server parked: wake it once.
        if reconnect_mcp_server(server_name):
            registered, reg_err = _live_server_registration_state(server_name, cfg)
    return McpInstallOutcome(probed, registered, reg_err)


def set_plain_server_enabled(server_name: str, *, enabled: bool) -> None:
    from tools.mcp.models import write_mcp_server_enabled  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    def mutate() -> None:
        with config_write_scope(None):
            config = load_config()
            servers = config.get("mcp_servers")
            if not isinstance(servers, dict) or not isinstance(servers.get(server_name), dict):
                raise ValueError(f"'{server_name}' is not a configured MCP server")
            write_mcp_server_enabled(servers[server_name], enabled)
            save_config(config)

    with server_mutation_guard(server_name):
        if not enabled:
            fence_server_mutation(server_name, str(Path(get_hermes_home()).expanduser().resolve(strict=False)), mutate)
        else:
            mutate()
        sync_live_mcp_runtime()


def remove_plain_server(server_name: str) -> None:
    from tools.mcp.auth import HermesTokenStorage  # health: allow PLC0415 -- avoid connectors<->mcp startup import
    from tools.mcp.auth.coordinator import get_manager  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    home_str = str(Path(get_hermes_home()).expanduser().resolve(strict=False))

    def mutate() -> None:
        with config_write_scope(None):
            if not _remove_mcp_server(server_name):
                raise ValueError(f"'{server_name}' is not a configured MCP server")

    with server_mutation_guard(server_name):
        fence_server_mutation(server_name, home_str, mutate)
        for label, fn in (
            ("token storage", lambda: HermesTokenStorage(server_name).clear()),
            ("OAuth coordinator", lambda: get_manager().remove(server_name, hermes_home=home_str)),
        ):
            try:
                fn()
            except Exception:
                logger.debug("clearing %s for %s failed", label, server_name, exc_info=True)
        sync_live_mcp_runtime()


def _normalize_mcp_state(row: Mapping[str, Any], raw_cfg: Optional[Mapping[str, Any]] = None) -> tuple[str, Optional[str]]:
    if row.get("disabled"):
        return "disabled", "enable"
    if row.get("needs_auth"):
        return "needs_auth", "authorize"
    if row.get("credentials_rejected"):
        # A literal header has nothing in .env for authorize to replace: the fix is editing config.yaml.
        literal_headers = bool(raw_cfg and raw_cfg.get("headers")) and not _rotatable_env_refs(raw_cfg or {})
        return "needs_auth", None if literal_headers else "authorize"
    if row.get("connected") or row.get("status") == "lazy":
        return "connected", None
    if row.get("error"):
        return "error", "authorize" if row.get("transport") == "http" else None
    return "not_connected", None


def build_mcp_status_rows(names: Sequence[str], flt: StatusFilter) -> list[dict[str, Any]]:
    from tools.mcp.manager import get_mcp_status  # health: allow PLC0415 -- avoid connectors<->mcp startup import

    configured = {k: v for k, v in _get_mcp_servers().items() if isinstance(v, dict)}
    raw_servers = read_raw_config_readonly().get("mcp_servers")
    raw_servers = raw_servers if isinstance(raw_servers, dict) else {}
    wanted = {n.lower() for n in names} if names else None
    out: list[dict[str, Any]] = []
    for row in get_mcp_status(configured=configured, include_runtime=True):
        name = str(row.get("name") or "")
        if not name or (wanted is not None and name.lower() not in wanted):
            continue
        raw_cfg = raw_servers.get(name)
        state, next_action = _normalize_mcp_state(row, raw_cfg if isinstance(raw_cfg, dict) else None)
        if flt.state and state != flt.state:
            continue
        if flt.query and not status_query_matches(flt.query, name, str(row.get("transport", ""))):
            continue
        tools = row.get("tools")
        tool_count = len(tools) if isinstance(tools, list) else (tools if isinstance(tools, int) and not isinstance(tools, bool) else int(row.get("tool_count") or 0))
        entry: dict[str, Any] = {"name": name, "kind": "mcp", "transport": row.get("transport") or "unknown", "state": state, "tool_count": tool_count}
        if next_action:
            entry["next_action"] = next_action
        if row.get("error"):
            entry["error"] = str(row["error"])
        out.append(entry)
    return out


def _has_interactive_approver() -> bool:
    if _is_single_query_approval_context() or _is_cron_approval_context():
        return False
    if _is_gateway_approval_context() or _get_session_platform() == "api_server":
        try:
            return approval_gate._gateway_notify_cb(get_current_session_key()) is not None
        except Exception:
            logger.debug("MCP approval session key lookup failed", exc_info=True)
            return False
    return not _no_user_can_answer() and _get_approval_callback() is not None


def request_interactive_mcp_approval(action: str, target_name: str, launch: Optional[Mapping[str, Any]]) -> tuple[bool, str]:
    if not _has_interactive_approver():
        return False, "headless"
    summary = (launch or {}).get("target") or target_name
    verb = _APPROVAL_VERBS.get(action, f"MCP {action}")
    decision = request_elicitation_consent(
        str(summary),
        f"{verb} '{target_name}'",
        surface="mcp-manage-connections",
        title=f"{verb}: {target_name}",
    )
    return (True, "approved") if decision == "accept" else (False, "denied")
