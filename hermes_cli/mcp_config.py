"""MCP Server Management CLI — ``hermes mcp`` subcommand."""

import asyncio
import contextlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from hermes_cli.config import (
    cfg_get,
    load_config,
    save_config,
    get_env_value,
    save_env_value,
    get_hermes_home,
)
from hermes_cli.colors import Colors, color
from hermes_constants import display_hermes_home
from hermes_cli.mcp_security import validate_mcp_server_entry
from tools.mcp.transport import _ENV_VAR_PATTERN
from tools.mcp.models import _env_ref_name, mcp_server_enabled
from tools.mcp.errors import liveness_for
from hermes_cli.plugins import discover_plugins

logger = logging.getLogger(__name__)

_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


_AUTH_SCHEME_PREFIX_RE = re.compile(
    r"^(?:Bearer|Basic|Token|Digest)\s+",
    re.IGNORECASE,
)
_DIGEST_PARAM_NAMES = (
    "username|response|opaque|cnonce|nonce|uri|realm|qop|nc|algorithm"
)
_DIGEST_PARAM = (
    rf"(?:{_DIGEST_PARAM_NAMES})\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s,]+)"
)
_DIGEST_PARAMS = rf"{_DIGEST_PARAM}(?:\s*,\s*{_DIGEST_PARAM})*"
_PROBE_REDACTION_RES: Optional[tuple[re.Pattern[str], ...]] = None


def _credential_header_names() -> str:
    from agent.redact_headers import _SECRET_HEADER_NAMES

    return rf"(?:(?:Proxy-)?Authorization|{_SECRET_HEADER_NAMES})"


def _probe_redaction_res() -> tuple[re.Pattern[str], ...]:
    global _PROBE_REDACTION_RES
    if _PROBE_REDACTION_RES is not None:
        return _PROBE_REDACTION_RES
    header = _credential_header_names()
    mapping = re.compile(
        rf"""(['\"])({header})\1(\s*:\s*)(['\"])((?:\\.|(?!\4).)*)\4""",
        re.IGNORECASE,
    )
    unquoted_mapping = re.compile(
        rf"""(['\"])({header})\1(\s*:\s*)(?!['\"])([^\s,}}\]]+)""",
        re.IGNORECASE,
    )
    wire = re.compile(
        rf"({header})(\s*:\s*)([^\n\r]+)",
        re.IGNORECASE,
    )
    bare_scheme = re.compile(
        rf"\b(Bearer|Basic|Token)(\s+)([^\s\"']+)"
        rf"|\b(Digest)(\s+)({_DIGEST_PARAMS})",
        re.IGNORECASE,
    )
    _PROBE_REDACTION_RES = (mapping, unquoted_mapping, wire, bare_scheme)
    return _PROBE_REDACTION_RES


def _mask_header_field_value(value: str) -> str:
    """Replace a credential header's complete associated value with ``***``.

    A leading auth scheme word is kept for debugging; Digest parameters are
    part of the field value and are not tokenized.
    """
    scheme = _AUTH_SCHEME_PREFIX_RE.match(value)
    if scheme:
        return f"{scheme.group(0)}***"
    return "***"


def _sub_mapping_header(match: re.Match[str]) -> str:
    return (
        f"{match.group(1)}{match.group(2)}{match.group(1)}"
        f"{match.group(3)}{match.group(4)}"
        f"{_mask_header_field_value(match.group(5))}{match.group(4)}"
    )


def _sub_unquoted_mapping_header(match: re.Match[str]) -> str:
    return (
        f"{match.group(1)}{match.group(2)}{match.group(1)}"
        f"{match.group(3)}{_mask_header_field_value(match.group(4))}"
    )


def _sub_wire_header(match: re.Match[str]) -> str:
    return f"{match.group(1)}{match.group(2)}{_mask_header_field_value(match.group(3))}"


def _sub_bare_scheme(match: re.Match[str]) -> str:
    if match.group(1):
        return f"{match.group(1)}{match.group(2)}***"
    return f"{match.group(4)}{match.group(5)}***"


def redact_mcp_probe_text(text: object) -> str:
    """Fully redact MCP probe/display strings before they leave the process.

    Recognized credential header fields (Authorization / Proxy-Authorization
    and ``agent.redact_headers._SECRET_HEADER_NAMES``) have their complete associated
    value replaced with ``***``. Bare Bearer/Basic/Token/Digest spans are
    covered the same way. The generic secret redactor then runs with
    ``force=True`` as defense in depth.
    """
    raw = "" if text is None else str(text)
    if not raw:
        return raw
    mapping, unquoted_mapping, wire, bare_scheme = _probe_redaction_res()
    redacted = mapping.sub(_sub_mapping_header, raw)
    redacted = unquoted_mapping.sub(_sub_unquoted_mapping_header, redacted)
    redacted = wire.sub(_sub_wire_header, redacted)
    redacted = bare_scheme.sub(_sub_bare_scheme, redacted)
    from agent.redact import redact_sensitive_text

    return redact_sensitive_text(redacted, force=True)


def _header_value_is_only_env_refs(value: str) -> bool:
    """True when every non-scheme span in *value* is a ``${VAR}`` reference."""
    leftover = _ENV_VAR_PATTERN.sub("", value)
    leftover = _AUTH_SCHEME_PREFIX_RE.sub("", leftover)
    return leftover.strip(" \t;,") == ""


def redact_mcp_header_display(name: str, value: object) -> str:
    """Fail-closed CLI display for a credential-shaped MCP header.

    A value that is only ``${ENV}`` references (optionally with an auth scheme
    word) may be shown — it carries no secret. Anything else, including opaque
    API keys and mixed template+literal strings, is replaced with ``***``.
    ``name`` stays paired with the value so callers cannot drop the header
    identity before this policy runs.
    """
    raw = "" if value is None else str(value)
    if raw and _header_value_is_only_env_refs(raw):
        return raw
    redact_mcp_probe_text(f"{name}: {raw}")
    return "***"


def _redact_probe_exception(exc: BaseException) -> Exception:
    """Return a raise-able exception whose ``str()`` is safe to print."""
    root = _unwrap_exception_group(exc)
    safe = redact_mcp_probe_text(root)
    if safe == str(root) and isinstance(root, Exception):
        return root
    try:
        rebuilt = type(root)(safe)
        if str(rebuilt) == safe and isinstance(rebuilt, Exception):
            return rebuilt
    except Exception:
        pass
    return RuntimeError(safe)


_MCP_PRESETS: dict[str, dict[str, Any]] = {
    "codex": {"command": "codex", "args": ["mcp-server"]},
}


def _info(text: str): print(color(f"  {text}", Colors.DIM))
def _success(text: str): print(color(f"  ✓ {text}", Colors.GREEN))
def _warning(text: str): print(color(f"  ⚠ {text}", Colors.YELLOW))
def _error(text: str): print(color(f"  ✗ {text}", Colors.RED))


def _confirm(question: str, default: bool = True) -> bool:
    default_str = "Y/n" if default else "y/N"
    try:
        val = input(color(f"  {question} [{default_str}]: ", Colors.YELLOW)).strip().lower()
    except (KeyboardInterrupt, EOFError):
        print()
        return default
    return val in {"y", "yes"} if val else default


def _print_tools(tools: list[tuple[str, str]], width: int, desc_max: int) -> None:
    for tool_name, desc in tools:
        short = desc[:desc_max] + "..." if len(desc) > desc_max else desc
        print(f"    {color(tool_name, Colors.GREEN):{width}s} {short}")


def _get_mcp_servers(config: Optional[dict] = None) -> dict[str, dict]:
    """Return the ``mcp_servers`` dict from config, or empty dict."""
    if config is None:
        config = load_config()
    servers = config.get("mcp_servers")
    return servers if servers and isinstance(servers, dict) else {}


def record_mcp_install(source: str, name: Optional[str], outcome: str, *, failure_class: Optional[str] = None,
                       error: Optional[BaseException] = None) -> None:
    """One shared-metrics extension install for an MCP server added by hand (``name`` is None: custom).
    A failed one names its ``failure_class`` or passes the raised ``error`` (classified by its type)."""
    from hermes_cli.observability.shared_metrics_events import record_extension_install

    record_extension_install(kind="mcp_server", source=source, name=name, outcome=outcome,
                             failure_class=failure_class, error=error)


def _tool_filters(cfg: dict) -> tuple[Optional[list], Optional[list]]:
    """Return the ``(include, exclude)`` tool lists from a server config; ``None`` = key absent.

    An explicit ``include: []`` is a real (block-all) whitelist — the runtime registers nothing
    (tools/mcp/registration.py) — so it must not collapse to "no filter" here (#12865).
    """
    tools_cfg = cfg.get("tools", {})
    if not isinstance(tools_cfg, dict):
        return None, None
    include, exclude = tools_cfg.get("include"), tools_cfg.get("exclude")
    return (
        include if isinstance(include, list) else None,
        exclude if isinstance(exclude, list) else None)


def _save_mcp_server(name: str, server_config: dict, *, authorized_pool: str = "") -> bool:
    """Add or update a server entry in config.yaml.

    Returns False when a high-signal exfiltration-shaped stdio command is rejected (shell+egress
    payloads are blocked rather than whitelisting command families). An OAuth identity change
    (endpoint/client/transport) revokes the credentials the OLD entry resolved to — see
    :class:`_OAuthPoolTransition` for why that revocation is scoped and deferred past the write.
    ``authorized_pool`` is the pool an authorization of *server_config* just wrote its grant to
    (the dashboard/TUI/connector flows save after authorizing): that pool is never revoked.
    """
    if not _validate_or_warn(name, server_config):
        return False
    config = load_config()
    transition = _OAuthPoolTransition.for_change(
        name, _get_mcp_servers(config).get(name), server_config, keep_pool=authorized_pool)
    config.setdefault("mcp_servers", {})[name] = server_config
    _save_with_oauth_transitions(config, [transition])
    return True


def _validate_or_warn(name: str, server_config: dict) -> bool:
    """Print every suspicious-config issue as a warning; True when the entry is clean."""
    issues = validate_mcp_server_entry(name, server_config)
    for issue in issues:
        _warning(issue)
    if issues:
        _warning(f"Server '{name}' was NOT saved due to suspicious configuration.")
    return not issues


def _lookup_server(
    name: str, servers: dict[str, dict], available_label: str = "Available servers"
) -> Optional[dict]:
    """Return the named server config, or print the not-found hint and return None."""
    if name in servers:
        return servers[name]
    _error(f"Server '{name}' not found in config.")
    if servers:
        _info(f"{available_label}: {', '.join(servers)}")
    return None


def _remove_mcp_server(name: str) -> bool:
    """Remove a server from config.yaml and revoke its OAuth state as one governed lifecycle.
    Returns True if it existed. The pool is deleted and tombstoned only AFTER the config write
    commits (:class:`_OAuthPoolTransition`), so a failed write leaves the still-configured server
    with its credentials intact and no rebuild block."""
    config = load_config()
    servers = config.get("mcp_servers") or {}
    if name not in servers:
        return False
    transition = _OAuthPoolTransition.for_removal(name, servers[name])
    del servers[name]
    if not servers:
        config.pop("mcp_servers", None)
    _save_with_oauth_transitions(config, [transition])
    return True


def _oauth_storage_identity(entry: dict) -> tuple:
    """What a stored grant is bound to: endpoint, auth mode, transport and the ``oauth:`` block
    minus the ``share_with_profiles`` export flag and ``flow`` (the export changes WHERE the grant
    lives and the flow HOW it is obtained, not WHAT it is for, so neither may revoke anything)."""
    from tools.mcp.auth.storage import oauth_identity

    oauth = entry.get("oauth")
    return (entry.get("url"), entry.get("auth"), entry.get("transport"),
            oauth_identity(oauth) if isinstance(oauth, dict) else {})


class _OAuthPoolTransition:
    """The credential side of one ``mcp_servers`` config mutation, applied after the write commits.

    Two invariants the manager already keeps for LIVE providers must hold for config edits too:

    * **Participant detach is not pool revocation.** A named profile that shares a root-exported
      pool and changes or removes its own entry LEAVES the pool: its cached provider is evicted,
      a changed entry resolves a local pool next time, and the root grant survives for root and
      every sibling. Only a mutation of the pool's OWN home — the root editing/removing its export,
      or any home changing an identity whose grant lives in its own ``mcp-tokens/`` — deletes the
      pool, because the new identity must not reload tokens minted for the old one.
    * **Credentials outlive a failed write.** A provisional quarantine hides the old identity
      before ``save_config()`` publishes the new one. No credential, epoch or tombstone changes
      until the save succeeds; failure releases only this writer's quarantine claim.

    ``for_change`` / ``for_removal`` capture the OLD entry's resolved pool while the old config is
    still on disk (a shared pool is only resolvable through it); ``commit`` targets that captured
    path explicitly, never re-resolving through the config that has since changed.
    """

    def __init__(self, name: str, *, home: Path, pool: str = "", revoke: bool = False,
                 tombstone: bool = False, unblock: bool = False):
        self.name, self.home, self.pool = name, home, pool
        self.revoke, self.tombstone, self.unblock = revoke, tombstone, unblock
        self.quarantine_owner = None

    def prepare(self) -> None:
        """Hide the old identity before publishing config, without consuming its credentials."""
        if self.revoke:
            from tools.mcp.auth.storage import HermesTokenStorage
            storage = HermesTokenStorage(self.name, token_dir=Path(self.pool).parent, canonical=True)
            self.quarantine_owner = storage.quarantine()

    def abort(self) -> None:
        """A failed config save leaves the old grant and epoch authoritative."""
        if self.quarantine_owner is not None:
            from tools.mcp.auth.storage import HermesTokenStorage
            HermesTokenStorage(self.name, token_dir=Path(self.pool).parent, canonical=True).cancel_quarantine(self.quarantine_owner)

    @staticmethod
    def _pools(name: str, home: Path) -> tuple[str, str]:
        """``(resolved pool under the current on-disk config, this home's own local pool)``."""
        from tools.mcp.auth.storage import HermesTokenStorage

        return (HermesTokenStorage(name, hermes_home=home).pool_path,
                HermesTokenStorage(name, hermes_home=home, token_dir=home / "mcp-tokens").pool_path)

    @classmethod
    def for_change(cls, name: str, previous: Any, new: dict, *, keep_pool: str = "") -> "_OAuthPoolTransition":
        """Transition for upserting *new* over *previous* (None when the entry is being added).
        ``keep_pool`` holds a grant already minted for *new*: when the old identity resolved to that
        same pool it is not revoked (the tokens there are the new identity's, not the old one's)."""
        home = get_hermes_home()
        if not (isinstance(previous, dict) and previous.get("auth") == "oauth"):
            # A fresh add (or non-OAuth → OAuth) is a deliberate re-add: lift any removal tombstone.
            return cls(name, home=home, unblock=not keep_pool and new.get("auth") == "oauth")
        if _oauth_storage_identity(previous) == _oauth_storage_identity(new):
            return cls(name, home=home, unblock=not keep_pool)
        old_pool, local_pool = cls._pools(name, home)
        if keep_pool and old_pool == keep_pool:
            # The pool now holds the new identity's grant: keep it, but drop the cached provider
            # built for the old identity. Left cached, its stale URL reads as an identity change
            # on the next connect, and the manager would wipe the grant just authorized.
            return cls(name, home=home, pool=old_pool)
        return cls(name, home=home, pool=old_pool, revoke=old_pool == local_pool, unblock=not keep_pool)

    @classmethod
    def for_removal(cls, name: str, previous: Any) -> "_OAuthPoolTransition":
        """Transition for deleting *previous*: the pool is revoked AND tombstoned when it is this
        home's own (the root removing its export revokes the grant every profile used — the owner's
        removal is the one case where that is the intent); a participant's removal only detaches."""
        home = get_hermes_home()
        if not (isinstance(previous, dict) and previous.get("auth") == "oauth"):
            return cls(name, home=home)
        old_pool, local_pool = cls._pools(name, home)
        owned = old_pool == local_pool
        return cls(name, home=home, pool=old_pool, revoke=owned, tombstone=owned)

    def commit(self) -> None:
        """Apply the credential side; the config write has already succeeded."""
        from tools.mcp.auth.coordinator import get_manager

        manager = get_manager()
        if self.revoke:
            manager.remove(self.name, hermes_home=self.home, pool_path=self.pool, block_rebuild=self.tombstone,
                           detach_participants=True, quarantine_owner=self.quarantine_owner)
        elif self.pool:
            manager.detach(self.name, hermes_home=self.home)
        if self.unblock:
            manager.unblock(self.name, hermes_home=self.home)


def _save_with_oauth_transitions(config: dict, transitions: list[_OAuthPoolTransition]) -> None:
    """Quarantine first, publish config, then revoke; failed publication restores availability."""
    try:
        for transition in transitions:
            transition.prepare()
        save_config(config)
    except BaseException:
        for transition in transitions:
            transition.abort()
        raise
    for transition in transitions:
        transition.commit()


def _replace_mcp_servers(servers: dict[str, dict]) -> tuple[bool, list[str]]:
    """Replace the WHOLE ``mcp_servers`` map in config.yaml.

    Every entry is validated up front; any suspicious entry rejects the whole save (``(False,
    issues)``) so a bad paste can't be partially applied. An empty map removes the key entirely.
    OAuth entries that vanish or change identity get the same post-commit credential transition
    as ``_remove_mcp_server`` / ``_save_mcp_server``.
    """
    issues: list[str] = []
    for name, cfg in servers.items():
        if not isinstance(cfg, dict):
            issues.append(f"Server '{name}': expected an object")
            continue
        issues.extend(validate_mcp_server_entry(name, cfg))
    if issues:
        return False, issues
    config = load_config()
    existing = _get_mcp_servers(config)
    transitions = [
        _OAuthPoolTransition.for_change(name, previous, servers[name]) if name in servers
        else _OAuthPoolTransition.for_removal(name, previous)
        for name, previous in existing.items()]
    transitions += [_OAuthPoolTransition.for_change(name, None, cfg) for name, cfg in servers.items() if name not in existing]
    if servers:
        config["mcp_servers"] = dict(servers)
    else:
        config.pop("mcp_servers", None)
    _save_with_oauth_transitions(config, transitions)
    return True, []


def _env_key_for_server(name: str) -> str:
    """Convert server name to an env-var key like ``MCP_MYSERVER_API_KEY``."""
    suffix = re.sub(r"[^A-Za-z0-9_]", "_", name.upper()).strip("_")
    return f"MCP_{suffix}_API_KEY"


def _strip_bearer_prefix(token: str) -> str:
    """Strip a leading ``Bearer `` from a pasted token.

    The header template already stores ``Authorization: Bearer ${MCP_X_API_KEY}``; a token pasted
    with its own prefix would send ``Bearer Bearer <jwt>`` and get a 401.

    Normalize on save. (#37792)
    """
    if not isinstance(token, str):
        return token
    stripped = token.strip()
    if stripped[:7].lower() == "bearer ":
        return stripped[7:].strip()
    return stripped


def _bearer_auth_headers(name: str) -> dict[str, str]:
    """Build the persisted Authorization header template for a named MCP server.

    The secret lives in the profile's ``.env``; CLI and Dashboard share this so they produce
    byte-equivalent config.
    """
    return {"Authorization": f"Bearer ${{{_env_key_for_server(name)}}}"}


def _save_bearer_auth_token(name: str, token: str) -> dict[str, str]:
    """Persist a normalized Bearer token to ``.env`` and return the header template for config.yaml."""
    normalized = _strip_bearer_prefix(token)
    if not normalized or normalized.lower() == "bearer":
        raise ValueError("Bearer token is required")
    save_env_value(_env_key_for_server(name), normalized)
    return _bearer_auth_headers(name)


def _parse_env_assignments(raw_env: Optional[list[str]]) -> dict[str, str]:
    """Parse ``KEY=VALUE`` strings from CLI args into an env dict."""
    parsed: dict[str, str] = {}
    for item in raw_env or []:
        text = str(item or "").strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(f"Invalid --env value '{text}' (expected KEY=VALUE)")
        key, value = text.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid --env value '{text}' (missing variable name)")
        if not _ENV_VAR_NAME_RE.match(key):
            raise ValueError(f"Invalid --env variable name '{key}'")
        parsed[key] = value
    return parsed


def _apply_mcp_preset(
    name: str,
    *,
    preset_name: Optional[str],
    url: Optional[str],
    command: Optional[str],
    cmd_args: list[str],
    server_config: dict[str, Any]) -> tuple[Optional[str], Optional[str], list[str], bool]:
    """Apply a known MCP preset when transport details were omitted."""
    if not preset_name:
        return url, command, cmd_args, False
    preset = _MCP_PRESETS.get(preset_name)
    if not preset:
        raise ValueError(f"Unknown MCP preset: {preset_name}")
    if url or command:
        return url, command, cmd_args, False
    url, command = preset.get("url"), preset.get("command")
    cmd_args = list(preset.get("args") or [])
    if url:
        server_config["url"] = url
    if command:
        server_config["command"] = command
    if cmd_args:
        server_config["args"] = cmd_args
    return url, command, cmd_args, True


def _resolve_mcp_server_config(config: dict) -> dict:
    """Resolve ``${ENV}`` placeholders in a server config before connecting.

    Mirrors ``_load_mcp_config()`` in ``tools/mcp/client.py``; without it the discovery probe sent
    literal placeholders in header templates and auth-requiring servers returned 401.

    Mirrors ``_load_mcp_config()`` in ``tools/mcp/client.py``: load ``~/.hermes/.env`` into ``os.environ`` and
    recursively interpolate any ``${VAR}`` placeholders. The CLI builds header templates like
    ``Authorization: Bearer ${MCP_X_API_KEY}`` but the probe path never resolved them, so the discovery
    probe sent the literal placeholder and auth-requiring servers (e.g. n8n) returned 401 — while runtime
    tool loading worked because it interpolates. (#37792)
    """
    from tools.mcp.transport import _interpolate_env_vars
    from agent.secret_scope import current_secret_scope

    if current_secret_scope() is None:
        try:
            from hermes_cli.env_loader import load_hermes_dotenv
            load_hermes_dotenv()
        except Exception:  # pragma: no cover — defensive
            pass
    return _interpolate_env_vars(config)


def _probe_single_server(
    name: str, config: dict, connect_timeout: Optional[float] = None, *, details: Optional[dict] = None
) -> list[tuple[str, str]]:
    """Temporarily connect to one MCP server, list its tools, disconnect.

    Returns ``(tool_name, description)`` tuples; raises on connection failure. ``details`` is an
    out-param filled with ``schema_chars``/``prompts``/``resources`` so the return shape stays stable.
    """
    from hermes_cli.profiles_run_elsewhere import require_home_runs_here
    require_home_runs_here()
    issues = validate_mcp_server_entry(name, config)
    if issues:
        rejected = ValueError("; ".join(issues))
        rejected.failure_class = "config_rejected"
        raise rejected

    from tools.mcp.runtime import _ensure_mcp_loop, _run_on_mcp_loop
    from tools.mcp.manager import _connect_server
    from tools.mcp.runtime import _stop_mcp_loop_if_idle
    from tools.mcp.models import _parse_boolish

    config = _resolve_mcp_server_config(config)
    if connect_timeout is None:
        try:
            connect_timeout = max(1.0, float(config.get("connect_timeout", 30)))
        except (TypeError, ValueError):
            connect_timeout = 30.0
    config["connect_timeout"] = connect_timeout

    _ensure_mcp_loop()
    tools_found: list[tuple[str, str]] = []

    async def _probe():
        from tools.mcp.runtime import capture_connected_servers

        claimed = []
        if details is not None:
            details["initialized"] = False
        try:
            with capture_connected_servers(claimed):
                server = await asyncio.wait_for(_connect_server(name, config), timeout=connect_timeout)
        except TimeoutError:
            raise TimeoutError(
                f"Connecting to MCP server '{name}' timed out after {float(connect_timeout):.0f}s "
                "(bounded by connect_timeout; an OAuth login also by oauth.timeout)"
            ) from None
        finally:
            if details is not None and claimed:
                details["initialized"] = claimed[0].initialize_result is not None
        try:
            for t in server._tools:
                desc = getattr(t, "description", "") or ""
                if len(desc) > 80:
                    desc = desc[:77] + "..."
                tools_found.append((t.name, desc))
            if details is not None:
                try:
                    import json as _json
                    from tools.mcp.schema import _convert_mcp_schema

                    details["schema_chars"] = {
                        t.name: len(_json.dumps(_convert_mcp_schema(name, t), separators=(",", ":"), default=str))
                        for t in server._tools
                    }
                except Exception:  # pragma: no cover — display-only extra
                    pass
                from tools.mcp.schema import extract_tool_annotations

                annotations = {
                    t.name: ann for t in server._tools
                    if (ann := extract_tool_annotations(t)) is not None
                }
                if annotations:
                    details["annotations"] = annotations
                tools_filter = config.get("tools") or {}
                advertised_caps = getattr(getattr(server, "initialize_result", None), "capabilities", None)

                def _wanted(cap: str) -> bool:
                    if not _parse_boolish(tools_filter.get(cap), default=True):
                        return False
                    return advertised_caps is None or getattr(advertised_caps, cap, None) is not None

                if _wanted("prompts"):
                    try:
                        details["prompts"] = len((await server.session.list_prompts()).prompts)
                    except Exception:
                        pass
                if _wanted("resources"):
                    try:
                        details["resources"] = len((await server.session.list_resources()).resources)
                    except Exception:
                        pass
        finally:
            await server.shutdown()

    try:
        _run_on_mcp_loop(_probe(), timeout=connect_timeout + 10)
    except BaseException as exc:
        redacted = _redact_probe_exception(exc)
        with contextlib.suppress(Exception):
            redacted.failure_class = probe_failure_class(exc)
        raise redacted from None
    finally:
        _stop_mcp_loop_if_idle()
    return tools_found


def normalize_mcp_tools_filter(raw: object) -> dict[str, list[str]] | None:
    """Validate and normalize an MCP ``tools`` filter (``include`` / ``exclude`` lists)."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("tools filter must be an object with optional 'include' or 'exclude' lists")
    out: dict[str, list[str]] = {}
    for key in ("include", "exclude"):
        if key not in raw or raw[key] is None:
            continue
        items = raw[key]
        if not isinstance(items, (list, tuple)):
            raise ValueError(f"tools.{key} must be a list of tool names")
        cleaned = [item.strip() for item in items if isinstance(item, str) and item.strip()]
        if len(cleaned) != len(items):
            raise ValueError(f"tools.{key} entries must be non-empty strings")
        if key == "include" or cleaned:
            out[key] = list(dict.fromkeys(cleaned))
    if "include" in out:
        out.pop("exclude", None)
    return out or None


def get_mcp_tools_override(config: object, server_name: str) -> dict[str, list[str]] | None:
    """Read ``plugins.mcp_tools.<server_name>`` from config if present and valid."""
    if not isinstance(config, Mapping):
        return None
    plugins_cfg = config.get("plugins")
    tools_map = plugins_cfg.get("mcp_tools") if isinstance(plugins_cfg, Mapping) else None
    raw = tools_map.get(server_name) if isinstance(tools_map, Mapping) else None
    if not isinstance(raw, Mapping):
        return None
    try:
        return normalize_mcp_tools_filter(raw)
    except ValueError:
        return None


def get_mcp_enabled_override(config: object, server_name: str) -> bool | None:
    """Read ``plugins.mcp_tools.<server_name>.enabled`` from config if present and boolean."""
    if not isinstance(config, Mapping):
        return None
    plugins_cfg = config.get("plugins")
    tools_map = plugins_cfg.get("mcp_tools") if isinstance(plugins_cfg, Mapping) else None
    raw = tools_map.get(server_name) if isinstance(tools_map, Mapping) else None
    if isinstance(raw, Mapping) and isinstance(raw.get("enabled"), bool):
        return raw["enabled"]
    return None


def apply_portable_server_overrides(
    name: str, cfg: Mapping[str, Any], user_cfg: object
) -> dict[str, Any]:
    """Overlay user tool filters, enabled state (``plugins.mcp_tools.<name>``), and saved OAuth state onto a portable server."""
    entry = dict(cfg)
    if tools_override := get_mcp_tools_override(user_cfg, name):
        entry["tools"] = tools_override
    if (enabled_override := get_mcp_enabled_override(user_cfg, name)) is not None:
        entry["enabled"] = enabled_override
    if entry.get("url") and not entry.get("auth") and not entry.get("headers") and _oauth_tokens_present(name):
        entry["auth"] = "oauth"
    return entry


def server_configs_with_sources(
    config_servers: Mapping[str, dict],
) -> tuple[dict[str, dict], dict[str, str | None]]:
    """Merge user ``mcp_servers`` with enabled portable plugin MCP servers and their overrides."""
    servers = {name: dict(cfg) for name, cfg in config_servers.items() if isinstance(cfg, dict)}
    plugins: dict[str, str | None] = {name: None for name in servers}
    try:
        from hermes_cli.plugins import get_plugin_manager
        from tools.mcp.transport import _filter_suspicious_mcp_servers

        discover_plugins()
        manager = get_plugin_manager()
        portable = _filter_suspicious_mcp_servers(manager.get_portable_mcp_servers())
        owners_fn = getattr(manager, "get_portable_mcp_server_plugins", None)
        owners = owners_fn() if callable(owners_fn) else {}
        user_cfg = load_config() if portable else {}
        for name, cfg in portable.items():
            if name not in servers:
                servers[name] = apply_portable_server_overrides(name, cfg, user_cfg)
                plugins[name] = owners.get(name)
    except Exception:
        logger.debug("Failed to load portable MCP servers for listing", exc_info=True)
    return servers, plugins


def save_mcp_server_tools_filter(
    name: str,
    *,
    include: Optional[list[str]] = None,
    exclude: Optional[list[str]] = None,
) -> dict[str, list[str]] | None:
    """Persist a ``tools`` filter (``include`` / ``exclude``) for either a config or plugin MCP server.

    Config-owned servers update ``mcp_servers.<name>.tools``; plugin-provided servers store overrides
    under ``plugins.mcp_tools.<name>`` without writing into ``mcp_servers``.
    """
    from hermes_cli import config as config_mod
    from hermes_cli import managed_scope
    from hermes_cli.plugins_state import _locked_plugin_state

    raw_filter: dict[str, Any] = {}
    if include is not None:
        raw_filter["include"] = include
    if exclude is not None:
        raw_filter["exclude"] = exclude
    normalized = normalize_mcp_tools_filter(raw_filter if raw_filter else None)

    servers, plugins = server_configs_with_sources(_get_mcp_servers())
    if name not in servers:
        raise KeyError(f"Server '{name}' not found")
    if config_mod.is_managed():
        raise PermissionError("MCP tool settings cannot be changed in a managed install")
    managed_key = f"plugins.mcp_tools.{name}" if plugins.get(name) else f"mcp_servers.{name}.tools"
    if managed_scope.is_key_managed(managed_key):
        raise PermissionError(f"MCP tool setting '{managed_key}' is administrator-managed")

    config_path = config_mod.get_config_path()
    if plugins.get(name):
        with _locked_plugin_state(config_path), config_mod._CONFIG_LOCK:
            raw_cfg = config_mod.read_user_config_raw()
            plugins_cfg = raw_cfg.get("plugins")
            if not isinstance(plugins_cfg, dict):
                plugins_cfg = {}
            tools_map = plugins_cfg.get("mcp_tools")
            if not isinstance(tools_map, dict):
                tools_map = {}
            existing_entry = tools_map.get(name)
            preserved_enabled = (
                existing_entry["enabled"]
                if isinstance(existing_entry, dict) and isinstance(existing_entry.get("enabled"), bool)
                else None
            )
            merged_entry: dict[str, Any] = dict(normalized or {})
            if preserved_enabled is False:
                merged_entry["enabled"] = False
            if not merged_entry:
                if name in tools_map:
                    tools_map.pop(name, None)
                    if not tools_map:
                        plugins_cfg.pop("mcp_tools", None)
                    if not plugins_cfg:
                        raw_cfg.pop("plugins", None)
                    config_mod.atomic_config_replace(config_path, raw_cfg)
                return None
            tools_map[name] = merged_entry
            plugins_cfg["mcp_tools"] = tools_map
            raw_cfg["plugins"] = plugins_cfg
            config_mod.atomic_config_replace(config_path, raw_cfg)
        return normalized

    with _locked_plugin_state(config_path), config_mod._CONFIG_LOCK:
        raw_cfg = config_mod.read_user_config_raw()
        mcp_servers = raw_cfg.get("mcp_servers")
        if not isinstance(mcp_servers, dict) or name not in mcp_servers or not isinstance(mcp_servers[name], dict):
            raise KeyError(f"Server '{name}' not found")
        entry = dict(mcp_servers[name])
        existing_tools = entry.get("tools")
        preserved = (
            {k: v for k, v in existing_tools.items() if k not in ("include", "exclude")}
            if isinstance(existing_tools, dict)
            else {}
        )
        merged_tools = {**preserved, **(normalized or {})}
        if merged_tools:
            entry["tools"] = merged_tools
        else:
            entry.pop("tools", None)
        mcp_servers[name] = entry
        config_mod.atomic_config_replace(config_path, raw_cfg)
    return normalized


def save_mcp_server_enabled(name: str, enabled: bool) -> bool:
    """Persist enabled/disabled state for either a config or plugin-provided MCP server."""
    from hermes_cli import config as config_mod
    from hermes_cli import managed_scope
    from hermes_cli.plugins_state import _locked_plugin_state
    from tools.mcp.models import write_mcp_server_enabled

    servers, plugins = server_configs_with_sources(_get_mcp_servers())
    if name not in servers:
        raise KeyError(f"Server '{name}' not found")
    if config_mod.is_managed():
        raise PermissionError("MCP server settings cannot be changed in a managed install")
    managed_key = f"plugins.mcp_tools.{name}" if plugins.get(name) else f"mcp_servers.{name}.enabled"
    if managed_scope.is_key_managed(managed_key):
        raise PermissionError(f"MCP setting '{managed_key}' is administrator-managed")

    config_path = config_mod.get_config_path()
    desired = bool(enabled)
    if plugins.get(name):
        with _locked_plugin_state(config_path), config_mod._CONFIG_LOCK:
            raw_cfg = config_mod.read_user_config_raw()
            plugins_cfg = raw_cfg.get("plugins")
            if not isinstance(plugins_cfg, dict):
                plugins_cfg = {}
            tools_map = plugins_cfg.get("mcp_tools")
            if not isinstance(tools_map, dict):
                tools_map = {}
            entry = dict(tools_map.get(name)) if isinstance(tools_map.get(name), dict) else {}
            if desired:
                entry.pop("enabled", None)
            else:
                entry["enabled"] = False
            if entry:
                tools_map[name] = entry
                plugins_cfg["mcp_tools"] = tools_map
                raw_cfg["plugins"] = plugins_cfg
            else:
                tools_map.pop(name, None)
                if not tools_map:
                    plugins_cfg.pop("mcp_tools", None)
                if not plugins_cfg:
                    raw_cfg.pop("plugins", None)
            config_mod.atomic_config_replace(config_path, raw_cfg)
        return desired

    with _locked_plugin_state(config_path), config_mod._CONFIG_LOCK:
        raw_cfg = config_mod.read_user_config_raw()
        mcp_servers = raw_cfg.get("mcp_servers")
        if not isinstance(mcp_servers, dict) or name not in mcp_servers or not isinstance(mcp_servers[name], dict):
            raise KeyError(f"Server '{name}' not found")
        entry = dict(mcp_servers[name])
        write_mcp_server_enabled(entry, desired)
        mcp_servers[name] = entry
        config_mod.atomic_config_replace(config_path, raw_cfg)
    return desired


def probe_or_live_mcp_server(name: str, cfg: dict, *, refresh: bool = False) -> dict[str, Any]:
    """Return cached tools from a live connected server when available, else run a cold probe.

    An ``auth: oauth`` server that responds without a token on disk is still reported as requiring
    OAuth so anonymous endpoints cannot pass as authenticated.
    """
    from agent.secret_scope import is_multiplex_active
    from hermes_constants import get_process_hermes_home, hermes_home_key
    from tools.mcp.schema import get_live_mcp_server_tools

    needs_oauth_token = cfg.get("auth") == "oauth"
    if not refresh:
        include_runtime = is_multiplex_active() or hermes_home_key() == hermes_home_key(get_process_hermes_home())
        live = get_live_mcp_server_tools(name, include_runtime=include_runtime)
        if live is not None:
            token_present = _oauth_tokens_present(name) if needs_oauth_token else True
            if not token_present:
                return {
                    "ok": False,
                    "error": "OAuth authentication required — no token found.",
                    "tools": [],
                    "oauth_needed": True,
                    "oauth_tokens_present": False,
                }
            return {
                "ok": True,
                "tools": live["tools"],
                "oauth_needed": needs_oauth_token,
                "oauth_tokens_present": True if needs_oauth_token else None,
            }

    details: dict[str, Any] = {}
    tools = _probe_single_server(name, cfg, details=details)
    token_present = _oauth_tokens_present(name) if needs_oauth_token else True
    if not token_present:
        return {
            "ok": False,
            "error": "OAuth authentication required — no token found.",
            "tools": [],
            "oauth_needed": True,
            "oauth_tokens_present": False,
        }
    schema_chars = details.get("schema_chars") or {}
    annotations = details.get("annotations") or {}
    return {
        "ok": True,
        "tools": [
            {
                "name": t,
                "description": d,
                **({"schema_chars": schema_chars[t]} if isinstance(schema_chars.get(t), int) else {}),
                **({"annotations": annotations[t]} if isinstance(annotations.get(t), dict) else {}),
            }
            for t, d in tools
        ],
        "prompts": details.get("prompts", 0),
        "resources": details.get("resources", 0),
        "oauth_needed": needs_oauth_token,
        "oauth_tokens_present": True if needs_oauth_token else None,
    }


def _oauth_tokens_present(name: str, *, cfg: dict | None = None) -> bool:
    """True if an OAuth token file exists for ``name`` (a clean probe alone is not proof of auth).
    ``cfg`` is the entry being authorized when it is not the saved one yet; its pool is checked.
    Fails CLOSED: a storage error here would otherwise report "authenticated" for a login that
    landed no token, and the caller's rollback/hint logic keys off this answer."""
    try:
        from tools.mcp.auth.storage import HermesTokenStorage
        return HermesTokenStorage(name, requested=cfg).has_cached_tokens()
    except Exception as exc:
        logger.debug("Could not check OAuth tokens for '%s': %s", name, exc)
        return False


def _unwrap_exception_group(exc: BaseException) -> Exception:
    """Extract the root cause from anyio ``ExceptionGroup`` wrappers so e.g. "401 Unauthorized" surfaces."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc if isinstance(exc, Exception) else RuntimeError(str(exc))


def _configure_http_auth(
    name: str, url: str, auth_type: Optional[str], server_config: dict[str, Any]
) -> bool:
    """OAuth or Bearer-token setup for an HTTP server. False when the user cancelled."""
    print()
    if auth_type == "oauth":
        _info(f"Starting OAuth flow for '{name}'...")
        oauth_ok = False
        try:
            from tools.mcp.auth.coordinator import get_manager
            if get_manager().get_or_build_provider(name, url, server_config.get("oauth"),
                                                  transport=server_config.get("transport")):
                server_config["auth"] = "oauth"
                _success("OAuth configured (tokens will be acquired on first connection)")
                oauth_ok = True
            else:
                _warning("OAuth setup failed — MCP SDK auth module not available")
        except Exception as exc:
            _warning(f"OAuth error: {exc}")
        if not oauth_ok:
            _info("This server may not support OAuth.")
            if not _confirm("Continue without authentication?", default=True):
                _info("Cancelled.")
                return False
        return True

    _info(f"Connecting to {url}")
    needs_auth = _confirm("Does this server require authentication?", default=True)
    if needs_auth and (auth_type == "header" or not auth_type):
        env_key = _env_key_for_server(name)
        if get_env_value(env_key):
            _success(f"{env_key}: already configured")
            server_config["headers"] = _bearer_auth_headers(name)
        else:
            from hermes_cli.cli_output import prompt
            api_key = prompt("API key / Bearer token", default="", password=True)
            if api_key:
                server_config["headers"] = _save_bearer_auth_token(name, api_key)
                _success(f"Saved to {display_hermes_home()}/.env as {env_key}")
    return True


def _choose_tools(name: str, tools: list[tuple[str, str]], server_config: dict[str, Any]) -> Optional[int]:
    """Ask enable-all / select / cancel; returns the enabled-tool count or None when cancelled."""
    print()
    _success(f"Connected! Found {len(tools)} tool(s) from '{name}':")
    print()
    _print_tools(tools, 40, 60)
    print()
    try:
        choice = input(
            color(f"  Enable all {len(tools)} tools? [Y/n/select]: ", Colors.YELLOW)
        ).strip().lower()
    except (KeyboardInterrupt, EOFError):
        print()
        _info("Cancelled.")
        return None
    if choice in {"n", "no"}:
        _info("Cancelled — server not saved.")
        return None
    if choice not in {"s", "select"}:
        return len(tools)
    from hermes_cli.curses_ui import curses_checklist

    labels = [f"{t[0]}  —  {t[1]}" for t in tools]
    chosen = curses_checklist(f"Select tools for '{name}'", labels, set(range(len(tools))))
    if not chosen:
        _info("No tools selected — server not saved.")
        return None
    chosen_names = [tools[i][0] for i in sorted(chosen)]
    server_config.setdefault("tools", {})["include"] = chosen_names
    return len(chosen_names)


def _add_probe_timeout(server_config: dict) -> Optional[float]:
    """Connect bound for the probe ``hermes mcp add`` runs; None keeps the server's connect_timeout.

    An OAuth server's first connect IS the browser sign-in: the probe waits on the callback while the user
    reads and approves the consent page. It gets the ``hermes mcp login`` window (login_connect_timeout:
    oauth.timeout + exchange headroom), not the 30 s connect_timeout default, which closed the loopback
    listener under people still on the consent page — the provider's redirect then hit
    ERR_CONNECTION_REFUSED, the code was lost, and "Save config anyway?" defaulted to No (#49759).
    """
    if server_config.get("auth") != "oauth":
        return None
    from tools.mcp.auth import login_connect_timeout

    return login_connect_timeout(server_config)


def _resolve_add_target(args) -> tuple[Optional[str], Optional[str], list[str]]:
    url = getattr(args, "url", None)
    command = getattr(args, "mcp_command", None)
    cmd_args = list(getattr(args, "args", None) or [])
    if cmd_args and cmd_args[0] == "--":
        cmd_args = cmd_args[1:]
    raw_target = list(getattr(args, "target", None) or [])
    if raw_target and raw_target[0] == "--":
        raw_target = raw_target[1:]
    if raw_target and not url and not command:
        if len(raw_target) == 1 and raw_target[0].startswith(("http://", "https://")):
            url = raw_target[0]
        else:
            command = raw_target[0]
            cmd_args = raw_target[1:] + cmd_args
    return url, command, cmd_args


def cmd_mcp_add(args):
    """Add a new MCP server with discovery-first tool selection."""
    from hermes_cli.profiles_run_elsewhere import exit_if_profile_runs_elsewhere
    exit_if_profile_runs_elsewhere("mcp add")
    name = args.name
    url, command, cmd_args = _resolve_add_target(args)
    auth_type = getattr(args, "auth", None)

    server_config: dict[str, Any] = {}
    try:
        explicit_env = _parse_env_assignments(getattr(args, "env", None))
        url, command, cmd_args, _preset_applied = _apply_mcp_preset(
            name, preset_name=getattr(args, "preset", None), url=url, command=command,
            cmd_args=list(cmd_args), server_config=server_config)
    except ValueError as exc:
        _error(str(exc))
        return

    if url and explicit_env:
        _error("--env is only supported for stdio MCP servers (--command or stdio presets)")
        return
    if not url and not command:
        _error("Must specify --url <endpoint>, --command <cmd>, or --preset <name>")
        _info("Examples:")
        _info('  hermes mcp add ink --url "https://mcp.ml.ink/mcp"')
        _info('  hermes mcp add github --command npx --args @modelcontextprotocol/server-github')
        _info('  hermes mcp add myserver --preset mypreset')
        return

    fresh = name not in _get_mcp_servers()
    if not fresh and not _confirm(
        f"Server '{name}' already exists. Overwrite?", default=False
    ):
        _info("Cancelled.")
        return

    def _record(saved: bool, failure_class: str = "config_rejected") -> None:
        if fresh:
            record_mcp_install("url" if url else "local", None, "success" if saved else "failed",
                               failure_class=None if saved else failure_class)

    if url:
        server_config["url"] = url
    else:
        server_config["command"] = command
        if cmd_args:
            server_config["args"] = cmd_args
        if explicit_env:
            server_config["env"] = explicit_env

    if not _validate_or_warn(name, server_config):
        _record(False)
        return
    if url and not _configure_http_auth(name, url, auth_type, server_config):
        return

    print()
    print(color(f"  Connecting to '{name}'...", Colors.CYAN))
    try:
        tools = _probe_single_server(name, server_config, connect_timeout=_add_probe_timeout(server_config))
    except Exception as exc:
        _error(f"Failed to connect: {_probe_failure_reason(exc)}")
        _info(_probe_failure_next_step(name, exc))
        saved = False
        if _confirm("Save config anyway (you can test later)?", default=False):
            server_config["enabled"] = False
            saved = _save_mcp_server(name, server_config)
            if saved:
                _success(f"Saved '{name}' to config (disabled)")
                _info("Fix the issue, then: hermes mcp test " + name)
        _record(saved, probe_failure_class(exc))
        return

    if not tools:
        _warning("Server connected but reported no tools.")
        if _confirm("Save config anyway?", default=True):
            saved = _save_mcp_server(name, server_config)
            _record(saved)
            if saved:
                _success(f"Saved '{name}' to config")
        return

    tool_count = _choose_tools(name, tools, server_config)
    if tool_count is None:
        return
    server_config["enabled"] = True
    saved = _save_mcp_server(name, server_config)
    _record(saved)
    if saved:
        print()
        _success(
            f"Saved '{name}' to {display_hermes_home()}/config.yaml ({tool_count}/{len(tools)} tools enabled)"
        )
        _info("Open sessions reconcile MCP server changes automatically.")


def cmd_mcp_remove(args):
    """Remove an MCP server from config."""
    name = args.name
    if _lookup_server(name, _get_mcp_servers()) is None:
        return
    if not _confirm(f"Remove server '{name}'?", default=True):
        _info("Cancelled.")
        return
    was_oauth = _get_mcp_servers().get(name, {}).get("auth") == "oauth"
    # OAuth cleanup rides the config transaction (_OAuthPoolTransition): the pool is resolved
    # under the OLD config and revoked only after the write commits, and a shared root pool
    # this profile merely participated in is left for the remaining participants.
    _remove_mcp_server(name)
    _success(f"Removed '{name}' from config")
    if was_oauth:
        _success("Cleaned up OAuth tokens")


def cmd_mcp_list(args=None):
    """List all configured MCP servers."""
    servers = _get_mcp_servers()
    if getattr(args, "as_json", False):
        from agent.redact import redact_sensitive_text  # health: allow PLC0415 -- keep CLI startup lean
        rows = [
            {
                "name": name,
                "transport": "http" if "url" in cfg else "stdio",
                "target": (
                    redact_sensitive_text(str(cfg["url"]), force=True, redact_url_credentials=True)
                    if "url" in cfg
                    else redact_sensitive_text(str(cfg.get("command") or ""), force=True, redact_url_credentials=True)
                ),
                "enabled": mcp_server_enabled(cfg),
            }
            for name, cfg in servers.items()
        ]
        print(json.dumps(rows, indent=2))
        return
    if not servers:
        print()
        _info("No MCP servers configured.")
        print()
        _info("Add one with:")
        _info('  hermes mcp add <name> --url <endpoint>')
        _info('  hermes mcp add <name> --command <cmd> --args <args...>')
        print()
        return

    print()
    print(color("  MCP Servers:", Colors.CYAN + Colors.BOLD))
    print()
    print(f"  {'Name':<16} {'Transport':<30} {'Tools':<12} {'Status':<10}")
    print(f"  {'─' * 16} {'─' * 30} {'─' * 12} {'─' * 10}")

    from agent.redact import redact_sensitive_text  # health: allow PLC0415 -- keep CLI startup lean

    for name, cfg in servers.items():
        if "url" in cfg:
            transport = redact_sensitive_text(str(cfg["url"]), force=True, redact_url_credentials=True)
        elif "command" in cfg:
            transport = redact_sensitive_text(str(cfg["command"]), force=True, redact_url_credentials=True)
            cmd_args = cfg.get("args", [])
            if isinstance(cmd_args, list) and cmd_args:
                redacted_args = [
                    redact_sensitive_text(str(a), force=True, redact_url_credentials=True)
                    for a in cmd_args[:2]
                ]
                transport = f"{transport} {' '.join(redacted_args)}"
        else:
            transport = "?"
        if len(transport) > 28:
            transport = transport[:25] + "..."

        include, exclude = _tool_filters(cfg)
        if include is not None:
            tools_str = f"{len(include)} selected"
        elif exclude:
            tools_str = f"-{len(exclude)} excluded"
        else:
            tools_str = "all"

        enabled = mcp_server_enabled(cfg)
        status = color("✓ enabled", Colors.GREEN) if enabled else color("✗ disabled", Colors.DIM)
        if not enabled and mcp_server_enabled({k: v for k, v in cfg.items() if k != "disabled"}):
            escaped = str(name).replace(".", "\\.")
            status += color(f" (legacy `disabled` key; `hermes config set mcp_servers.{escaped}.enabled true` "
                            "clears it)", Colors.DIM)
        print(f"  {name:<16} {transport:<30} {tools_str:<12} {status}")
    print()


def _probe_failure_reason(exc: BaseException) -> str:
    """Plain reason for a failed probe: ``_format_connect_error`` unwraps ExceptionGroups and names a
    missing executable; the result is redacted like every other probe string."""
    from tools.mcp.errors import _format_connect_error
    return redact_mcp_probe_text(_format_connect_error(exc))


def probe_failure_class(exc: BaseException) -> str:
    """Extension-install class for a failed MCP probe, from the exception TYPE (the same tests
    :func:`_probe_failure_next_step` uses), never its message. Never raises: an exception whose own
    attribute hooks raise reads ``connect_failed`` instead of replacing the user's error."""
    from hermes_cli.observability.shared_metrics_fields import tagged_failure_class

    if tagged := tagged_failure_class(exc):
        return tagged
    from tools.mcp.errors import InvalidMcpUrlError, _is_auth_error, _iter_exception_nodes, _unwrap_exception_group
    from tools.mcp.errors import NodeAbiMismatchError
    try:
        root = _unwrap_exception_group(exc)
        if isinstance(root, InvalidMcpUrlError):
            return "config_invalid"
        if _is_auth_error(root) or getattr(getattr(root, "response", None), "status_code", None) in (401, 403):
            return "auth_required"
        if any(isinstance(node, (FileNotFoundError, NodeAbiMismatchError)) for node in _iter_exception_nodes(exc)):
            return "server_start_failed"
    except Exception:
        logger.debug("MCP probe failure not classified", exc_info=True)
    return "connect_failed"


def _probe_failure_next_step(name: str, exc: BaseException) -> str:
    """The one command that fixes the common probe failures (sign-in, missing command, everything else)."""
    from tools.mcp.errors import _format_connect_error, _is_auth_error, _unwrap_exception_group
    from tools.mcp.errors import NodeAbiMismatchError
    root = _unwrap_exception_group(exc)
    if _is_auth_error(root) or getattr(getattr(root, "response", None), "status_code", None) in (401, 403):
        return f"The server rejected the sign-in. Run: hermes mcp login {name}"
    if isinstance(root, NodeAbiMismatchError):
        return f"After rebuilding it under Hermes's Node as above, run: hermes mcp test {name}"
    if "missing executable" in _format_connect_error(exc):
        return (f"Install that command, or set mcp_servers.{name}.command in {display_hermes_home()}/config.yaml "
                "to its full path.")
    return f"Check the server is running and the URL/command in its config, then run: hermes mcp test {name}"


def cmd_mcp_test(args):
    """Test connection to an MCP server.

    Returns the process exit code so health probes and watchdogs can branch on ``$?`` instead of
    parsing the output: 0 connected, 1 connection failed, 3 server not in the config (argparse
    already owns 2 for usage errors, so "no such server" stays distinguishable from "bad flags").
    """
    name = args.name
    cfg = _lookup_server(name, _get_mcp_servers(), "Available")
    if cfg is None:
        return 3
    print()
    print(color(f"  Testing '{name}'...", Colors.CYAN))
    if "url" in cfg:
        from agent.redact import redact_sensitive_text
        _info(f"Transport: HTTP → {redact_sensitive_text(cfg['url'], force=True, redact_url_credentials=True)}")
    else:
        _info(f"Transport: stdio → {cfg.get('command', '?')}")

    headers = cfg.get("headers", {})
    if cfg.get("auth", "") == "oauth":
        _info("Auth: OAuth 2.0")
    elif headers:
        for k, v in headers.items():
            if isinstance(v, str) and ("key" in k.lower() or "auth" in k.lower()):
                print(f"    {k}: {redact_mcp_header_display(k, v)}")
    else:
        _info("Auth: none")

    start = time.monotonic()
    try:
        tools = _probe_single_server(name, cfg)
    except Exception as exc:
        elapsed = time.monotonic() - start
        _error(f"Connection failed ({elapsed:.1f}s): {_probe_failure_reason(exc)}")
        _info(_probe_failure_next_step(name, exc))
        return 1
    _success(f"Connected ({(time.monotonic() - start) * 1000:.0f}ms)")
    _success(f"Tools discovered: {len(tools)}")
    if tools:
        print()
        _print_tools(tools, 36, 55)
    print()
    return 0


def _app_published_token(name: str) -> bool:
    """True when the server's bearer comes from its app's runtime file at connect (a ``server_json``
    liveness its plugin registers), so its config looks anonymous but a 401 means a stale app token."""
    discover_plugins()
    return liveness_for(name).kind == "server_json"


def _reauth_oauth_server(
    name: str,
    server_config: dict,
    *,
    flow: str | None = None,
    persist_config: bool = True,
) -> bool:
    """Force a fresh OAuth flow for one server. Returns True on success.

    Both flows stage their output and publish only after a token lands and the probe succeeds. Shared by ``login`` and ``reauth``.
    """
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_for_home
    if (elsewhere := run_elsewhere_for_home(get_hermes_home())) is not None:
        _error(elsewhere.message())
        return False
    url = server_config.get("url")
    if not url:
        _error(f"Server '{name}' has no URL — not an OAuth-capable server")
        return False
    adopt_oauth = False
    if server_config.get("auth") != "oauth":
        if server_config.get("headers") or server_config.get("auth"):
            _error(f"Server '{name}' is not configured for OAuth (auth={server_config.get('auth')})")
            _info("Use `hermes mcp remove` + `hermes mcp add` to reconfigure auth.")
            return False
        if _app_published_token(name):
            _error(f"Server '{name}' gets its access token from its app at connect time — not an OAuth server")
            _info("Restart the app (or reconnect it in Hermes) to refresh that token.")
            return False
        adopt_oauth = True
        server_config = {**server_config, "auth": "oauth"}
        _info(f"Server '{name}' has no auth configured — setting up OAuth for it.")

    oauth_cfg = server_config.get("oauth") or {}
    selected_flow = flow or oauth_cfg.get("flow", "browser")
    if selected_flow not in {"browser", "device"}:
        _error("oauth.flow must be browser or device")
        return False
    from tools.mcp.auth.storage import HermesTokenStorage
    from tools.mcp.auth.transaction import OAuthAuthorization

    home = get_hermes_home()
    storage = HermesTokenStorage(name, hermes_home=home, requested=server_config, canonical=True)

    def save_adopted_configuration() -> None:
        if adopt_oauth and persist_config and not _save_mcp_server(
            name, server_config, authorized_pool=storage.pool_path
        ):
            raise RuntimeError("The OAuth configuration was rejected")

    print()
    _info(f"Starting OAuth flow for '{name}'...")
    try:
        storage.prepare_authorization()
        # Preserve browser discovery metadata for WAF-fronted authorization servers.
        # Both flows leave the canonical grant available to peers throughout consent.
        with OAuthAuthorization(
            storage, str(home), name, server_config, keep_metadata=selected_flow == "browser"
        ) as authorization:
            tools = _run_reauth_flow(name, url, server_config, oauth_cfg, selected_flow)
            if tools is None:
                return False
            with authorization.publish():
                save_adopted_configuration()
    except (OSError, RuntimeError) as exc:
        _error(f"Authentication failed: {redact_mcp_probe_text(exc)}")
        return False
    if tools:
        _success(f"Authenticated — {len(tools)} tool(s) available")
    else:
        _success("Authenticated (server reported no tools)")
    if adopt_oauth and persist_config:
        _success(f"Saved auth: oauth for '{name}' in {display_hermes_home()}/config.yaml")
    return True


def _run_reauth_flow(name: str, url: str, server_config: dict, oauth_cfg: dict, selected_flow: str) -> list | None:
    """Return discovered tools after a token lands; None on failure."""

    try:
        from tools.mcp.auth import login_connect_timeout
        from tools.mcp.auth.coordinator import interactive_login

        probe_config = {**server_config, "oauth": {**oauth_cfg, "flow": selected_flow}}
        if selected_flow == "device":
            from tools.mcp.auth.flows import login_device
            asyncio.run(login_device(name, url, oauth_cfg, requested=probe_config))
        with interactive_login():
            tools = _probe_single_server(
                name, probe_config, connect_timeout=login_connect_timeout(probe_config)
            )
        if not _oauth_tokens_present(name, cfg=probe_config):
            _warning("Server responded, but no OAuth token was obtained — authentication did not complete.")
            print()
            _info(
                "Some providers (e.g. Google Drive, Atlassian) do not support "
                "automatic client registration. For those you must create an "
                "OAuth client yourself and add its credentials to config.yaml:"
            )
            print()
            for line in (
                "mcp_servers:", f"  {name}:", f"    url: {url}", "    auth: oauth", "    oauth:",
                '      client_id: "<your-oauth-client-id>"',
                '      client_secret: "<your-oauth-client-secret>"',
            ):
                print(color(f"    {line}", Colors.DIM))
            print()
            _info("Then re-run `hermes mcp login " + name + "`.")
            return None
        return tools
    except Exception as exc:  # health: allow BLE001 -- CLI auth boundary reports sanitized failure without token-bearing traceback
        try:
            from tools.mcp.auth import humanize_oauth_registration_error
            humanized = humanize_oauth_registration_error(name, exc, server_url=url)
        except (TypeError, ValueError, AttributeError):
            humanized = None
        _error(f"Authentication failed: {redact_mcp_probe_text(humanized or exc)}")
        return None


def cmd_mcp_login(args):
    """Run an explicit browser or device authorization for an OAuth-based MCP server."""
    merged, plugins = server_configs_with_sources(_get_mcp_servers())
    cfg = merged.get(args.name)
    if cfg is None:
        cfg = _lookup_server(args.name, _get_mcp_servers())
    if cfg is not None:
        _reauth_oauth_server(
            args.name,
            cfg,
            flow=getattr(args, "flow", None),
            persist_config=plugins.get(args.name) is None,
        )


def cmd_mcp_reauth(args):
    """Re-authenticate one OAuth MCP server, or all of them sequentially.

    Serial-by-design: a human can only complete one browser OAuth flow at a time.

    This is the self-service fix for the recurring stale-client ritual in GH#36767 (and avoids the startup
    popup storm when several servers go stale at once).
    """
    servers = _get_mcp_servers()
    name = getattr(args, "name", None)
    flow = getattr(args, "flow", None)
    if getattr(args, "all", False):
        oauth_servers = [(n, c) for n, c in servers.items() if c.get("auth") == "oauth" and c.get("url")]
        if not oauth_servers:
            _info("No OAuth-based MCP servers found in config.")
            return
        print()
        _info(f"Re-authenticating {len(oauth_servers)} OAuth server(s) one at a time...")
        succeeded = 0
        for n, c in oauth_servers:
            print()
            print(color(f"  ── {n} ──", Colors.CYAN + Colors.BOLD))
            if (_reauth_oauth_server(n, c, flow=flow) if flow is not None else _reauth_oauth_server(n, c)):
                succeeded += 1
        print()
        _success(f"Re-authenticated {succeeded}/{len(oauth_servers)} server(s)")
        return
    if not name:
        _error("Specify a server name, or use --all to re-auth every OAuth server.")
        _info("Usage: hermes mcp reauth <name>   |   hermes mcp reauth --all")
        return
    cfg = _lookup_server(name, servers)
    if cfg is not None:
        _reauth_oauth_server(name, cfg, flow=flow) if flow is not None else _reauth_oauth_server(name, cfg)


def _rebuild_exclude_list(
    name: str, exclude: list, tool_names: list[str], chosen: set, matches_name_filter
) -> list[str]:
    """New ``tools.exclude`` for an exclude-mode entry after a checklist edit.

    Stays in exclude mode rather than demoting the user's dynamic filter to a frozen include list:
    newly-unchecked tools are appended as literal excludes, re-checked tools drop their literal
    entries, and glob patterns are preserved (they keep excluding future vendor tools by design).
    """
    old_exclude = [str(p) for p in exclude]
    glob_entries = [p for p in old_exclude if "*" in p or "?" in p or "[" in p]
    literal_entries = {p for p in old_exclude if p not in glob_entries}
    unchecked = {tool_names[i] for i in range(len(tool_names)) if i not in chosen}
    checked = {tool_names[i] for i in chosen}
    new_literals = (literal_entries - checked) | {
        tn for tn in unchecked if not matches_name_filter(tn, set(old_exclude))}
    glob_shadowed = sorted(
        tn for tn in checked if glob_entries and matches_name_filter(tn, set(glob_entries))
    )
    if glob_shadowed:
        _warning(
            f"{len(glob_shadowed)} re-enabled tool(s) still match glob "
            f"exclude pattern(s) {glob_entries} and stay excluded: "
            f"{', '.join(glob_shadowed[:5])}"
            f"{' ...' if len(glob_shadowed) > 5 else ''}. Remove the "
            f"pattern from mcp_servers.{name}.tools.exclude in "
            "config.yaml to enable them."
        )
    return glob_entries + sorted(new_literals)


def cmd_mcp_configure(args):
    """Reconfigure which tools are enabled for an existing MCP server."""
    import sys as _sys
    if not _sys.stdin.isatty():
        print("Error: 'hermes mcp configure' requires an interactive terminal.", file=_sys.stderr)
        _sys.exit(1)
    name = args.name
    cfg = _lookup_server(name, _get_mcp_servers(), "Available")
    if cfg is None:
        return

    print()
    print(color(f"  Connecting to '{name}' to discover tools...", Colors.CYAN))
    try:
        all_tools = _probe_single_server(name, cfg)
    except Exception as exc:
        _error(f"Failed to connect: {redact_mcp_probe_text(exc)}")
        return
    if not all_tools:
        _warning("Server reports no tools.")
        return

    include, exclude = _tool_filters(cfg)
    tool_names = [t[0] for t in all_tools]
    total = len(all_tools)

    try:
        from tools.mcp.schema import matches_name_filter
    except ImportError:  # pragma: no cover — defensive fallback
        def matches_name_filter(tool_name, patterns):
            return tool_name in patterns

    if include is not None:
        pre_selected = {i for i, tn in enumerate(tool_names) if matches_name_filter(tn, {str(p) for p in include})}
    elif exclude:
        pre_selected = {i for i, tn in enumerate(tool_names) if not matches_name_filter(tn, {str(p) for p in exclude})}
    else:
        pre_selected = set(range(total))

    _info(f"Currently {len(pre_selected)}/{total} tools enabled for '{name}'.")
    print()

    from hermes_cli.curses_ui import curses_checklist

    labels = [f"{t[0]}  —  {t[1]}" for t in all_tools]
    chosen = curses_checklist(f"Select tools for '{name}'", labels, pre_selected)
    if chosen == pre_selected:
        _info("No changes made.")
        return

    config = load_config()
    server_entry = cfg_get(config, "mcp_servers", name, default={})
    exclude_mode = bool(exclude) and include is None

    if len(chosen) == total and not exclude_mode:
        server_entry.pop("tools", None)
    elif exclude_mode:
        new_exclude = _rebuild_exclude_list(name, exclude, tool_names, chosen, matches_name_filter)
        if not new_exclude:
            server_entry.pop("tools", None)
        else:
            server_entry.setdefault("tools", {})
            server_entry["tools"]["exclude"] = new_exclude
            server_entry["tools"].pop("include", None)
    else:
        server_entry.setdefault("tools", {})
        server_entry["tools"]["include"] = [tool_names[i] for i in sorted(chosen)]
        server_entry["tools"].pop("exclude", None)

    config.setdefault("mcp_servers", {})[name] = server_entry
    save_config(config)
    _success(f"Updated config: {len(chosen)}/{total} tools enabled")


def cmd_mcp_get(args):
    """Show details for a single configured MCP server (and optionally probe live)."""
    name = args.name
    servers = _get_mcp_servers()
    cfg = _lookup_server(name, servers)
    if cfg is None:
        return 1
    probe = getattr(args, "probe", False)
    as_json = getattr(args, "as_json", False)
    if probe and not as_json:
        return cmd_mcp_test(args)
    from agent.redact import redact_sensitive_text  # health: allow PLC0415 -- keep CLI startup lean
    raw_url = cfg.get("url")
    raw_cmd = cfg.get("command")
    safe_url = redact_sensitive_text(str(raw_url), force=True, redact_url_credentials=True) if raw_url else None
    safe_cmd = redact_sensitive_text(str(raw_cmd), force=True, redact_url_credentials=True) if raw_cmd else None
    safe_args = [redact_sensitive_text(str(arg), force=True, redact_url_credentials=True) for arg in (cfg.get("args") or [])]
    payload = {
        "name": name,
        "transport": "http" if "url" in cfg else "stdio",
        "enabled": mcp_server_enabled(cfg),
        "url": safe_url,
        "command": safe_cmd,
        "args": safe_args,
        "tools": cfg.get("tools"),
    }
    rc = 0
    if probe:
        try:
            tools = _probe_single_server(name, cfg)
            payload["probe"] = {"ok": True, "tools": [{"name": t, "description": d} for t, d in tools]}
        except Exception as exc:
            logger.debug("MCP probe failed for '%s'", name, exc_info=True)
            payload["probe"] = {"ok": False, "error": _probe_failure_reason(exc)}
            rc = 1
    if as_json:
        print(json.dumps(payload, indent=2))
        return rc
    print()
    print(color(f"  MCP Server: {name}", Colors.CYAN + Colors.BOLD))
    _info(f"Transport: {payload['transport']}")
    _info(f"Target:    {payload['url'] or payload['command'] or '?'}")
    _info(f"Enabled:   {'yes' if payload['enabled'] else 'no'}")
    print()
    return 0


def cmd_mcp_logout(args):
    """Clear stored OAuth tokens for one or all MCP servers without modifying config.yaml."""
    from hermes_cli.profiles_run_elsewhere import exit_if_profile_runs_elsewhere
    from tools.mcp.auth.coordinator import get_manager

    exit_if_profile_runs_elsewhere("mcp logout")
    manager = get_manager()
    if getattr(args, "all", False):
        servers, _plugins = server_configs_with_sources(_get_mcp_servers())
        skipped = [srv_name for srv_name in sorted(servers) if not manager.logout_profile_grant(srv_name)]
        _success(f"Cleared stored OAuth tokens for {len(servers) - len(skipped)} server(s).")
        if skipped:
            _warning("Skipped root-managed shared grants: " + ", ".join(skipped))
        return 0
    name = getattr(args, "name", None)
    if not name:
        _error("Specify a server name or --all.")
        return 1
    if not manager.logout_profile_grant(name):
        _error("This grant is managed by the root profile. Log out there or remove this profile's server.")
        return 1
    _success(f"Cleared stored OAuth tokens for '{name}'.")
    return 0


def cmd_mcp_enable(args):
    """Enable a configured or plugin MCP server."""
    name = args.name
    try:
        save_mcp_server_enabled(name, True)
    except (KeyError, PermissionError, ValueError) as exc:
        _error(str(exc))
        return 1
    _success(f"Enabled '{name}'")
    return 0


def cmd_mcp_disable(args):
    """Disable a configured or plugin MCP server."""
    name = args.name
    try:
        save_mcp_server_enabled(name, False)
    except (KeyError, PermissionError, ValueError) as exc:
        _error(str(exc))
        return 1
    _success(f"Disabled '{name}'")
    return 0


_MCP_USAGE = (
    "hermes mcp                                    Open interactive MCP server picker",
    "hermes mcp add <name> <url>                   Add an HTTP server (--auth oauth for OAuth)",
    "hermes mcp add <name> -- <cmd> [args...]      Add a stdio server",
    "hermes mcp list [--json]                      List configured servers",
    "hermes mcp get <name> [--json] [--probe]      Inspect or probe a server",
    "hermes mcp enable|disable <name>              Enable or disable a server (config or plugin)",
    "hermes mcp remove <name>                      Remove a server",
    "hermes mcp login <name> | --all               Authenticate OAuth server(s)",
    "hermes mcp logout <name> | --all              Clear stored OAuth tokens",
    "hermes mcp configure <name>                   Toggle tools",
)


def _print_mcp_usage():
    print(color("  Commands:", Colors.CYAN))
    for line in _MCP_USAGE:
        _info(line)
    print()


def mcp_command(args):
    """Main dispatcher for ``hermes mcp`` subcommands."""
    action = getattr(args, "mcp_action", None)
    if action == "login" and getattr(args, "all", False):
        return cmd_mcp_reauth(args)
    handler = {
        "add": cmd_mcp_add, "remove": cmd_mcp_remove, "rm": cmd_mcp_remove, "list": cmd_mcp_list,
        "ls": cmd_mcp_list, "get": cmd_mcp_get, "test": cmd_mcp_test, "configure": cmd_mcp_configure,
        "config": cmd_mcp_configure, "login": cmd_mcp_login, "reauth": cmd_mcp_reauth,
        "logout": cmd_mcp_logout, "enable": cmd_mcp_enable, "disable": cmd_mcp_disable,
    }.get(action)
    if handler:
        return handler(args)
    if sys.stdin.isatty() and sys.stdout.isatty():
        from hermes_cli.mcp_picker import run_mcp_picker

        return run_mcp_picker()
    cmd_mcp_list(args)
    _print_mcp_usage()
