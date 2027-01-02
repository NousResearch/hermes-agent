"""MCP Server Management CLI — ``hermes mcp`` subcommand."""

import asyncio
import contextlib
import json
import logging
import os
import re
import shlex
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

from agent.i18n import t
from agent.redaction.cut import hidden_tail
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
from tools.mcp.transport import _ENV_VAR_PATTERN, _require_rendered_remote
from tools.mcp.config_values import configured_headers
from tools.mcp.models import _env_ref_name, mcp_server_enabled
from tools.mcp.errors import NodeAbiMismatchError, liveness_for
from hermes_cli.plugins import discover_plugins
from utils.text import strip_ansi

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
    # A quoted mapping key is unambiguously a header name, so it also takes any credential-shaped
    # custom name (``X-Acme-API-Key``) that ``mcp add --header`` stores in ``.env``.
    mapped = rf"(?:{header}|[\w-]*(?:{_CREDENTIAL_NAME_HINT})[\w-]*)"
    mapping = re.compile(
        rf"""(['\"])({mapped})\1(\s*:\s*)(['\"])((?:\\.|(?!\4).)*)\4""",
        re.IGNORECASE,
    )
    unquoted_mapping = re.compile(
        rf"""(['\"])({mapped})\1(\s*:\s*)(?!['\"])([^\s,}}\]]+)""",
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


_SERVER_WROTE = "\nThe server wrote:\n"  # what follows is the server's text, never the reason of the failure


def _configured_secrets(config: Mapping[str, Any]) -> tuple[str, ...]:
    """Every form in which a server may print a secret of its own config: a secret-named ``env`` value or
    argument, and whatever a ``${VAR}`` stood for. Plain words, host names and paths stay readable."""
    from agent.redact_secret_sources import MIN_KNOWN_SECRET_CHARS, _Applied, _exact_forms
    from tools.connectors.mcp_launch import _is_secret_name, _mask_arg
    from tools.mcp.transport import _CONTEXT_VAR_RESOLVERS, _interpolate_env_vars

    env, args = config.get("env") or {}, config.get("args") or []
    env, args = env if isinstance(env, Mapping) else {}, args if isinstance(args, list) else []
    found = [(name, value) for name, value in env.items() if _is_secret_name(str(name)) or str(name).lower().endswith("key")]
    flag = ""
    for arg in map(str, args):
        shown, value_follows = _mask_arg(arg)
        if flag or shown != arg:
            found.append((flag or arg, arg if flag else arg[len(shown) - len("***"):]))
        flag = arg if value_follows else ""
    for value in (*env.values(), *args):
        found += [(ref, _interpolate_env_vars(f"${{{ref}}}")) for ref in _ENV_VAR_PATTERN.findall(getattr(value, "template", ""))
                  if ref.strip() not in _CONTEXT_VAR_RESOLVERS]
    named = {f"{i}_{name}_SECRET": str(value) for i, (name, value) in enumerate(found) if not os.path.isabs(str(value))}
    named.update((str(name), str(value)) for name, value in env.items())  # the shared check also knows MYSQL_PWD, SSHPASS
    return _exact_forms(_Applied(named, MIN_KNOWN_SECRET_CHARS))


def _server_output(server: Any, config: Mapping[str, Any]) -> str:
    """The last lines a stdio server's own process printed, masked like every probe string; ``""`` for none."""
    secrets = _configured_secrets(config)

    def mask(text: str) -> str:
        for secret in secrets:
            text = text.replace(secret, "***")
        return redact_mcp_probe_text(text)

    text = strip_ansi(server.stderr_tail()).strip()
    lines = [line for line in hidden_tail(text, 2000, mask).splitlines() if line.strip()]
    return "\n".join(f"  {line}" for line in lines[-8:])


def _redact_probe_exception(exc: BaseException, server_output: str = "") -> Exception:
    """Return a raise-able exception whose ``str()`` is safe to print. *server_output* (already masked) says
    why a stdio server died or hung, which the bare transport error does not."""
    root = _unwrap_exception_group(exc)
    safe = redact_mcp_probe_text(root)
    if server_output and not isinstance(root, NodeAbiMismatchError):  # that one already explains the output
        safe += f"{_SERVER_WROTE}{server_output}"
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


def _print_text_findings(findings: dict[str, list[str]]) -> None:
    """Name each tool whose description or parameter text matched the phrase scan. A match
    blocks nothing: it is a reason to read the text, and harmless tools match too."""
    for tool_name, reasons in sorted(findings.items()):
        # The server chose the name: repr keeps control characters in it from reaching the terminal.
        _warning(f"Tool {tool_name!r}: its description or parameter text looks like instructions to the model "
                 f"({'; '.join(reasons)}). This does not block the tool; read the text before you rely on this server.")


def _get_mcp_servers(config: Optional[dict] = None) -> dict[str, dict]:
    """Return the ``mcp_servers`` dict from config, or empty dict."""
    if config is None:
        config = load_config()
    servers = config.get("mcp_servers")
    return servers if servers and isinstance(servers, dict) else {}


def record_mcp_install(source: str, name: Optional[str], outcome: str, *, failure_class: Optional[str] = None,
                       error: Optional[BaseException] = None, origin: str = "user") -> None:
    """One shared-metrics extension install for an MCP server added by hand (``name`` is None: custom).
    A failed one names its ``failure_class`` or passes the raised ``error`` (classified by its type).
    ``origin`` is who asked: the CLI/dashboard/TUI add forms are a user's; the agent's connectors
    tool passes ``agent``."""
    from hermes_cli.observability.shared_metrics_events import record_extension_install

    record_extension_install(kind="mcp_server", source=source, name=name, outcome=outcome,
                             failure_class=failure_class, error=error, origin=origin)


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


def _save_mcp_server(name: str, server_config: dict) -> bool:
    """Add or update a server entry in config.yaml.

    Returns False when a high-signal exfiltration-shaped stdio command is rejected (shell+egress
    payloads are blocked rather than whitelisting command families).
    """
    if not _validate_or_warn(name, server_config):
        return False
    config = load_config()
    config.setdefault("mcp_servers", {})[name] = server_config
    save_config(config)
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
    """Remove a server from config.yaml.  Returns True if it existed."""
    config = load_config()
    servers = config.get("mcp_servers") or {}
    if name not in servers:
        return False
    del servers[name]
    if not servers:
        config.pop("mcp_servers", None)
    save_config(config)
    return True


def changed_mcp_servers(servers: dict[str, dict]) -> dict[str, dict]:
    """The entries of *servers* that differ from what config.yaml already holds."""
    saved = _get_mcp_servers()
    return {name: cfg for name, cfg in servers.items() if name not in saved or saved[name] != cfg}


def _replace_mcp_servers(servers: dict[str, dict]) -> tuple[bool, list[str]]:
    """Replace the WHOLE ``mcp_servers`` map in config.yaml.

    Every new or changed entry is validated up front; any suspicious one rejects the whole save
    (``(False, issues)``) so a bad paste can't be partially applied. An entry saved as it already is
    must not block a change to another. An empty map removes the key entirely.
    """
    issues: list[str] = []
    for name, cfg in changed_mcp_servers(servers).items():
        if not isinstance(cfg, dict):
            issues.append(f"Server '{name}': expected an object")
            continue
        issues.extend(validate_mcp_server_entry(name, cfg))
    if issues:
        return False, issues
    config = load_config()
    if servers:
        config["mcp_servers"] = dict(servers)
    else:
        config.pop("mcp_servers", None)
    save_config(config)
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


_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")


def _parse_header_assignments(raw_headers: Optional[list[str]]) -> dict[str, str]:
    """Parse repeated ``--header "Name: value"`` strings into a header dict.

    ``hermes mcp add --auth header`` only knows ``Authorization: Bearer <token>``; servers that want
    another header name (``X-Workspace-slug``, ``X-API-Key``) or several headers need this. (#30320)
    """
    parsed: dict[str, str] = {}
    seen: set[str] = set()
    for item in raw_headers or []:
        text = str(item or "").strip()
        if not text:
            continue
        if ":" not in text:
            raise ValueError(f"Invalid --header value '{text}' (expected 'Name: value')")
        header, value = text.split(":", 1)
        header, value = header.strip(), value.strip()
        if not _HEADER_NAME_RE.match(header):
            raise ValueError(f"Invalid --header name '{header}'")
        if not value:
            raise ValueError(f"Invalid --header value for '{header}' (empty value)")
        if "\r" in value or "\n" in value:
            raise ValueError(f"Invalid --header value for '{header}' (line break)")
        if header.lower() in seen:
            raise ValueError(f"Duplicate --header '{header}'")
        seen.add(header.lower())
        parsed[header] = value
    return parsed


def _has_authorization_header(headers: Mapping[str, Any]) -> bool:
    return any(str(key).lower() == "authorization" for key in headers)


# ``auth`` only as a whole name segment, so ``X-Auth`` matches but ``X-Author`` / ``X-Authenticated-User`` do not.
_CREDENTIAL_NAME_HINT = r"api[-_]?key|token|secret|passw(?:or)?d|credential|authorization|(?<![A-Za-z])auth(?![A-Za-z])"
_CREDENTIAL_NAME_HINT_RE = re.compile(_CREDENTIAL_NAME_HINT, re.IGNORECASE)


def _is_credential_header(header: str) -> bool:
    """Credential-shaped header name: the known secret headers, Cookie, or any name that says so
    (``X-Acme-API-Key``, ``X-Session-Token``)."""
    return bool(
        re.fullmatch(rf"(?:{_credential_header_names()}|Cookie)", header, re.IGNORECASE)
        or _CREDENTIAL_NAME_HINT_RE.search(header)
    )


def _store_header_secrets(name: str, headers: dict[str, str]) -> dict[str, str]:
    """Header dict for config.yaml: a credential header's literal value moves to ``.env``.

    Credential-shaped headers (Authorization, API-key style, Cookie) keep only a ``${MCP_<NAME>_<HEADER>}``
    reference in ``config.yaml``, like the bearer flow; a value that is already only ``${VAR}``
    references and every non-credential header (``X-Workspace-slug``) is stored as given.
    """
    prefix = _env_key_for_server(name)[: -len("_API_KEY")]
    out: dict[str, str] = {}
    for header, value in headers.items():
        if not _is_credential_header(header) or _header_value_is_only_env_refs(value):
            out[header] = value
            continue
        env_key = f"{prefix}_{re.sub(r'[^A-Za-z0-9_]', '_', header.upper()).strip('_')}"
        save_env_value(env_key, value)
        out[header] = f"${{{env_key}}}"
    return out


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


PROBE_GRACE_SECONDS = 10


def probe_connect_timeout(config: dict) -> float:
    try:
        return max(1.0, float(config.get("connect_timeout", 30)))
    except (TypeError, ValueError):
        return 30.0


def _probe_single_server(
    name: str, config: dict, connect_timeout: Optional[float] = None, *, details: Optional[dict] = None,
    inventory: bool = True, dropped_out: Optional[dict] = None, findings_out: Optional[dict] = None,
) -> list[tuple[str, str]]:
    """Temporarily connect to one MCP server, list its tools, disconnect.

    Returns ``(tool_name, description)`` tuples; raises on connection failure. ``details`` is an
    out-param filled with ``initialized`` and, with ``inventory``, ``schema_chars``/``prompts``/``resources``
    so the return shape stays stable; ``dropped_out`` gets the tools the listing guard skipped and
    ``findings_out`` what the phrase scan matched in each tool's text (tool name -> reasons).
    """
    from hermes_cli.profiles_run_elsewhere import require_home_runs_here
    require_home_runs_here()
    issues = validate_mcp_server_entry(name, config)
    if issues:
        rejected = ValueError("; ".join(issues))
        rejected.failure_class = "config_rejected"
        raise rejected

    from tools.mcp.runtime import _run_on_mcp_loop, borrowed_mcp_loop
    from tools.mcp.manager import _connect_server
    from tools.mcp.models import _parse_boolish

    config = _resolve_mcp_server_config(config)
    if connect_timeout is None:
        connect_timeout = probe_connect_timeout(config)
    config["connect_timeout"] = connect_timeout

    tools_found: list[tuple[str, str]] = []
    claimed: list[Any] = []

    async def _probe():
        from tools.mcp.runtime import capture_connected_servers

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
            if dropped_out is not None:
                dropped_out.update(server._dropped_tools)
            if findings_out is not None:
                from tools.mcp.handlers import _schema_text_findings  # health: allow PLC0415 -- loads the MCP SDK
                from tools.mcp.schema import _convert_mcp_schema  # health: allow PLC0415 -- loads the MCP SDK
                findings_out.update({t.name: found for t in server._tools
                                     if (found := _schema_text_findings(name, t.name, _convert_mcp_schema(name, t)))})
            if details is not None and inventory:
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

    failure: Optional[BaseException] = None
    try:
        with borrowed_mcp_loop():
            _run_on_mcp_loop(_probe, timeout=connect_timeout + PROBE_GRACE_SECONDS)
    except BaseException as exc:
        failure = exc
    if failure is None:
        return tools_found
    # Raised outside the handler: as its ``__context__`` the original would be quoted a second time.
    redacted = _redact_probe_exception(failure, _server_output(claimed[0], config) if claimed else "")
    with contextlib.suppress(Exception):
        redacted.interrupted = isinstance(failure, KeyboardInterrupt)  # ty: ignore[missing-attribute] -- read by the login
        redacted.failure_class = probe_failure_class(failure)
    raise redacted from None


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
    if entry.get("url") and not entry.get("auth") and not entry.get("headers") and _oauth_tokens_saved(name, entry["url"]):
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

    A server the user turned off is never started or contacted from here: every screen and RPC that
    reads a server's tools comes through this function.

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

    if not mcp_server_enabled(cfg):
        return {
            "ok": False,
            "error": "This MCP server is turned off. Turn it on to connect.",
            "tools": [],
            "oauth_needed": needs_oauth_token,
            "oauth_tokens_present": _oauth_tokens_present(name) if needs_oauth_token else None,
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


def _oauth_tokens_present(name: str) -> bool:
    """True if an OAuth token file exists for ``name`` (a clean probe alone is not proof of auth)."""
    try:
        from tools.mcp.auth import HermesTokenStorage
        return HermesTokenStorage(name).has_cached_tokens()
    except Exception as exc:  # pragma: no cover — defensive
        logger.debug("Could not check OAuth tokens for '%s': %s", name, exc)
        return True


def _oauth_tokens_saved(name: str, server_url: str) -> bool:
    """True only on positive evidence of a saved OAuth token for ``name``.

    Used to infer ``auth: oauth`` on a portable server that configures no auth of its own: a token
    directory that cannot be inspected (``OSError``) is not evidence of a sign-in, so the server stays
    unauthenticated and still gets its public connection. Explicitly configured OAuth servers never
    reach this check; their transport surfaces the ``OSError`` as a transient failure instead.
    """
    try:
        from tools.mcp.auth import HermesTokenStorage
        return HermesTokenStorage(name, server_url=server_url).has_cached_tokens()
    except (ImportError, OSError) as exc:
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
            if get_manager().get_or_build_provider(name, url, server_config.get("oauth")):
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
    if _has_authorization_header(server_config.get("headers") or {}):
        return True  # --header already supplies the credential
    needs_auth = _confirm("Does this server require authentication?", default=True)
    if needs_auth and (auth_type == "header" or not auth_type):
        env_key = _env_key_for_server(name)
        if get_env_value(env_key):
            _success(f"{env_key}: already configured")
            server_config.setdefault("headers", {}).update(_bearer_auth_headers(name))
        else:
            from hermes_cli.cli_output import prompt
            api_key = prompt("API key / Bearer token", default="", password=True)
            if api_key:
                server_config.setdefault("headers", {}).update(_save_bearer_auth_token(name, api_key))
                _success(f"Saved to {display_hermes_home()}/.env as {env_key}")
    return True


def _choose_tools(name: str, tools: list[tuple[str, str]], server_config: dict[str, Any],
                  findings: dict[str, list[str]]) -> Optional[int]:
    """Ask enable-all / select / cancel; returns the enabled-tool count or None when cancelled."""
    print()
    _success(f"Connected! Found {len(tools)} tool(s) from '{name}':")
    print()
    _print_tools(tools, 40, 60)
    _print_text_findings(findings)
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


def _probe_add_server(
    name: str, server_config: dict, strict_added: bool, findings_out: Optional[dict] = None,
) -> list[tuple[str, str]]:
    """Probe a server for ``mcp add``. ``strict_redirect_headers`` that ``add`` set itself is dropped when
    the server turns out to be SSE-only: the SSE transport cannot apply it and it also disables the
    SSE fallback, so keeping it would reject a server that works without it."""
    try:
        return _probe_single_server(name, server_config, connect_timeout=_add_probe_timeout(server_config),
                                    findings_out=findings_out)
    except Exception as exc:
        from tools.mcp.errors import _is_streamable_http_rejection
        if not (strict_added and _is_streamable_http_rejection(exc.__cause__ or exc)):
            raise
    server_config.pop("strict_redirect_headers", None)
    if findings_out is not None:
        findings_out.clear()
    tools = _probe_single_server(name, server_config, connect_timeout=_add_probe_timeout(server_config),
                                 findings_out=findings_out)
    _warning("This server only speaks SSE, which cannot strip credential headers on a cross-origin "
             "redirect (only Authorization is dropped). Keep the URL on a host you trust.")
    return tools


def cmd_mcp_add(args):
    """Add a new MCP server with discovery-first tool selection."""
    from hermes_cli.profiles_run_elsewhere import exit_if_profile_runs_elsewhere
    exit_if_profile_runs_elsewhere("mcp add")
    name = args.name
    url, command, cmd_args = _resolve_add_target(args)
    auth_type = getattr(args, "auth", None)

    server_config: dict[str, Any] = {}
    strict_added = False
    try:
        explicit_env = _parse_env_assignments(getattr(args, "env", None))
        explicit_headers = _parse_header_assignments(getattr(args, "header", None))
        url, command, cmd_args, _preset_applied = _apply_mcp_preset(
            name, preset_name=getattr(args, "preset", None), url=url, command=command,
            cmd_args=list(cmd_args), server_config=server_config)
    except ValueError as exc:
        _error(str(exc))
        return

    if url and explicit_env:
        _error("--env is only supported for stdio MCP servers (--command or stdio presets)")
        return
    if explicit_headers and not url:
        _error("--header is only supported for HTTP MCP servers (--url)")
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
        if explicit_headers:
            server_config.setdefault("headers", {}).update(_store_header_secrets(name, explicit_headers))
            if any(_is_credential_header(header) for header in explicit_headers):
                # Only ``Authorization`` is dropped on a cross-origin redirect by default; a credential
                # header added here (``X-API-Key``, ``Cookie``) must not follow the redirect either.
                server_config["strict_redirect_headers"] = True
                strict_added = True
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
    findings: dict[str, list[str]] = {}
    try:
        tools = _probe_add_server(name, server_config, strict_added, findings)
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

    tool_count = _choose_tools(name, tools, server_config, findings)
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
    _remove_mcp_server(name)
    _success(f"Removed '{name}' from config")
    try:
        from tools.mcp.auth.coordinator import get_manager
        get_manager().remove(name)
        _success("Cleaned up OAuth tokens")
    except Exception:
        pass
    # Only a removal that also wiped the sign-in may drop its server tie: a re-added entry starts unbound.
    from tools.mcp.auth import HermesTokenStorage
    HermesTokenStorage(name).forget_configured_client()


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
    from tools.mcp.call_failures import _unwrap_exception_group
    from tools.mcp.errors import InvalidMcpUrlError, _is_auth_error, _iter_exception_nodes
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
    from tools.mcp.call_failures import _unwrap_exception_group
    from tools.mcp.errors import _format_connect_error, _is_auth_error
    from tools.mcp.errors import NodeAbiMismatchError
    root = _unwrap_exception_group(exc)
    if _is_auth_error(root) or getattr(getattr(root, "response", None), "status_code", None) in (401, 403):
        return f"The server rejected the sign-in. Run: hermes mcp login {name}"
    if isinstance(root, NodeAbiMismatchError):
        return f"After rebuilding it under Hermes's Node as above, run: hermes mcp test {name}"
    if "missing executable" in _format_connect_error(exc).partition(_SERVER_WROTE)[0]:
        return (f"Install that command, or set mcp_servers.{name}.command in {display_hermes_home()}/config.yaml "
                "to its full path.")
    return f"Check the server is running and the URL/command in its config, then run: hermes mcp test {name}"


def _note_if_off(name: str, cfg: dict) -> None:
    """The person typed this server's name, so the command still runs; it must not read as "on"."""
    if not mcp_server_enabled(cfg):
        _warning(f"'{name}' is turned off. This command connects to it anyway and leaves it off.")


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
    _note_if_off(name, cfg)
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
    dropped: dict = {}
    findings: dict[str, list[str]] = {}
    try:
        tools = _probe_single_server(name, cfg, dropped_out=dropped, findings_out=findings)
    except Exception as exc:
        elapsed = time.monotonic() - start
        _error(f"Connection failed ({elapsed:.1f}s): {_probe_failure_reason(exc)}")
        _info(_probe_failure_next_step(name, exc))
        return 1
    _success(f"Connected ({(time.monotonic() - start) * 1000:.0f}ms)")
    _success(f"Tools discovered: {len(tools)}")
    for dropped_name, reason in sorted(dropped.items()):
        _warning(f"Skipped tool '{dropped_name}': its definition is invalid ({reason})")
    _print_filtered_tools(name, _resolve_mcp_server_config(cfg), tools, findings)
    print()
    return 0


def _print_filtered_tools(name: str, cfg: dict, tools: list[tuple[str, str]], findings: dict[str, list[str]]) -> None:
    """The tools a server offers, split the way registration splits them. *cfg* has its ``${VAR}`` rendered.
    *findings* are shown for the kept tools only: the text of a filtered-out tool never reaches the model."""
    from tools.mcp.handlers import _make_tool_filter  # health: allow PLC0415 -- the call layer is needed only once a probe connected

    tools_filter = cfg.get("tools") or {}
    kept, hidden = tools, []
    if isinstance(tools_filter, Mapping):
        keep = _make_tool_filter(name, cfg)
        kept, hidden = [tool for tool in tools if keep(tool[0])], [tool[0] for tool in tools if not keep(tool[0])]
    if hidden:
        _info(f"{len(kept)} kept by this server's tools.include/tools.exclude, {len(hidden)} filtered out")
    if kept:
        print()
        _print_tools(kept, 36, 55)
        _print_text_findings({tool[0]: findings[tool[0]] for tool in kept if tool[0] in findings})
    if hidden:
        print()
        _info("Filtered out by config (the agent won't get these):")
        for tool_name in hidden:
            print(color(f"    {tool_name}", Colors.DIM))
    for problem in _tools_filter_problems(tools_filter, [tool[0] for tool in tools]):
        print()
        _warning(problem)


def _tools_filter_problems(tools_filter: Any, offered: list[str]) -> list[str]:
    """What is wrong with a server's ``tools`` setting: a shape registration cannot use, or a name no tool has."""
    from tools.mcp.schema import _normalize_name_filter, matches_name_filter  # health: allow PLC0415 -- loads the MCP client

    if not isinstance(tools_filter, Mapping):
        return ["tools must hold an include or exclude list (tools: {include: [name]}). As written, the agent "
                "cannot load this server's tools"]
    lists = (str, list, tuple, set)
    problems = [f"tools.{key} must be a list of tool names, so it is ignored" for key in ("include", "exclude")
                if tools_filter.get(key) is not None and not isinstance(tools_filter[key], lists)]
    # With an include list the exclude list is not read, so only the one in force is checked.
    key = "include" if isinstance(tools_filter.get("include"), lists) else "exclude"
    if offered and isinstance(tools_filter.get(key), lists):
        unknown = sorted(entry for entry in _normalize_name_filter(tools_filter[key], f"tools.{key}")
                         if not any(matches_name_filter(tool, {entry}) for tool in offered))
        if unknown:
            effect = "adds" if key == "include" else "hides"
            problems.append(f"tools.{key} names a tool this server does not offer, so it {effect} nothing: {', '.join(unknown)}")
    return problems


def _app_published_token(name: str) -> bool:
    """True when the server's bearer comes from its app's runtime file at connect (a ``server_json``
    liveness its plugin registers), so its config looks anonymous but a 401 means a stale app token."""
    discover_plugins()
    return liveness_for(name).kind == "server_json"


def sign_out_command(name: str) -> str:
    """The command that signs this profile out of *name*."""
    from hermes_cli.memory_provider_migration import _profile_command  # health: allow PLC0415 -- only a failed sign-in prints it
    return _profile_command(f"mcp logout {shlex.quote(name)}", get_hermes_home())


def _has_previous_sign_in(name: str, config: dict) -> bool:
    """True when a stored sign-in outlives a failed new one: granted for this server's URL, to the OAuth
    client the config still names."""
    from tools.mcp.auth import HermesTokenStorage  # health: allow PLC0415 -- loads the MCP SDK
    from tools.mcp.auth.flows import configured_client_drops_sign_in  # health: allow PLC0415 -- loads with the storage
    try:
        config = _resolve_mcp_server_config(config)
        storage = HermesTokenStorage(name, server_url=config.get("url"))
        return storage.has_cached_tokens() and not configured_client_drops_sign_in(storage, config.get("oauth") or {})
    except OSError as exc:
        logger.debug("Could not check the stored OAuth sign-in for '%s': %s", name, exc)
        return False


def _declined_sign_in(name: str, config: dict, failure: BaseException | None) -> str | None:
    """What to do about a stored sign-in that is kept but not refreshed until its saved server details are
    confirmed; None when those details are in use. *failure* is why the new sign-in failed."""
    from hermes_cli.memory_provider_migration import _profile_command  # health: allow PLC0415 -- only a failed sign-in prints it
    from mcp.client.auth.oauth2 import OAuthRegistrationError  # health: allow PLC0415 -- loads the MCP SDK
    from tools.mcp.auth import HermesTokenStorage  # health: allow PLC0415 -- loads the MCP SDK
    from tools.mcp.auth.coordinator import SignInServerPublishesNothing  # health: allow PLC0415 -- loads the MCP SDK
    storage = HermesTokenStorage(name, server_url=_resolve_mcp_server_config(config).get("url"))
    if storage.load_oauth_metadata() is not None or storage.declined_metadata is None:
        return None
    if isinstance(failure, SignInServerPublishesNothing):
        asyncio.run(storage.get_tokens())  # reads which server the token file names
        return failure.advice(storage.sign_in_servers())  # another login fails in the same way
    waits, flow = "The next use refreshes it if its server confirms its details.", storage.declined_login_flow()
    if isinstance(failure, OAuthRegistrationError) and not flow:
        return waits  # so does the same browser login
    return f"{waits} To replace it, run `{_profile_command(f'mcp login {shlex.quote(name)}{flow}', get_hermes_home())}`."


def stored_sign_in(name: str) -> bool:
    """True when the saved or plugin server *name* has a sign-in the user can keep using or sign out of."""
    from tui_gateway.mcp_rpc_helpers import server_configs_with_sources  # health: allow PLC0415 -- it imports this module
    config = server_configs_with_sources(_get_mcp_servers())[0].get(name)
    return bool(config and config.get("url")) and _has_previous_sign_in(name, config)


def _ask_keep_sign_in(name: str) -> bool:
    """Ask whether to keep the previous sign-in to *name*. Only a typed "n" or "no" gives it up: Enter,
    Ctrl+C and end of input keep it, and any other text (a late redirect URL) asks again."""
    from hermes_cli.curses_ui import flush_stdin  # health: allow PLC0415 -- only an interactive failure needs it
    from tools.mcp.auth.flows import release_stdin  # health: allow PLC0415 -- loads the MCP SDK
    release_stdin()
    flush_stdin()
    question = color(f"  {t('cli.mcp_sign_in.question', name=name)} [Y/n]: ", Colors.YELLOW)
    shown = sys.stdout if sys.stdout.isatty() else sys.stderr  # ``mcp login srv > file`` still shows it
    try:
        while True:
            print(question, end="", file=shown, flush=True)
            answer = input().strip().lower()
            if answer in {"", "y", "yes"}:
                return True
            if answer in {"n", "no"}:
                return False
    except (KeyboardInterrupt, EOFError):
        print(file=shown)
        return True


def _settle_previous_sign_in(name: str, config: dict, failure: BaseException | None) -> None:
    """After a failed sign-in, let the user keep or give up the previous one to *name*. Without a terminal
    nobody is there to ask: it is kept, and one line says how to sign out."""
    from tools.mcp.auth.coordinator import get_manager  # health: allow PLC0415 -- loads the MCP SDK
    from tools.mcp.auth.flows import _stdin_is_console  # health: allow PLC0415 -- loads with the coordinator
    declined = _declined_sign_in(name, config, failure)
    in_use = t("cli.mcp_sign_in.still_saved" if declined else "cli.mcp_sign_in.still_in_use", name=name)
    if not _stdin_is_console() or not (sys.stdout.isatty() or sys.stderr.isatty()):
        _info(f"{in_use} {t('cli.mcp_sign_in.how_to_sign_out', command=sign_out_command(name))}")
    elif _ask_keep_sign_in(name):
        _info(in_use)
    else:
        declined = None
        try:
            get_manager().remove(name)
        except OSError as exc:
            _error(t("cli.mcp_sign_in.sign_out_failed", name=name, error=exc))
        else:
            _success(t("cli.mcp_sign_in.signed_out", name=name))
    if declined:
        _info(declined)


def _probe_signing_in(
    name: str, config: dict, *, staged: bool, replaced: list[str]
) -> tuple[list[tuple[str, str]], bool]:
    """Connect as an interactive login and return ``(tools, whether a token is stored)``.

    A *staged* sign-in replaces the stored one once the server accepted its token, and *replaced* then
    names it. A token that landed before the connection failed is kept only when there was no earlier
    sign-in to protect."""
    from tools.mcp.auth.coordinator import interactive_login, staged_sign_in  # health: allow PLC0415 -- loads the MCP SDK
    from tools.mcp.auth.flows import login_connect_timeout  # health: allow PLC0415 -- loads with the coordinator

    had_sign_in, details = _oauth_tokens_present(name), {}
    with staged_sign_in(name) if staged else contextlib.nullcontext(lambda: None) as publish, interactive_login():
        try:
            tools = _probe_single_server(
                name, config, connect_timeout=login_connect_timeout(config), details=details, inventory=False)
        except Exception:
            if _oauth_tokens_present(name) and (details.get("initialized") or not had_sign_in):
                publish()
                replaced.append(name)
            raise
        signed_in = _oauth_tokens_present(name)
        if signed_in:
            publish()
    return tools, signed_in


def _reauth_oauth_server(
    name: str,
    server_config: dict,
    *,
    flow: str | None = None,
    persist_config: bool = True,
    kept: list[str] | None = None,
) -> bool:
    """Force a fresh OAuth flow for one server. Returns True on success.

    Neither flow touches the stored sign-in until the new one succeeded: browser login runs staged
    (``staged_sign_in``), device login writes only after approval. Both verify a token landed. Shared
    by ``login`` and ``reauth``. When the new sign-in fails over an earlier one, the user is asked whether
    to keep that one; a caller that passes *kept* gets the name there instead, and nothing is asked.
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
    had_sign_in, replaced = _has_previous_sign_in(name, server_config), []

    def not_signed_in(failure: BaseException | None = None) -> bool:
        if had_sign_in and not replaced:
            if kept is None:
                _settle_previous_sign_in(name, server_config, failure)
            elif declined := _declined_sign_in(name, server_config, failure):
                _info(t("cli.mcp_sign_in.still_saved", name=name))
                _info(declined)
            else:
                kept.append(name)
        return False

    print()
    _info(f"Starting OAuth flow for '{name}'...")

    try:
        if selected_flow == "device":
            from tools.mcp.auth.flows import login_device
            # One rendering for both: the headers go only to this URL's origin.
            rendered = _require_rendered_remote(name, _resolve_mcp_server_config(server_config))
            asyncio.run(login_device(name, rendered["url"], oauth_cfg, headers=configured_headers(rendered)))
            replaced.append(name)
        probe_config = {**server_config, "oauth": {**oauth_cfg, "flow": selected_flow}}
        tools, signed_in = _probe_signing_in(name, probe_config, staged=selected_flow == "browser", replaced=replaced)
        if not signed_in:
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
            return not_signed_in()
        if tools:
            _success(f"Authenticated — {len(tools)} tool(s) available")
        else:
            _success("Authenticated (server reported no tools)")
        if adopt_oauth and persist_config and _save_mcp_server(name, server_config):
            _success(f"Saved auth: oauth for '{name}' in {display_hermes_home()}/config.yaml")
        return True
    except (Exception, KeyboardInterrupt) as exc:  # health: allow BLE001 -- any failure is printed as the sign-in's outcome
        if isinstance(exc, KeyboardInterrupt) or getattr(exc, "interrupted", False) or str(exc) == "user_skipped":
            reason = t("cli.mcp_sign_in.cancelled")
        else:
            try:
                from tools.mcp.auth import humanize_oauth_registration_error
                humanized = humanize_oauth_registration_error(name, exc, server_url=url)
            except Exception:
                humanized = None
            reason = redact_mcp_probe_text(humanized or exc)
        print()
        _error(f"Authentication failed: {reason}")
        return not_signed_in(exc)


def cmd_mcp_login(args):
    """Run an explicit browser or device authorization for an OAuth-based MCP server.

    Returns the exit code, as ``hermes mcp test`` does: 0 signed in, 1 not, 3 server not in the config."""
    merged, plugins = server_configs_with_sources(_get_mcp_servers())
    cfg = merged.get(args.name)
    if cfg is None:
        cfg = _lookup_server(args.name, _get_mcp_servers())
    if cfg is None:
        return 3
    signed_in = _reauth_oauth_server(
        args.name,
        cfg,
        flow=getattr(args, "flow", None),
        persist_config=plugins.get(args.name) is None,
    )
    return 0 if signed_in else 1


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
            return 0
        print()
        _info(f"Re-authenticating {len(oauth_servers)} OAuth server(s) one at a time...")
        succeeded, kept = 0, []
        for n, c in oauth_servers:
            print()
            print(color(f"  ── {n} ──", Colors.CYAN + Colors.BOLD))
            if _reauth_oauth_server(n, c, flow=flow, kept=kept):
                succeeded += 1
        print()
        all_signed_in = succeeded == len(oauth_servers)
        (_success if all_signed_in else _warning)(f"Re-authenticated {succeeded}/{len(oauth_servers)} server(s)")
        if kept:
            _info(t("cli.mcp_sign_in.all_still_in_use", names=", ".join(kept)))
            _info(t("cli.mcp_sign_in.how_to_sign_out", command=sign_out_command("NAME")))
        return 0 if all_signed_in else 1
    if not name:
        _error("Specify a server name, or use --all to re-auth every OAuth server.")
        _info("Usage: hermes mcp reauth <name>   |   hermes mcp reauth --all")
        return 2
    cfg = _lookup_server(name, servers)
    if cfg is None:
        return 3
    return 0 if _reauth_oauth_server(name, cfg, flow=flow) else 1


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
    _note_if_off(name, cfg)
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


def mcp_server_display(cfg: dict) -> dict[str, Any]:
    """What a configured server runs or connects to, and what it is sent, with secrets masked.
    Of a header or variable only the name and a ``${NAME}`` reference stay readable."""
    from agent.redact import redact_sensitive_text  # health: allow PLC0415 -- keep CLI startup lean

    def safe(value: Any) -> str:
        return redact_sensitive_text(str(value), force=True, redact_url_credentials=True)

    args = cfg.get("args")
    sent = {group: {str(key): redact_mcp_header_display(str(key), value) for key, value in values.items()}
            if isinstance(values := cfg.get(group), dict) else {} for group in ("headers", "env")}
    return {
        "url": safe(cfg["url"]) if cfg.get("url") else None,
        "command": safe(cfg["command"]) if cfg.get("command") else None,
        "args": [safe(arg) for arg in args] if isinstance(args, list) else [],
        **sent,
    }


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
    shown = mcp_server_display(cfg)
    payload: dict[str, Any] = {
        "name": name,
        "transport": "http" if "url" in cfg else "stdio",
        "enabled": mcp_server_enabled(cfg),
        **shown,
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
    from tools.skills_guard import _one_line  # health: allow PLC0415 -- keep CLI startup lean
    if shown["args"]:
        joined = redact_sensitive_text(shlex.join(shown["args"]), force=True, redact_url_credentials=True)
        _info(f"Arguments: {_one_line(joined)}")
    for label, group in (("Headers:  ", "headers"), ("Env:      ", "env")):
        if payload[group]:
            _info(f"{label} {_one_line(', '.join(f'{key}: {value}' for key, value in payload[group].items()))}")
    _info(f"Enabled:   {'yes' if payload['enabled'] else 'no'}")
    print()
    return 0


def cmd_mcp_logout(args):
    """Clear stored OAuth tokens for one or all MCP servers without modifying config.yaml."""
    from hermes_cli.profiles_run_elsewhere import exit_if_profile_runs_elsewhere
    from tools.mcp.auth import remove_oauth_tokens

    exit_if_profile_runs_elsewhere("mcp logout")
    servers, _plugins = server_configs_with_sources(_get_mcp_servers())
    if getattr(args, "all", False):
        for srv_name in sorted(servers):
            remove_oauth_tokens(srv_name)
        _success(f"Cleared stored OAuth tokens for {len(servers)} server(s).")
        return 0
    name = getattr(args, "name", None)
    if not name:
        _error("Specify a server name or --all.")
        return 1
    remove_oauth_tokens(name)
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
