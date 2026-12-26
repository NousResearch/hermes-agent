from __future__ import annotations

import itertools
import logging
import re
import shlex
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional
from urllib.parse import urlparse

from hermes_cli.config import validate_env_var_name_for_write
from hermes_cli.mcp_config import validate_mcp_server_entry

logger = logging.getLogger(__name__)

CONNECTOR_ACTIONS = ("display", "status", "connect", "reconnect", "rename", "request_access", "watch", "unwatch", "watches")
MCP_ACTIONS = ("install", "enable", "disable", "remove", "authorize")
ALL_ACTIONS = CONNECTOR_ACTIONS + MCP_ACTIONS

STATUS_KINDS = ("all", "hosted", "mcp")
STATUS_STATES = ("connected", "needs_auth", "disabled", "error", "not_connected")

ALIAS_PATTERN = r"^[a-z0-9][a-z0-9-]{0,31}$"
_ALIAS_RE = re.compile(ALIAS_PATTERN)
_ALIAS_FORMAT = "1-32 lowercase letters, digits or '-', starting with a letter or digit"

MCP_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
_MCP_NAME_RE = re.compile(MCP_NAME_PATTERN)

ENV_KEY_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"
_ENV_KEY_RE = re.compile(ENV_KEY_PATTERN)

_MCP_INSTALL_FIELDS = frozenset({"url", "command", "args", "cwd", "headers", "env", "env_keys", "auth"})
_TARGET_FIELDS = frozenset({"name", "mcp", "alias", "to"}) | _MCP_INSTALL_FIELDS

_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SECRET_HEADER_RE = re.compile(
    r"^(?:(?:proxy-)?authorization|cookie|x-api-key|api-key|x-auth-token)$|token|secret|key|auth",
    re.IGNORECASE,
)
_SECRET_ENV_KEY_RE = re.compile(
    r"TOKEN|SECRET|PASSW(?:OR)?D|API_?KEY|CREDENTIAL|PRIVATE_?KEY|AUTH(?:_TOKEN|_KEY)?",
    re.IGNORECASE,
)
_LITERAL_SECRET_PREFIXES = ("sk-", "ghp_", "gho_", "ghu_", "ghs_", "github_pat_", "xoxb-", "xoxp-", "AIza", "AKIA")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MCP_AUTH_MODES = frozenset({"oauth", "none"})


@dataclass(frozen=True)
class HostedTarget:
    """A hosted connector target. ``alias`` names one account of that connector; ``to`` is the
    new alias of a rename."""

    name: str
    alias: Optional[str] = None
    to: Optional[str] = None


@dataclass(frozen=True)
class McpTarget:
    name: str
    url: Optional[str] = None
    command: Optional[str] = None
    args: tuple[str, ...] = ()
    cwd: Optional[str] = None
    headers: tuple[tuple[str, str], ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    env_keys: tuple[str, ...] = ()
    auth: Optional[str] = None

    def has_install_spec(self) -> bool:
        return any((self.url, self.command, self.args, self.cwd, self.headers, self.env, self.env_keys, self.auth))

    def to_server_config(self) -> dict[str, Any]:
        if self.url is not None:
            cfg: dict[str, Any] = {"url": self.url}
            if self.headers:
                cfg["headers"] = dict(self.headers)
            if self.auth == "oauth":
                cfg["auth"] = "oauth"
            return cfg
        cfg = {"command": self.command or ""}
        if self.args:
            cfg["args"] = list(self.args)
        if self.cwd:
            cfg["cwd"] = self.cwd
        env_map = dict(self.env)
        for key in self.env_keys:
            env_map.setdefault(key, f"${{{key}}}")
        if env_map:
            cfg["env"] = env_map
        return cfg


@dataclass(frozen=True)
class StatusFilter:
    kind: str = "all"
    state: Optional[str] = None
    query: Optional[str] = None


def _bad_alias(key: str, value: Optional[str]) -> Optional[str]:
    if value is None or _ALIAS_RE.fullmatch(value):
        return None
    return f"'{key}' {value!r} is not a valid account name: use {_ALIAS_FORMAT}."


def _suggest_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", raw.strip().lower()).strip("-_")
    return slug[:64] or "my-mcp"


def _parse_str_dict(raw: Any, field: str) -> tuple[tuple[tuple[str, str], ...], Optional[str]]:
    if raw is None:
        return (), None
    if not isinstance(raw, dict):
        return (), f"'{field}' must be an object mapping strings to strings."
    pairs: list[tuple[str, str]] = []
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str):
            return (), f"'{field}' must map non-empty string keys to string values."
        pairs.append((k.strip(), v))
    return tuple(pairs), None


def _parse_str_list(raw: Any, field: str) -> tuple[tuple[str, ...], Optional[str]]:
    if raw is None:
        return (), None
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        return (), f"'{field}' must be a list of strings."
    return tuple(raw), None


def _parse_mcp_item(item: dict[str, Any], name: str) -> tuple[Optional[McpTarget], Optional[str]]:
    if "alias" in item or "to" in item:
        return None, "'alias' and 'to' apply to hosted connectors only."
    strs: dict[str, Optional[str]] = {}
    for field in ("url", "command", "cwd", "auth"):
        val = item.get(field)
        if val is not None and not isinstance(val, str):
            return None, f"'{field}' must be a string."
        cleaned = val.strip() if isinstance(val, str) else ""
        strs[field] = (cleaned.lower() if field == "auth" else cleaned) or None
    args, err = _parse_str_list(item.get("args"), "args")
    if err:
        return None, err
    env_keys_raw, err = _parse_str_list(item.get("env_keys"), "env_keys")
    if err:
        return None, err
    headers, err = _parse_str_dict(item.get("headers"), "headers")
    if err:
        return None, err
    env, err = _parse_str_dict(item.get("env"), "env")
    if err:
        return None, err
    env_keys = tuple(dict.fromkeys(k.strip() for k in env_keys_raw if k.strip()))
    return McpTarget(name=name, args=args, headers=headers, env=env, env_keys=env_keys, **strs), None


def normalize_targets(raw: Any) -> tuple[list[HostedTarget], list[McpTarget], Optional[str]]:
    if raw is None:
        return [], [], None
    if isinstance(raw, (str, dict)):
        raw = [raw]
    if not isinstance(raw, list):
        return [], [], "'connectors' must be a list of names or {name, mcp} objects."
    managed: list[HostedTarget] = []
    mcp: list[McpTarget] = []
    seen_mcp: set[str] = set()
    for item in raw:
        if isinstance(item, dict):
            unknown = sorted(set(item) - _TARGET_FIELDS)
            if unknown:
                return [], [], (
                    f"unknown target field(s) {', '.join(unknown)}: a target is "
                    "{\"name\": \"<slug>\"} for a hosted connector or "
                    "{\"name\": \"<server>\", \"mcp\": true, ...} for a plain MCP server."
                )
            raw_name = str(item.get("name") or "").strip()
            is_mcp = bool(item.get("mcp", False))
            if not raw_name:
                return [], [], "every target needs a non-empty 'name'."
            if is_mcp:
                target, err = _parse_mcp_item(item, raw_name)
                if err or target is None:
                    return [], [], err
                key = target.name.lower()
                if key not in seen_mcp:
                    seen_mcp.add(key)
                    mcp.append(target)
                continue
            install_only = sorted(set(item) & _MCP_INSTALL_FIELDS)
            if install_only:
                return [], [], (
                    f"MCP install field(s) {', '.join(install_only)} require \"mcp\": true on the target."
                )
            name = raw_name.lower()
            alias = str(item["alias"]).strip() if item.get("alias") is not None else None
            to = str(item["to"]).strip() if item.get("to") is not None else None
        else:
            name = str(item or "").strip().lower()
            if not name:
                return [], [], "every target needs a non-empty 'name'."
            alias = to = None
        hosted = HostedTarget(name, alias, to)
        if all((t.name, t.alias) != (name, alias) for t in managed):
            managed.append(hosted)
    return managed, mcp, None


def parse_status_filter(args: Mapping[str, Any]) -> tuple[StatusFilter, Optional[str]]:
    kind = str(args.get("kind") or "all").strip().lower()
    if kind not in STATUS_KINDS:
        return StatusFilter(), f"'kind' must be one of {', '.join(STATUS_KINDS)}."
    raw_state = args.get("state")
    state = str(raw_state).strip().lower() if raw_state is not None and str(raw_state).strip() else None
    if state is not None and state not in STATUS_STATES:
        return StatusFilter(), f"'state' must be one of {', '.join(STATUS_STATES)}."
    raw_query = args.get("query")
    query = str(raw_query).strip().lower() if raw_query is not None and str(raw_query).strip() else None
    return StatusFilter(kind=kind, state=state, query=query), None


def env_var_refs(values: Iterable[str]) -> list[str]:
    """The ``.env`` names a user can set that *values* reference as ``${VAR}`` / ``${env:VAR}``, in
    first-seen order, each once. Context vars (``${workspaceFolder}``), process vars the stdio child
    inherits (``HOME``, ``PATH``) and names the env writer refuses are not secrets to ask for."""
    from tools.mcp.transport import (  # health: allow PLC0415 -- avoid connectors<->mcp startup import
        _CONTEXT_VAR_RESOLVERS,
        _ENV_VAR_PATTERN,
        _SAFE_ENV_KEYS,
        _SAFE_ENV_KEYS_CASE_INSENSITIVE,
        _env_ref_name,
    )

    def settable(name: str) -> bool:
        if not _ENV_KEY_RE.fullmatch(name) or name in _SAFE_ENV_KEYS or name.upper() in _SAFE_ENV_KEYS_CASE_INSENSITIVE:
            return False
        try:
            validate_env_var_name_for_write(name)
        except ValueError:
            return False
        return True

    names = (_env_ref_name(m.group(1)) for v in values for m in _ENV_VAR_PATTERN.finditer(v)
             if m.group(1).strip() not in _CONTEXT_VAR_RESOLVERS)
    return [name for name in dict.fromkeys(names) if settable(name)]


def _is_mcp_remote_segment(segment: str) -> bool:
    return segment.lower().split("@", 1)[0] == "mcp-remote"


_QUERY_SEPARATORS = re.compile(r"[\s_-]+")


def status_query_matches(query: Optional[str], *fields: str) -> bool:
    """True when ``query`` matches any one of ``fields``, ignoring case, spaces, ``-`` and ``_``.

    Every word of the query must appear in the same field with its separators removed, so
    ``google drive`` finds ``googledrive`` and ``onedrive`` finds ``one_drive``. Fields are
    checked one at a time: words never match across two fields. A query made only of
    separators falls back to a literal substring match.
    """
    if not query:
        return True
    needle = query.lower()
    tokens = [t for t in _QUERY_SEPARATORS.split(needle) if t]
    for field in fields:
        haystack = field.lower()
        if not tokens:
            if needle in haystack:
                return True
            continue
        squashed = _QUERY_SEPARATORS.sub("", haystack)
        if all(t in squashed for t in tokens):
            return True
    return False


def _is_mcp_remote_token(token: str) -> bool:
    """True when one argv token names mcp-remote: the bare package (``mcp-remote@1``), a bin path, a
    ``github:owner/mcp-remote`` spec, or a script inside the package (``node_modules/mcp-remote/...``).
    A directory merely named ``mcp-remote`` elsewhere (``~/code/mcp-remote/server.py``) is not it."""
    token = token.strip()
    if token.startswith(("http://", "https://")):
        return _is_mcp_remote_segment(token.rstrip("/").rsplit("/", 1)[-1])
    segments = re.split(r"[/\\]", token)
    return _is_mcp_remote_segment(segments[-1]) or any(
        prev.lower() == "node_modules" and _is_mcp_remote_segment(seg) for prev, seg in itertools.pairwise(segments))


_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "cmd", "powershell", "pwsh"})
_SHELL_SCRIPT_FLAG_RE = re.compile(r"(?:-[a-z]*c|/c|-command)", re.IGNORECASE)


def _launch_tokens(command: str, args: tuple[str, ...]) -> list[str]:
    """argv plus, when *command* is a shell, the words of its inline script (``sh -c 'npx -y
    mcp-remote URL'``). Other arguments stay whole: a prompt that mentions mcp-remote is not a launch."""
    tokens = [command, *args]
    shell = re.split(r"[/\\]", command.strip())[-1].lower().removesuffix(".exe")
    if shell not in _SHELLS:
        return tokens
    for flag, script in itertools.pairwise(args):
        if _SHELL_SCRIPT_FLAG_RE.fullmatch(flag):
            try:
                tokens.extend(shlex.split(script))
            except ValueError:
                tokens.extend(script.split())
    return tokens


def _check_mcp_remote(command: str, args: tuple[str, ...]) -> Optional[str]:
    tokens = _launch_tokens(command, args)
    if not any(_is_mcp_remote_token(t) for t in tokens):
        return None
    url_hint = next((t for t in tokens if t.startswith(("http://", "https://"))), None)
    direct = f'Pass "url": "{url_hint}" directly instead.' if url_hint else 'Pass "url": "<server-url>" directly instead.'
    return (
        "Do not wrap remote MCP servers in 'mcp-remote': Hermes connects natively over "
        f"Streamable HTTP and OAuth 2.1. {direct}"
    )


def _check_mcp_url(url: str) -> Optional[str]:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and host:
        return None
    if parsed.scheme == "http" and host in _LOOPBACK_HOSTS:
        return None
    if parsed.scheme == "http":
        return (
            f"Refused non-loopback HTTP URL {url!r}: remote MCP servers must use https:// "
            "(plain http:// is allowed only for localhost / 127.0.0.1 / ::1)."
        )
    return f"Invalid MCP server URL {url!r}: expected https://... (or http://localhost...)."


def _is_var_reference_only(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return True
    without_scheme = re.sub(r"^(?:bearer|basic|token|digest)\s+", "", stripped, flags=re.IGNORECASE).strip()
    return bool(_VAR_REF_RE.fullmatch(without_scheme))


def _looks_like_literal_secret(value: str) -> bool:
    stripped = value.strip()
    if not stripped or _VAR_REF_RE.search(stripped):
        return False
    without_scheme = re.sub(r"^(?:bearer|basic|token|digest)\s+", "", stripped, flags=re.IGNORECASE).strip()
    return any(without_scheme.startswith(prefix) for prefix in _LITERAL_SECRET_PREFIXES)


def _check_secret_hygiene(target: McpTarget) -> Optional[str]:
    for key in target.env_keys:
        if not _ENV_KEY_RE.fullmatch(key):
            return f"Invalid env_keys entry {key!r}: expected an environment variable name like 'GITHUB_TOKEN'."
    for header_name, header_val in target.headers:
        if (_SECRET_HEADER_RE.search(header_name) or _looks_like_literal_secret(header_val)) and not _is_var_reference_only(header_val):
            suggested = re.sub(r"[^A-Z0-9]+", "_", f"{target.name}_{header_name}".upper()).strip("_")
            return (
                f"Refused raw credential in header {header_name!r}: never pass literal tokens in 'headers'. "
                f"Put the variable name in 'env_keys' (e.g. [\"{suggested}\"]) and reference "
                f"\"${{{suggested}}}\" in 'headers' so the user enters the secret via the masked card."
            )
    for env_name, env_val in target.env:
        if not _ENV_KEY_RE.fullmatch(env_name):
            return f"Invalid env key {env_name!r}: expected an environment variable name."
        if (_SECRET_ENV_KEY_RE.search(env_name) or _looks_like_literal_secret(env_val)) and not _VAR_REF_RE.fullmatch(env_val.strip()):
            return (
                f"Refused raw secret in env[{env_name!r}]: secrets must not be stored in config.yaml or chat logs. "
                f"Pass \"{env_name}\" in 'env_keys' instead so the user enters it via the masked card into .env."
            )
    return None


def _validate_mcp_install_target(target: McpTarget) -> Optional[str]:
    if not _MCP_NAME_RE.fullmatch(target.name):
        suggestion = _suggest_slug(target.name)
        return (
            f"Invalid MCP server name {target.name!r}: use 1-64 lowercase letters, digits, '-' or '_' "
            f"(e.g. {suggestion!r})."
        )
    if target.url and target.command:
        return f"MCP install target '{target.name}' must set either 'url' (remote) or 'command' (stdio), not both."
    if not target.url and not target.command:
        return (
            f"MCP install target '{target.name}' requires either 'url' (for a remote HTTP/OAuth MCP server) "
            "or 'command' (for a local stdio MCP server)."
        )
    if target.auth is not None and target.auth not in _MCP_AUTH_MODES:
        return f"Invalid 'auth' value {target.auth!r} for '{target.name}': expected 'oauth' or 'none'."
    if target.url is not None:
        if target.args or target.cwd:
            return f"Remote MCP server '{target.name}' takes 'url', not 'args' or 'cwd'."
        if err := _check_mcp_url(target.url):
            return err
    else:
        if target.auth == "oauth":
            return f"Stdio MCP server '{target.name}' does not use 'auth': 'oauth'; pass 'env_keys' for credentials."
        if target.headers:
            return f"Stdio MCP server '{target.name}' does not take HTTP 'headers'."
        if err := _check_mcp_remote(target.command or "", target.args):
            return err
    if err := _check_secret_hygiene(target):
        return err
    issues = validate_mcp_server_entry(target.name, target.to_server_config())
    if issues:
        return f"MCP server '{target.name}' rejected: {'; '.join(issues)}"
    return None


def validate_action(action: str, managed: list[HostedTarget], mcp: list[McpTarget]) -> Optional[str]:
    if action not in ALL_ACTIONS:
        return (
            f"action must be one of {', '.join(ALL_ACTIONS)}. "
            f"{', '.join(MCP_ACTIONS)} apply to plain MCP servers "
            "(targets {\"name\": ..., \"mcp\": true}); connect, reconnect, display and rename apply to "
            "hosted connectors; status covers both."
        )
    if action == "status":
        if any(t.has_install_spec() for t in mcp):
            return "status targets take only 'name' (and optional 'mcp': true), not install fields."
        return _validate_accounts(action, managed)
    if action in MCP_ACTIONS:
        if managed:
            return (
                f"'{action}' is an MCP action: every target must carry \"mcp\": true "
                f"(got hosted connector(s) {', '.join(t.name for t in managed)}). Hosted connectors use "
                "connect / reconnect / status."
            )
        if not mcp:
            return (
                f"'{action}' requires 'connectors': the MCP server target(s), e.g. "
                "[{\"name\": \"linear\", \"mcp\": true}]."
            )
        if action == "install":
            for target in mcp:
                if err := _validate_mcp_install_target(target):
                    return err
            return None
        for target in mcp:
            if target.has_install_spec():
                return f"'{action}' applies to an existing server and does not accept install fields."
        return None
    if mcp:
        return (
            f"'{action}' is a hosted-connector action; MCP targets ({', '.join(t.name for t in mcp)}) use "
            f"{', '.join(MCP_ACTIONS)} or status."
        )
    if action == "request_access" and (len(managed) != 1 or managed[0].alias):
        return "request_access takes one connector slug (e.g. [\"gmail\"]); the user picks the account."
    if action == "watch" and len(managed) != 1:
        return "watch takes one connector (e.g. [\"github\"]), with an 'alias' when there are several accounts."
    return _validate_accounts(action, managed)


def _validate_accounts(action: str, managed: list[HostedTarget]) -> Optional[str]:
    if action != "rename" and any(t.to for t in managed):
        return "'to' is the new name of an account and applies to action rename only."
    if action == "display" and any(t.alias for t in managed):
        return "display takes connector slugs to suggest (e.g. [\"gmail\"]); accounts are named on connect."
    if action == "rename":
        if len(managed) != 1 or not managed[0].alias or not managed[0].to:
            return ("rename takes exactly one target {\"name\": \"<slug>\", \"alias\": \"<current name>\", "
                    "\"to\": \"<new name>\"}. Use action status to list each connector's accounts.")
        return _bad_alias("to", managed[0].to)
    if any(t.alias for t in managed) and len(managed) > 1:
        return "a call with an 'alias' takes that one target only; name other accounts in separate calls."
    if action == "reconnect":
        return None
    return next((e for t in managed if (e := _bad_alias("alias", t.alias))), None)


def hosted_names() -> Optional[set[str]]:
    try:
        from tools.connectors.gateway.client import ConnectorClient
        from tools.connectors.gateway.config import connectors_available

        if not connectors_available():
            return None
        return {str(item.get("connector", "")).lower()
                for item in ConnectorClient().list_connectors() if isinstance(item, dict)}
    except Exception as exc:
        logger.debug("connector list for the routing check failed: %s", exc)
        return None


def misrouted_to_mcp_error(action: str, name: str) -> str:
    return (
        f"{name} is a hosted connector account, not a plain MCP server, so '{action}' "
        f"does not apply. Call manage_connections with action connect and connectors [\"{name}\"]."
    )
