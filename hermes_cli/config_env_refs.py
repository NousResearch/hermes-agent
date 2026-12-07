"""Where a config ``${VAR}`` / ``${env:VAR}`` reference takes its value, and its expansion.

Profile secret scopes and multiplexing live in ``agent.secret_scope``, which the installer's tail
does not ship. A process that never loaded it has no scope bound and is not multiplexed, so its
refs read ``os.environ`` without importing it.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import sys
from contextlib import nullcontext
from typing import Any, Callable, Optional, TypeVar, cast

_F = TypeVar("_F", bound=Callable[..., Any])

# Same logger name as before the move, so log filters and caplog keep working.
logger = logging.getLogger("hermes_cli.config")


def _env_ref_lookup(name: str) -> Optional[str]:
    """Resolve the env var behind a ``${VAR}`` / ``${env:VAR}`` ref — plain ``os.environ`` outside
    a profile secret scope (legacy behavior for the default profile).
    Inside a scope (a multiplexed gateway turn, a secondary profile's config load, a cron job) the read goes
    through ``agent.secret_scope.get_secret``: under multiplexing a miss is a miss, never another profile's
    ``os.environ`` value (#84079). Unscoped under multiplexing, a served profile's ref (home override naming
    another home: cron recovery, log routing, sqlite settings) takes that profile's own value, and a name it
    does not hold stays unexpanded like ``get_secret`` fails closed, never the launch value (#133044, #141266).
    Globals still read ``os.environ``."""
    ss = sys.modules.get("agent.secret_scope")
    if ss is None or ss.current_secret_scope() is None:
        if ss is not None and ss.is_multiplex_active() and not ss._is_global_env(name) and (
                ss.override_names_routed_home()):
            return ss.override_home_secret(name)
        return os.environ.get(name)
    return ss.get_secret(name)


def one_override_scope_per_read(read: _F) -> _F:
    """Run a whole config read (expansion, env snapshot, cache-hit check) under one
    ``override_scope_read``: a served profile's secret scope is built once per read, not per ref."""

    @functools.wraps(read)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ss = sys.modules.get("agent.secret_scope")
        with ss.override_scope_read() if ss is not None else nullcontext():
            return read(*args, **kwargs)

    return cast(_F, wrapper)


_ENV_REF_RE = re.compile(r"\${([^}]+)}")


def _env_expand_match(m: re.Match) -> str:
    """Expand one ``${VAR}`` (legacy bare name) or ``${env:VAR}`` (Cursor-style SecretRef).
    Other SecretRef sources (``file:``, ``bitwarden:``, ``vault:``...) are NOT resolved here:
    external backends inject their values into the environment at startup (the ``secrets:``
    block), so a config ref only ever needs the env shape. Unresolved refs stay verbatim so
    callers can detect them."""
    raw = m.group(0)
    inner = m.group(1).strip()
    name = _env_ref_var_name(inner)
    if name is None:
        if not inner.startswith("env:") and _is_non_env_secret_ref(inner):
            logger.warning(
                "Config ref %r uses source %r which is not resolvable in "
                "config.yaml — external secret sources inject env vars at "
                "startup, so reference the variable as ${env:NAME} instead",
                raw, inner.split(":", 1)[0])
        return raw  # non-env source, or empty ``${env:}``
    val = _env_ref_lookup(name)
    if val is not None:
        return val
    if inner.startswith("env:"):
        logger.warning(
            "Config ref %r: %s is not set (check ~/.hermes/.env); "
            "keeping the literal placeholder", raw, name)
    return raw


def _is_non_env_secret_ref(ref: str) -> bool:
    """True for a SecretRef body with a non-``env`` source (``bitwarden:FOO``, ``vault:...``)."""
    return ":" in ref and re.match(r"^[a-z][a-z0-9_-]*:", ref) is not None


def _env_ref_var_name(ref: str) -> Optional[str]:
    """Env-var name a ``${...}`` body reads, or None for a non-env source / empty ``env:``."""
    ref = ref.strip()
    if ref.startswith("env:"):
        return ref[len("env:"):].strip() or None
    if _is_non_env_secret_ref(ref):
        return None
    return ref


# ``${VAR}`` not preceded by ``$``: ``$${VAR}`` is the MCP stdio-args deferral escape.
_UNESCAPED_ENV_REF_RE = re.compile(r"(?<!\$)\${([^}]+)}")


def _expand_mcp_server_env_vars(server: dict[str, Any]) -> dict[str, Any]:
    """Expand one MCP server config, deferring escaped ``$${VAR}`` refs in ``args``."""
    return {k: _expand_env_vars(v, preserve_escaped=k == "args") for k, v in server.items()}


def _expand_env_vars(obj, *, preserve_escaped: bool = False):
    """Recursively expand ``${VAR}`` / ``${env:VAR}`` in string values (keys/non-strings untouched).
    MCP stdio ``args`` preserve ``$${VAR}`` for the child process; elsewhere it keeps legacy
    interpolation."""
    if isinstance(obj, str):
        pattern = _UNESCAPED_ENV_REF_RE if preserve_escaped else _ENV_REF_RE
        return pattern.sub(_env_expand_match, obj)
    if isinstance(obj, dict):
        return {
            k: ({n: _expand_mcp_server_env_vars(sv) if isinstance(sv, dict) else _expand_env_vars(sv)
                 for n, sv in v.items()}
                if k == "mcp_servers" and isinstance(v, dict)
                else _expand_env_vars(v, preserve_escaped=preserve_escaped))
            for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(item, preserve_escaped=preserve_escaped) for item in obj]
    return obj
