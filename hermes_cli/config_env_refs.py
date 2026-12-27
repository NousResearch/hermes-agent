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
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, Callable, Iterator, Mapping, Optional, TypeVar, cast
from hermes_cli.profile_env import is_global_env

# Logger name parity with the origin module: the unresolved-ref warnings stay under "hermes_cli.config".
logger = logging.getLogger("hermes_cli.config")

_F = TypeVar("_F", bound=Callable[..., Any])
_STAGED_ENVIRON: ContextVar[Optional[Mapping[str, str]]] = ContextVar("hermes_staged_environ", default=None)


def process_env_key(name: str) -> str:
    """Use the live environment's key codec for detached snapshots (uppercase on Windows)."""
    env = os.environ
    encode, decode = getattr(env, "encodekey", None), getattr(env, "decodekey", None)
    return decode(encode(name)) if encode is not None and decode is not None else name


@contextmanager
def refs_read_from(env: Mapping[str, str]) -> Iterator[None]:
    """Resolve unscoped refs on this context against *env* instead of ``os.environ``: ``reload_env``
    settles config.yaml's terminal settings on the env it is about to publish, so a ref to a ``.env``
    value it just changed must read the new value, not the one still live."""
    token = _STAGED_ENVIRON.set(env)
    try:
        yield
    finally:
        _STAGED_ENVIRON.reset(token)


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
        if ss is not None and ss.is_multiplex_active() and not is_global_env(name) and (
                ss.override_names_routed_home()):
            return ss.override_home_secret(name)
        staged = _STAGED_ENVIRON.get()
        return os.environ.get(name) if staged is None else staged.get(process_env_key(name))
    return ss.get_secret(name)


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


def _expand_env_vars(obj):
    """Recursively expand ``${VAR}`` / ``${env:VAR}`` in string values (keys/non-strings untouched)."""
    if isinstance(obj, str):
        return _ENV_REF_RE.sub(_env_expand_match, obj)
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(item) for item in obj]
    return obj


def env_snapshot_current(snapshot: Mapping[str, Any]) -> bool:
    """Whether every ``${VAR}`` recorded in *snapshot* still resolves to the same value."""
    return all(_env_ref_lookup(k) == v for k, v in snapshot.items())


def one_override_scope_per_read(read: _F) -> _F:
    """Run a whole config read (expansion, env snapshot, cache-hit check) under one
    ``override_scope_read``: a served profile's secret scope is built once per read, not per ref."""

    @functools.wraps(read)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ss = sys.modules.get("agent.secret_scope")
        with ss.override_scope_read() if ss is not None else nullcontext():
            return read(*args, **kwargs)

    return cast(_F, wrapper)


def _preserve_env_ref_list(current, raw, loaded, restore):
    """Restore each row from the raw row it came from: unchanged rows first, then moved ones, then by position."""
    expanded = _expand_env_vars(raw)
    fixed = {i for i, (item, row) in enumerate(zip(current, expanded)) if item == row}
    unused = [j for j in range(len(raw)) if j not in fixed]
    result = []
    for i, item in enumerate(current):
        j = i
        if i not in fixed:
            candidates = [k for k in unused if item == expanded[k]]
            if candidates:
                j = candidates[0]
                unused.remove(j)
        # A loaded value only describes the raw row at its own index.
        old = loaded[i] if i == j and isinstance(loaded, list) and i < len(loaded) else None
        result.append(restore(item, raw[j], old) if j < len(raw) else item)
    return result
