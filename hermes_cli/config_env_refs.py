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
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, TypeVar, cast
from hermes_cli.profile_env import is_global_env

# Logger name parity with the origin module: the unresolved-ref warnings stay under "hermes_cli.config".
logger = logging.getLogger("hermes_cli.config")

_F = TypeVar("_F", bound=Callable[..., Any])
_ENV_REF_RE = re.compile(r"\${([^}]+)}")
_STAGED_ENVIRON: ContextVar[Optional[Mapping[str, str]]] = ContextVar("hermes_staged_environ", default=None)
# Homes whose last dotenv load intentionally skipped external secret sources (e.g.
# load_hermes_dotenv(..., load_external_secrets=False)); cleared once sources apply or reset.
_EXTERNAL_SECRETS_SKIPPED_HOMES: set[str] = set()


def _home_key(home: str | os.PathLike) -> str:
    from hermes_constants import hermes_home_key

    return hermes_home_key(Path(home))


def mark_external_secrets_skipped(home: str | os.PathLike) -> None:
    """Record that *home* intentionally skipped loading external secret sources."""
    _EXTERNAL_SECRETS_SKIPPED_HOMES.add(_home_key(home))


def clear_external_secrets_skipped(home: str | os.PathLike | None = None) -> None:
    """Clear the skipped-external-secrets mark for *home* (or every home when None)."""
    if home is None:
        _EXTERNAL_SECRETS_SKIPPED_HOMES.clear()
        return
    _EXTERNAL_SECRETS_SKIPPED_HOMES.discard(_home_key(home))


def unresolved_env_ref_warnings_suppressed() -> bool:
    """True on paths that never loaded dotenv or secret sources (e.g. ``hermes --version``)."""
    sf = sys.modules.get("hermes_cli._startup_fast")
    return bool(sf is not None and sf._FAST_VERSION_ACTIVE.get())


def external_secrets_skipped(home: Optional[Path] = None) -> bool:
    """True when the process or *home* deliberately skipped loading external secret sources."""
    from hermes_cli import _early_recovery

    if _early_recovery._should_skip_external_secret_sources():
        return True
    if not _EXTERNAL_SECRETS_SKIPPED_HOMES:
        return False
    if home is None:
        from hermes_constants import get_hermes_home

        home = get_hermes_home()
    return _home_key(home) in _EXTERNAL_SECRETS_SKIPPED_HOMES


def skipped_secret_source_coverage(obj: Any) -> tuple[bool, frozenset[str]]:
    """Return ``(has_bulk_source, mapped_env_names)`` for enabled entries in ``obj['secrets']``.

    Used only when external secret sources were deliberately skipped so refs backed by those
    skipped sources do not emit false missing-var warnings (#174080).
    """
    if not isinstance(obj, Mapping):
        return False, frozenset()
    secrets = obj.get("secrets")
    if not isinstance(secrets, Mapping):
        return False, frozenset()
    has_bulk = False
    mapped: set[str] = set()
    for entry in secrets.values():
        if not isinstance(entry, Mapping) or entry.get("enabled") is not True:
            continue
        env_map = entry.get("env")
        if isinstance(env_map, Mapping):
            mapped.update(k for k in env_map if isinstance(k, str))
        else:
            has_bulk = True
    return has_bulk, frozenset(mapped)


def env_ref_warning_policy(obj: Any, home: Optional[Path] = None) -> tuple[bool, frozenset[str]]:
    """Return ``(quiet_all, quiet_names)`` for unresolved ``${env:VAR}`` warnings during expansion."""
    if unresolved_env_ref_warnings_suppressed():
        return True, frozenset()
    if external_secrets_skipped(home):
        return skipped_secret_source_coverage(obj)
    return False, frozenset()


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


def _env_expand_match(
    m: re.Match,
    *,
    quiet_all: bool = False,
    quiet_names: frozenset[str] = frozenset(),
) -> str:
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
        if quiet_all or name in quiet_names:
            logger.debug(
                "Config ref %r: %s is not set (secret sources skipped); "
                "keeping the literal placeholder", raw, name)
        else:
            from hermes_constants import display_hermes_home

            logger.warning(
                "Config ref %r: %s is not set (check %s/.env); "
                "keeping the literal placeholder", raw, name, display_hermes_home())
    return raw


def _expand_node(obj: Any, *, quiet_all: bool, quiet_names: frozenset[str]) -> Any:
    if isinstance(obj, str):
        return _ENV_REF_RE.sub(
            lambda m: _env_expand_match(m, quiet_all=quiet_all, quiet_names=quiet_names), obj
        )
    if isinstance(obj, dict):
        return {k: _expand_node(v, quiet_all=quiet_all, quiet_names=quiet_names) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_node(item, quiet_all=quiet_all, quiet_names=quiet_names) for item in obj]
    return obj


def _expand_env_vars(obj: Any, *, home: Optional[Path] = None) -> Any:
    """Recursively expand ``${VAR}`` / ``${env:VAR}`` in string values (keys/non-strings untouched)."""
    quiet_all, quiet_names = env_ref_warning_policy(obj, home)
    return _expand_node(obj, quiet_all=quiet_all, quiet_names=quiet_names)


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
