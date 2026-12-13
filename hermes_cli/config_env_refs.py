"""Where a config ``${VAR}`` / ``${env:VAR}`` reference takes its value.

Profile secret scopes and multiplexing live in ``agent.secret_scope``, which the installer's tail
does not ship. A process that never loaded it has no scope bound and is not multiplexed, so its
refs read ``os.environ`` without importing it.
"""

from __future__ import annotations

import copy
import functools
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator, Mapping, Optional, TypeVar, cast
from hermes_cli.profile_env import is_global_env

_F = TypeVar("_F", bound=Callable[..., Any])
_STAGED_ENVIRON: ContextVar[Optional[Mapping[str, str]]] = ContextVar("hermes_staged_environ", default=None)
_IMMUTABLE_CONFIG_TYPES = (str, int, float, bool, bytes)
_OS_ENVIRON_TYPE = type(os.environ)


class EnvRefSnapshot(dict):
    """Snapshot of ``${VAR}`` values with a lazily cached ``(missing_keys, present_items)`` split.

    Behaves as an ordinary ``dict`` while letting :func:`env_ref_snapshot_matches` verify hundreds
    of unset env refs in a single C-level ``frozenset.isdisjoint(os.environ)`` check. Any mutation
    invalidates the split so in-place edits never read stale keys.
    """

    __slots__ = ("_split",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._split: Optional[tuple[frozenset[str], tuple[tuple[str, str], ...]]] = None

    def __setitem__(self, key: Any, value: Any) -> None:
        self._split = None
        super().__setitem__(key, value)

    def __delitem__(self, key: Any) -> None:
        self._split = None
        super().__delitem__(key)

    def clear(self) -> None:
        self._split = None
        super().clear()

    def pop(self, *args: Any) -> Any:
        self._split = None
        return super().pop(*args)

    def popitem(self) -> Any:
        self._split = None
        return super().popitem()

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key not in self:
            self._split = None
        return super().setdefault(key, default)

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._split = None
        super().update(*args, **kwargs)

    def __ior__(self, other: Any) -> EnvRefSnapshot:
        self._split = None
        return super().__ior__(other)

    def split_missing_present(self) -> tuple[frozenset[str], tuple[tuple[str, str], ...]]:
        split = self._split
        if split is None:
            missing: list[str] = []
            present: list[tuple[str, str]] = []
            for k, v in self.items():
                if v is None:
                    missing.append(k)
                else:
                    present.append((k, v))
            split = (frozenset(missing), tuple(present))
            self._split = split
        return split


def clone_config_data(obj: Any) -> Any:
    """Fast deep copy for parsed YAML/JSON config trees, matching ``copy.deepcopy`` semantics.

    Plain ``dict``/``list``/``tuple`` containers and immutable scalars bypass ``copy.deepcopy``'s
    id-keyed memo machinery (~15x faster on large configs); dict subclasses (``FailedConfigRead``,
    ``EmptyConfigRead``) and arbitrary objects fall back to ``copy.deepcopy`` verbatim.
    """
    t = type(obj)
    if obj is None or t in _IMMUTABLE_CONFIG_TYPES:
        return obj
    if t is dict:
        return {k: clone_config_data(v) for k, v in obj.items()}
    if t is list:
        return [clone_config_data(v) for v in obj]
    if t is tuple:
        return tuple(clone_config_data(v) for v in obj)
    return copy.deepcopy(obj)


def env_ref_snapshot_matches(snapshot: Mapping[str, Optional[str]]) -> bool:
    """True when every ``${VAR}`` recorded in *snapshot* still resolves to the same value.

    Hoists the per-read scope/multiplex/staged-env dispatch once outside the key loop so configs
    with hundreds of ``${VAR}`` references validate cache hits in microseconds instead of calling
    ``_env_ref_lookup`` per key.
    """
    if not snapshot:
        return True
    ss = sys.modules.get("agent.secret_scope")
    if ss is None or ss.current_secret_scope() is None:
        if ss is not None and ss.is_multiplex_active() and ss.override_names_routed_home():
            return all(_env_ref_lookup(k) == v for k, v in snapshot.items())
        staged = _STAGED_ENVIRON.get()
        if staged is None:
            env = os.environ
            # On POSIX, os._Environ keys are case-sensitive strings and values are never None,
            # so iterating the smaller of (missing refs, os.environ) is exact and avoids O(refs)
            # KeyError lookups when a config has hundreds of unset ${VAR} placeholders.
            if os.name != "nt" and isinstance(snapshot, EnvRefSnapshot) and type(env) is _OS_ENVIRON_TYPE:
                missing, present = snapshot.split_missing_present()
                if missing:
                    if len(missing) > len(env):
                        if not missing.isdisjoint(env):
                            return False
                    elif any(k in env for k in missing):
                        return False
                if not present:
                    return True
                env_get = env.get
                return all(env_get(k) == v for k, v in present)
            env_get = env.get
            return all(env_get(k) == v for k, v in snapshot.items())
        return all(staged.get(process_env_key(k)) == v for k, v in snapshot.items())
    get_secret = ss.get_secret
    return all(get_secret(k) == v for k, v in snapshot.items())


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


def env_snapshot_current(snapshot: Mapping[str, Any]) -> bool:
    """Whether every ``${VAR}`` recorded in *snapshot* still resolves to the same value."""
    return env_ref_snapshot_matches(snapshot)


def one_override_scope_per_read(read: _F) -> _F:
    """Run a whole config read (expansion, env snapshot, cache-hit check) under one
    ``override_scope_read``: a served profile's secret scope is built once per read, not per ref."""

    @functools.wraps(read)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ss = sys.modules.get("agent.secret_scope")
        if ss is None or not ss.is_multiplex_active():
            return read(*args, **kwargs)
        with ss.override_scope_read():
            return read(*args, **kwargs)

    return cast(_F, wrapper)
