"""Where a config ``${VAR}`` / ``${env:VAR}`` reference takes its value, and how it is expanded.

Profile secret scopes and multiplexing live in ``agent.secret_scope``, which the installer's tail
does not ship. A process that never loaded it has no scope bound and is not multiplexed, so its
refs read ``os.environ`` without importing it.

:func:`expand_env_refs` is the expansion itself as a value function: the lookup and the handling
of notes (unset refs, non-env sources) are the caller's. ``hermes_cli.config._expand_env_vars``
passes ``_env_ref_lookup`` and logs the notes; the config observer passes a captured env view and
keeps the notes as diagnostics.
"""

from __future__ import annotations

import functools
import os
import re
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Optional, TypeVar, cast

_F = TypeVar("_F", bound=Callable[..., Any])

_ENV_REF_RE = re.compile(r"\${([^}]+)}")


@dataclass(frozen=True)
class EnvRefNote:
    """One ref :func:`expand_env_refs` left verbatim: ``unset`` (``${env:NAME}`` with no value),
    ``unset_bare`` (``${NAME}`` with no value) or ``non_env_source`` (``${vault:...}``). ``raw`` and
    ``detail`` (the name, or the source) come from the document: never put them in public output."""

    kind: Literal["unset", "unset_bare", "non_env_source"]
    raw: str
    detail: str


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


def _expand_match(m: re.Match, lookup: Callable[[str], Optional[str]],
                  on_note: Callable[[EnvRefNote], None]) -> str:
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
            on_note(EnvRefNote("non_env_source", raw, inner.split(":", 1)[0]))
        return raw  # non-env source, or empty ``${env:}``
    val = lookup(name)
    if val is not None:
        return val
    on_note(EnvRefNote("unset" if inner.startswith("env:") else "unset_bare", raw, name))
    return raw


def expand_env_refs(obj: Any, lookup: Callable[[str], Optional[str]],
                    on_note: Callable[[EnvRefNote], None]) -> Any:
    """Recursively expand ``${VAR}`` / ``${env:VAR}`` in string values of dicts and lists (keys,
    tuples, sets and non-strings untouched) through *lookup*; every ref left verbatim is reported
    to *on_note* in document order, at the point it is met."""
    if isinstance(obj, str):
        return _ENV_REF_RE.sub(lambda m: _expand_match(m, lookup, on_note), obj)
    if isinstance(obj, dict):
        return {k: expand_env_refs(v, lookup, on_note) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env_refs(item, lookup, on_note) for item in obj]
    return obj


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


def env_ref_view(process_env: Mapping[str, str], scoped_env: Optional[Mapping[str, str]], *, routed: bool,
                 global_name: Callable[[str], bool]) -> Mapping[str, str]:
    """A private read-only view of what ``_env_ref_lookup`` resolves, built from values the owner already
    copied: a global name reads the process env; a name the bound scope holds reads the scope; a scoped miss
    of a routed profile stays a miss; otherwise (launch / single-profile / unscoped) the process env. The
    names are the union of both copies' keys; a name without a value is absent."""
    scoped = scoped_env if scoped_env is not None else {}
    view: dict[str, str] = {}
    for name in set(process_env) | set(scoped):
        if global_name(name):
            value = process_env.get(name)
        elif name in scoped:
            value = scoped[name]
        else:
            value = None if routed else process_env.get(name)
        if value is not None:
            view[name] = value
    return MappingProxyType(view)


def one_override_scope_per_read(read: _F) -> _F:
    """Run a whole config read (expansion, env snapshot, cache-hit check) under one
    ``override_scope_read``: a served profile's secret scope is built once per read, not per ref."""

    @functools.wraps(read)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ss = sys.modules.get("agent.secret_scope")
        with ss.override_scope_read() if ss is not None else nullcontext():
            return read(*args, **kwargs)

    return cast(_F, wrapper)
