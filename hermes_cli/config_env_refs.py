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


def env_ref_scan_text(text: str) -> str:
    """The part of *text* a ``${...}`` ref can occupy: everything through its last ``}``.
    Nothing past the last ``}`` can match, and ``[^}]+`` scans to the end of the string from every
    unclosed ``${`` — quadratic on a long damaged value (#180418) — so callers run the regex on
    this prefix only and keep the rest verbatim."""
    return text[:text.rfind("}") + 1]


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
        head = env_ref_scan_text(obj)
        return _ENV_REF_RE.sub(_env_expand_match, head) + obj[len(head):]
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(item) for item in obj]
    return obj


def _coerce_ref_text(text: str, default: Any) -> Any:
    """*text* (what a whole-value ref resolved to) in the type of the setting whose default is
    *default*, as ``hermes config set`` would store it. Text ``config set`` would refuse stays text."""
    from hermes_cli.config_set_scalars import parse_setting_text
    from hermes_yaml import YAMLError

    try:
        value = parse_setting_text(text, default)
    except (YAMLError, ValueError, TypeError, RecursionError):  # an impossible date, absurd nesting
        return text
    if isinstance(default, bool) and value in (0, 1):  # ``X=1`` is on: some readers take a bool or a word, not 1
        return bool(value)
    return value if not isinstance(default, list) or isinstance(value, list) else text


def _type_whole_refs(raw: dict, expanded: dict, defaults: dict) -> None:
    for key, value in raw.items():
        if key not in defaults:
            continue
        default = defaults[key]
        if isinstance(value, dict):
            if isinstance(default, dict):
                _type_whole_refs(value, expanded[key], default)
        elif (isinstance(value, str) and expanded[key] != value and _ENV_REF_RE.fullmatch(value)
                and not isinstance(default, (str, dict))):  # a mapping may hold keys: refs go inside it, per entry
            typed = _coerce_ref_text(expanded[key], default)
            # "none" for a setting that ships unset (agent.max_turns) means unlimited; None would read as absent.
            expanded[key] = expanded[key] if typed is None and default is None else typed


def expand_config_refs(config: Any) -> Any:
    """:func:`_expand_env_vars` for a WHOLE config mapping (dotted paths line up with
    ``DEFAULT_CONFIG``): a setting whose entire value is one resolved ref also takes the setting's
    type, so ``checkpoints.enabled: ${X}`` with ``X=false`` is off, not the truthy string "false".
    String settings, paths without a default, mappings, mixed text and unresolved refs stay text."""
    expanded = _expand_env_vars(config)
    if isinstance(config, dict) and _has_whole_ref(config):  # a malformed root is the caller's to refuse
        from hermes_cli.config_defaults import DEFAULT_CONFIG

        _type_whole_refs(config, expanded, DEFAULT_CONFIG)
    return expanded


def _has_whole_ref(node: dict) -> bool:
    return any(_has_whole_ref(v) if isinstance(v, dict) else isinstance(v, str) and _ENV_REF_RE.fullmatch(v)
               for v in node.values())


def typed_ref_unchanged(current: Any, raw: Any, loaded: Any) -> bool:
    """Whether the non-string *current* is still the typed value of the whole-value ref *raw*: what
    the last load gave (*loaded*), or what the ref gives now. ``save_config`` then keeps the ref."""
    if isinstance(current, str) or not isinstance(raw, str) or not _ENV_REF_RE.fullmatch(raw):
        return False
    text = _expand_env_vars(raw)
    now = text if text == raw else _coerce_ref_text(text, current)
    # A missing *loaded* is None too, so None only counts through *now*. True is not 1; 1.0 is 1.
    return any(isinstance(seen, bool) == isinstance(current, bool) and seen == current
               for seen in (now, *(() if loaded is None else (loaded,))))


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
    """Restore each row from the raw row it came from: unchanged rows first, then moved ones. A row that was
    also edited takes the unclaimed raw row that restores the most references, its own position on a tie."""
    expanded = _expand_env_vars(raw)
    source = {i: i for i, (item, row) in enumerate(zip(current, expanded)) if item == row}
    unused = [j for j in range(len(raw)) if j not in source]
    for i, item in enumerate(current):
        if i not in source and (moved := next((j for j in unused if item == expanded[j]), None)) is not None:
            source[i] = moved
            unused.remove(moved)

    def restored(i, j):
        # A loaded value only describes the raw row at its own index.
        old = loaded[i] if i == j and isinstance(loaded, list) and i < len(loaded) else None
        return restore(current[i], raw[j], old) if j < len(raw) else current[i]

    result = []
    for i in range(len(current)):
        if i not in source:
            source[i] = max((i, *(j for j in unused if j != i)),
                            key=lambda j: len(_ENV_REF_RE.findall(str(restored(i, j)))))
            if source[i] in unused:
                unused.remove(source[i])
        result.append(restored(i, source[i]))
    return result


def with_legacy_fallback_rows(raw, current):
    """*raw* with every fallback row *current* keeps under ``fallback_providers`` listed there too: ``hermes
    fallback`` folds the legacy ``fallback_model`` into that list, where its references would not be found."""
    if not isinstance(current.get("fallback_providers"), list):
        return raw
    keys = ("fallback_providers",) if "fallback_model" in current else ("fallback_providers", "fallback_model")
    rows = [row for key in keys if (value := raw.get(key))
            for row in (value if isinstance(value, list) else [value])]
    return {**raw, "fallback_providers": rows}
