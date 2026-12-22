"""Ownership markers of the YAML -> env bridge (``gateway.platforms._shared.yaml_env_setter``).

Stdlib only: the subprocess env builders (``terminal_backends.local``) read these on the
post-update restart path, which must import nothing heavy (``hermes_cli.update_cmd_commit``), and
``launch_secret_scope`` follows them from a remote config backend's cold token fetch, where importing
``gateway.platforms`` would read config.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import os
import threading
from collections.abc import Iterator
from typing import Any, Optional

BRIDGED_ENV_MARKER_PREFIX = "HERMES_BRIDGED_"
# Held for a whole bridging load (``gateway.platforms._shared.yaml_env_refresh``): its writes publish all-or-nothing.
YAML_ENV_LOCK = threading.RLock()


def bridged_env_digest(value: Optional[str]) -> Optional[str]:
    """What a marker stores for *value* (None stays None, so an unset name never matches)."""
    return None if value is None else "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def bridged_text(value: Any) -> str:
    """The text the bridge exports for a YAML *value* (lists comma-joined)."""
    return ",".join(str(v) for v in value) if isinstance(value, list) else str(value)


def check_bridged_env(name: str, value: Any) -> None:
    """Raise what ``yaml_env_setter``'s writes of *value* to *name* and its marker would, exporting
    nothing: the same text and marker digest, encoded as ``os.environ`` encodes them, then ``putenv``'s
    checks (a NUL in a name or value, an empty name or one with ``=``). ``set_env`` runs it before any
    early return, so whether a YAML value fails the load does not depend on this process's environment;
    the read-only watchdog reader runs it in place of ``set_env``, here so that reader imports no
    ``gateway.platforms`` (which reads config in the active home, another account's for a system unit)."""
    if value is None:
        return
    bridged = bridged_text(value)
    for key, text in ((name, bridged), (BRIDGED_ENV_MARKER_PREFIX + name, bridged_env_digest(bridged) or "")):
        # os.environ's own encoding (bytes on POSIX, str on Windows); latin-1 maps each byte 1:1.
        encoded_key, encoded = (raw.decode("latin-1") if isinstance(raw, bytes) else raw
                                for raw in (os.environ.encodekey(key), os.environ.encodevalue(text)))
        if "\0" in encoded_key or "\0" in encoded:
            raise ValueError("embedded null byte")
        if not encoded_key or "=" in encoded_key:
            raise ValueError("illegal environment variable name")


def drop_bridge_markers(env: dict) -> dict:
    """Remove every marker from a child env, and with it each value the bridge owns (the value still
    equals its marker's digest). A marker-less bridged value reads as operator-set to the next
    gateway started from that env, which would then keep it over an edited ``config.yaml``; without
    the value the child re-derives it from its own YAML. An unmatched value stays (the operator's)."""
    markers = [key for key in env if key.upper().startswith(BRIDGED_ENV_MARKER_PREFIX)]
    for key in markers:
        name = key[len(BRIDGED_ENV_MARKER_PREFIX):]
        if name and bridged_env_digest(env.get(name)) == env[key]:
            env.pop(name, None)
    for key in markers:
        del env[key]
    return env


def follow_bridged_env(scope: dict) -> None:
    """Bring a launch-profile secret mapping's YAML-bridged values up to the bridge's current ones.

    The mapping starts from the env frozen at activation, which holds the bridged lists of THAT moment;
    the bridge keeps refreshing ``os.environ`` from the launch profile's config.yaml afterwards. Only a
    value the bridge owns in the mapping (its marker's digest matches) or a name the mapping lacks
    follows: it takes the live bridge-owned value, or is dropped when the bridge retracted it (name
    and marker both gone). Any other live state (a value another writer put there) keeps the frozen
    value, and a frozen operator value (systemd, ``op run``) is never replaced from the live env; the
    caller applies ``.env`` and secret sources over this.
    ``allow_all_users`` is bridged without a marker: a frozen grant the live env no longer holds was
    revoked (only the bridge clears it); a live one reaches the mapping via the secret snapshot's allow-all layer
    (``hermes_cli.secret_snapshot``)."""
    from gateway.config_loader import bridged_allow_all_users

    with YAML_ENV_LOCK:  # a load in progress is published all-or-nothing: never read its partial writes
        live = dict(os.environ)
        grant = bridged_allow_all_users()
    # Revoke the grant BEFORE touching the lists: another thread of this body may read the mapping
    # mid-update, and "no list, grant still on" would admit any sender for that one lookup.
    if grant is None and "GATEWAY_ALLOW_ALL_USERS" not in live:
        scope.pop("GATEWAY_ALLOW_ALL_USERS", None)
    prefix = BRIDGED_ENV_MARKER_PREFIX
    names = {key[len(prefix):] for key in (*scope, *live) if key.startswith(prefix) and key != prefix}
    retracted = []
    for name in sorted(names):  # deterministic, not hash-seed order
        marker = prefix + name
        if name in scope and bridged_env_digest(scope[name]) != scope.get(marker):
            continue
        if live.get(marker) is not None and bridged_env_digest(live.get(name)) == live[marker]:
            scope[name], scope[marker] = live[name], live[marker]
        elif name not in live and marker not in live:  # retracted: only the bridge removes both
            retracted.append((name, marker))
    # Every new list lands before any old one goes: an edit moving users from one list to another
    # never shows a reader "no list at all", which a still-on grant would turn into admit-all.
    for name, marker in retracted:
        scope.pop(name, None)
        scope.pop(marker, None)


# --------------------------------------------------------------------------- skipped-bridge shadow
# A load that may not write ``os.environ`` (a multiplexed secondary's scope, or another home's load:
# ``bridge_env_skipped``) still runs every hook's ``set_env``. The launch profile's env-only readers see
# what those writes would have exported; without a record of them a secondary's env-only readers see
# nothing, so a root-level ``reply_to_mode`` or a YAML allowlist works on the launch profile and is
# silently dropped on a secondary. The shadow keeps, per home, exactly what its last load would have
# bridged, and the scope-aware readers consult it after a scope miss: the profile's own ``.env`` and
# secret sources still win, as an operator value wins over the bridge on the launch profile.
# The process's own home is never recorded: its bridge writes ``os.environ`` itself.

_SKIPPED_BRIDGE: dict[str, dict[str, str]] = {}  # home key -> {ENV_NAME: bridged text}


class _ShadowLoad:
    __slots__ = ("aborted", "failed", "home", "values")

    def __init__(self, home: str) -> None:
        self.home = home
        self.values: dict[str, str] = {}
        self.failed = False  # a hook/discovery failure: publish writes, retract nothing (as the bridge does)
        self.aborted = False  # the load fell back to an env-only config: publish nothing


_SHADOW_LOAD: contextvars.ContextVar[Optional[_ShadowLoad]] = contextvars.ContextVar("_SHADOW_LOAD", default=None)


def _home_key(home: Any = None) -> Optional[str]:
    """*home*'s key (default: the active home), or None for the process's own home."""
    from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key
    key = hermes_home_key(get_hermes_home() if home is None else home)
    return None if key == hermes_home_key(get_routing_process_hermes_home()) else key


@contextlib.contextmanager
def skipped_bridge_load(home: Any = None) -> Iterator[None]:
    """Record one skipped-bridge load of *home* and publish it as that home's shadow when it completes.
    A nested load joins the outer one; a load that raises keeps the last good shadow."""
    if _SHADOW_LOAD.get() is not None:
        yield
        return
    key = _home_key(home)
    if key is None:
        yield
        return
    load = _ShadowLoad(key)
    token = _SHADOW_LOAD.set(load)
    try:
        yield
    finally:
        _SHADOW_LOAD.reset(token)
    if load.aborted:
        return
    with YAML_ENV_LOCK:
        values = {**_SKIPPED_BRIDGE.get(key, {}), **load.values} if load.failed else load.values
        _SKIPPED_BRIDGE[key] = values


def record_skipped_bridge(name: str, value: Any, *, fallback: bool = False) -> None:
    """``set_env``'s skipped write of *value* to *name*. ``fallback`` keeps an earlier write this load,
    as the bridge's ``seen`` set does."""
    load = _SHADOW_LOAD.get()
    if load is None or value is None or (fallback and name in load.values):
        return
    load.values[name] = bridged_text(value)


def mark_skipped_bridge_load(*, aborted: bool) -> None:
    """The bridge's ``cancel_yaml_env_refresh`` (``aborted=False``) / ``abort_yaml_env_refresh``."""
    load = _SHADOW_LOAD.get()
    if load is not None:
        load.failed = True
        load.aborted = load.aborted or aborted


def skipped_bridge_value(name: str) -> Optional[str]:
    """What the active home's YAML bridge would have exported to *name* (None: nothing, or the active
    home is the process's own). During a load this is that load's own record."""
    load = _SHADOW_LOAD.get()
    key = _home_key()
    if key is None:
        return None
    published = _SKIPPED_BRIDGE.get(key, {})
    if load is None or load.home != key or load.aborted:
        return published.get(name)  # an aborted load's writes were rolled back: the last good ones stand
    if name in load.values or not load.failed:
        return load.values.get(name)
    return published.get(name)  # a partial load retracts nothing
