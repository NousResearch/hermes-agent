"""Ownership markers of the YAML -> env bridge (``gateway.platforms._shared.yaml_env_setter``).

Stdlib only: the subprocess env builders (``terminal_backends.local``) read these on the
post-update restart path, which must import nothing heavy (``hermes_cli.update_cmd_commit``), and
``launch_secret_scope`` follows them from a remote config backend's cold token fetch, where importing
``gateway.platforms`` would read config.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Optional

BRIDGED_ENV_MARKER_PREFIX = "HERMES_BRIDGED_"
# Held for a whole bridging load (``gateway.platforms._shared.yaml_env_refresh``): its writes publish all-or-nothing.
#
# Lock order: a load may wait for plugin discovery while it holds this (it discovers plugins and imports their
# adapters), so code that runs under the discovery lock must never wait here for a load. The two deadlocked
# the gateway otherwise (#168172). Readers take it with :func:`acquire_unless_loading`.
YAML_ENV_LOCK = threading.RLock()
# ``(os.environ, bridged allow-all grant)`` as they were before the load in progress wrote anything; None
# between loads. Set and cleared by ``yaml_env_transaction`` while it holds the lock.
_pre_load_env: Optional[tuple[dict[str, str], Optional[str]]] = None
# Only publication and standalone value/marker pairs use this lock. Never
# acquire YAML, dotenv, profile or discovery locks from inside it.
BRIDGE_PUBLICATION = threading.Lock()
_revision = 0
_pending: dict[str, tuple[Optional[str], Optional[str]]] = {}
_READ_VIEW = threading.local()


@dataclass(frozen=True)
class BridgeGrant:
    """Grant paired with the lists just read. A captured absence must not trigger another lookup."""
    value: Optional[str]


@contextlib.contextmanager
def bridge_change():
    """Invalidate candidates even if a rollback restores exactly the same values."""
    global _revision
    with BRIDGE_PUBLICATION:
        try:
            yield
        finally:
            _revision += 1


def set_pre_load_env(state: Optional[tuple[dict[str, str], Optional[str]]],
                     prior: Optional[dict[str, tuple[Optional[str], Optional[str]]]] = None) -> None:
    global _pre_load_env, _pending
    with bridge_change():
        _pre_load_env = state
        _pending = prior if prior is not None else {}


def bridge_revision() -> int:
    return _revision


def copy_process_env() -> dict[str, str]:
    """Skip keys removed between enumeration and lookup. Callers coordinate bridge writes."""
    return {key: value for key in os.environ if (value := os.environ.get(key)) is not None}


def canonical_env_key(name: str) -> str:
    """Match ``os.environ``'s key spelling (case-folded on Windows)."""
    return os.environ.decodekey(os.environ.encodekey(name))


# Seqlock ordering invariant for lock-free committed-env snapshots:
# - Writer side: journal ``load.prior`` (aliased by ``_pending``) under ``BRIDGE_PUBLICATION``
#   BEFORE mutating ``os.environ``; non-transactional writes hold ``BRIDGE_PUBLICATION`` across
#   their writes and bump ``_revision`` before release (via ``bridge_change``).
# - Reader side: sample ``_revision``, copy ``os.environ`` BEFORE ``_pending.copy()``, then
#   verify ``_revision`` under ``BRIDGE_PUBLICATION`` (yielding with ``time.sleep(0)`` on
#   mismatch). Because ``_pending`` is snapshotted after ``os.environ``, any uncommitted write
#   observed in ``env`` is guaranteed to have its pre-transaction prior present in ``_pending``
#   unless a commit/rollback bumped ``_revision`` and invalidated the candidate.
def prepare_launch_env() -> tuple[int, dict[str, str]]:
    """Read without waiting for a YAML writer that may need this thread.

    Each write journals the old pair first. Restore only these names in the
    candidate so unrelated dotenv updates during the transaction survive.
    """
    revision = _revision
    env = copy_process_env()
    for name, pair in _pending.copy().items():
        for key, value in zip((name, BRIDGED_ENV_MARKER_PREFIX + name), pair):
            key = canonical_env_key(key)
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
    return revision, env


def _committed_allow_all_grant(candidate: dict[str, str]) -> Optional[str]:
    """Committed ``GATEWAY_ALLOW_ALL_USERS`` grant paired with *candidate* (call under ``BRIDGE_PUBLICATION``)."""
    # prepare_launch_env restores pending writes even for the writer itself.
    # Match its snapshot rather than the writer's in-progress ownership flag.
    if _pre_load_env is not None:
        return _pre_load_env[1]
    loader = sys.modules.get("gateway.config_loader")
    if loader is not None and getattr(loader, "_BRIDGED_ALLOW_ALL_USERS", False):
        return candidate.get(canonical_env_key("GATEWAY_ALLOW_ALL_USERS"))
    return None


def committed_process_env_and_grant() -> tuple[dict[str, str], BridgeGrant]:
    """Snapshot ``os.environ`` and its paired committed allow-all grant without blocking on ``YAML_ENV_LOCK``."""
    while True:
        revision, candidate = prepare_launch_env()
        with BRIDGE_PUBLICATION:
            if revision == _revision:
                return candidate, BridgeGrant(_committed_allow_all_grant(candidate))
        time.sleep(0)


def committed_process_env() -> dict[str, str]:
    """Snapshot ``os.environ`` with in-progress YAML-bridge writes restored to their committed values,
    preserving unrelated operator/dotenv updates without blocking on ``YAML_ENV_LOCK``."""
    return committed_process_env_and_grant()[0]


@dataclass(frozen=True)
class _CommittedView:
    env: Mapping[str, str] = field(repr=False)  # holds every credential in the process env
    grant: BridgeGrant


def _current_view() -> Optional[_CommittedView]:
    return getattr(_READ_VIEW, "snapshot", None)


def current_committed_env() -> Optional[Mapping[str, str]]:
    """Active thread-local committed env view (nonblocking discovery load), or None."""
    view = _current_view()
    return view.env if view is not None else None


def current_committed_allow_all() -> Optional[BridgeGrant]:
    """An absent grant inside a view still belongs to that publication."""
    view = _current_view()
    return view.grant if view is not None else None


def committed_env_get(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read *name* from this thread's committed read view when active, else os.environ."""
    env = current_committed_env()
    if env is None:
        return os.environ.get(name, default)
    return env.get(canonical_env_key(name), default)


@contextlib.contextmanager
def committed_env_read_view():
    """Nested readers share the outer publication even if the writer finishes meanwhile."""
    view = _current_view()
    if view is not None:
        yield view.env
        return
    env, grant = committed_process_env_and_grant()
    view = _CommittedView(MappingProxyType(env), grant)
    _READ_VIEW.snapshot = view
    try:
        yield view.env
    finally:
        del _READ_VIEW.snapshot


def pre_load_env() -> Optional[tuple[dict[str, str], Optional[str]]]:
    """The state from before another thread's load in progress, None without one."""
    before = _pre_load_env
    return None if before is None or YAML_ENV_LOCK._is_owned() else before  # ty: ignore[missing-attribute] -- RLock has it since 3.2


def under_plugin_discovery() -> bool:
    """True when this thread holds a plugin discovery lock, or is a plugin-load worker whose parent holds one
    while it waits for the worker."""
    # Do not import the loader on startup or wait for an import in progress.
    check = getattr(sys.modules.get("hermes_cli.plugins_loader"), "in_plugin_discovery", None)
    return check is not None and check()


def acquire_unless_loading() -> Optional[tuple[dict[str, str], Optional[str]]]:
    """Take ``YAML_ENV_LOCK`` and return None, or, when another thread's load keeps it, return the state
    from before that load without taking the lock. Every other hold is a few env reads or writes."""
    if not under_plugin_discovery():
        # Ordinary readers must observe a revocation even when the load is unusually slow.
        YAML_ENV_LOCK.acquire()
        return None
    # Only discovery participants can form the reverse edge. Check for a published snapshot
    # immediately. The short retry covers the gap between lock acquisition and publication.
    while not YAML_ENV_LOCK.acquire(blocking=False):
        before = _pre_load_env
        if before is not None:
            return before
        if YAML_ENV_LOCK.acquire(timeout=0.01):
            break
    return None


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


def read_bridge_state() -> tuple[dict[str, str], BridgeGrant]:
    """Copy lists, ownership markers and grant from one publication."""
    from gateway.config_loader import bridged_allow_all_users

    # The writer may have committed since discovery started. Pairing live lists
    # with the pinned grant would construct a scope from two publications.
    view = _current_view()
    if view is not None:
        return dict(view.env), view.grant
    if acquire_unless_loading() is not None:
        # Not the copy from before the load: it would miss a .env or operator change made since.
        return committed_process_env_and_grant()
    try:
        return copy_process_env(), BridgeGrant(bridged_allow_all_users())
    finally:
        YAML_ENV_LOCK.release()


def follow_bridged_env(scope: dict) -> BridgeGrant:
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
    live, grant = read_bridge_state()
    # Revoke the grant BEFORE touching the lists: another thread of this body may read the mapping
    # mid-update, and "no list, grant still on" would admit any sender for that one lookup.
    if grant.value is None and "GATEWAY_ALLOW_ALL_USERS" not in live:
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
    return grant
