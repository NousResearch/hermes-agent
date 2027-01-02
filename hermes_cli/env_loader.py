"""Helpers for loading Hermes .env files consistently across entrypoints."""

from __future__ import annotations

import codecs
import hashlib
import io
import itertools
import logging
import os
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

# Kept at module level on purpose: importing this module must fail when the dotenv install is
# wiped (#57828) so early recovery provably runs before third-party imports (test_early_recovery).
# The parser internals live in ``hermes_cli.dotenv_parser`` because gateway tests stub ``sys.modules["dotenv"]``.
import dotenv  # dotenv-reader: ok — #57828 early-recovery import sentinel
from hermes_cli.dotenv_parser import (
    decode_dotenv_bytes,
    dotenv_assigned,
    dotenv_has_quoted_name as _quoted_name,
    dotenv_multiline,
    parse_dotenv_bindings_text,
    parse_dotenv_file as _parse_dotenv_file,
    resolve_dotenv_assignments as _resolve_dotenv_assignments,
)
from home_retirement import on_retire
from hermes_constants import hermes_home_key, is_launch_only_env_key
from hermes_cli.left_core_migration import profile_env_names
from pm.environments import remember_inherited_path
from utils import atomic_replace, mkstemp_beside
from hermes_cli.config_env_refs import process_env_key, refs_read_from
from hermes_cli.profile_env import global_env_snapshot, is_global_env, is_process_home, load_env_file

logger = logging.getLogger(__name__)

# The ONLY env vars sanitized on load: credentials must be pure ASCII (they become HTTP header values);
# arbitrary user env vars are never silently altered.
_CREDENTIAL_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_KEY")

# Once-per-process guards: load_hermes_dotenv() runs repeatedly (user + project env, gateway hot-reload,
# lazy imports mid-turn, tests) so warnings/logs fire once per key/path/home.
_WARNED_KEYS: set[str] = set()          # credential names already given the non-ASCII warning
_WARNED_UTF32_PATHS: set[str] = set()   # .env paths already given the UTF-32 refuse-to-mangle warning
_SCOPED_SKIP_LOGGED: set[str] = set()   # routed profile homes whose multiplex dotenv skip was logged
_WARNED_UNREADABLE_PATHS: set[str] = set()  # unreadable profile .env / .op.env paths already given the warning

# env-var name → source label ("bitwarden", …) for externally injected credentials; setup / `hermes
# model` tell users WHERE a key came from when .env lacks it.
_SECRET_SOURCES: dict[str, str] = {}
# Every env-var name an external source SUPPLIED for some home, whether it was applied or lost to a
# pre-existing process value (``skipped_existing``). ``_SECRET_SOURCES`` is provenance metadata and only
# names applied values; the scrub that keeps a launch profile's source-supplied names out of a routed
# child must see the skipped ones too, or a name already in the process env leaks with the launch value.
_SOURCE_SUPPLIED_NAMES: set[str] = set()
# Every KEY name a dotenv file loaded into ``os.environ`` during this process's lifetime. A key removed
# or renamed in the launch ``.env`` after boot stays in ``os.environ`` (dotenv never unsets), but a
# re-parse of the current file no longer names it — so the launch-residue strip for a routed child must
# work from what was LOADED, not from what the file says now. Additive for the process lifetime.
_LOADED_DOTENV_KEYS: set[str] = set()
# KEY names loaded from the administrator-managed ``.env`` (``_apply_managed_env``). Kept OUT of the launch
# residue: those values are policy that beats the user's own ``.env`` for every profile, so a routed child
# must keep them — and keep them LAST, over the routed profile's scope (review on f5f88d5058).
_MANAGED_DOTENV_KEYS: set[str] = set()
# Immutable per-home snapshots: os.environ is shared across profiles and a later home's apply may overwrite it.
_SECRET_SOURCE_VALUES_BY_HOME: dict[str, dict[str, str]] = {}
# Per home: the subset of the snapshot a dotenv reload may re-assert — see ``AppliedVar.authoritative`` (#74265).
_SECRET_SOURCE_RESTORE_BY_HOME: dict[str, dict[str, str]] = {}
# Per home: what the process-global path WROTE into ``os.environ`` for an external source — name →
# (source name, value written, value the name held before the first write or None). The frozen launch
# env keeps its own record of the writes it holds (``launch_profile_policy._source_writes``). The per-home
# snapshot above is republished on every pass, but ``os.environ`` is not: without this record a value a
# since-removed or disabled source injected stayed in the process env, and single-profile
# ``get_secret()`` kept serving it through its ``os.environ`` fallback until restart. Deliberately NOT
# cleared by a per-home ``reset_secret_source_cache``: it describes ``os.environ``, which a reset does not
# touch, and the next pass needs it to revoke.
_SECRET_SOURCE_WRITES_BY_HOME: dict[str, dict[str, tuple[str, str, str | None]]] = {}
# Per home: (source name, env name) → value for each name a source supplied but the shell/.env already
# held (``skipped_existing``), so a failed re-pull keeps masking it. Mask bookkeeping only, never an owned
# write (nothing here is revoked from os.environ); keyed by source because several can skip one name.
_SKIPPED_SOURCE_VALUES_BY_HOME: dict[str, dict[tuple[str, str], str]] = {}
# Per home: YAML-bridge claims a source released when it supplied the name (applied OR skipped as equal)
# — name → (source name, bridge marker digest). Revoking that source hands the value back to the bridge
# while it is still the bridged value, or a later YAML tightening would read it as the operator's.
_RELEASED_BRIDGE_CLAIMS_BY_HOME: dict[str, dict[str, tuple[str, str]]] = {}
# HERMES_HOME paths already pulled external secrets for: load_hermes_dotenv() runs at import time from
# several hot modules, so without this the Bitwarden status line prints 3-5x per startup and the config
# re-parse + ASCII sweep re-run each time (Bitwarden's own cache only saves the network call).
_APPLIED_HOMES: set[str] = set()
# Homes whose last source pass completed with every source ok, but stayed OUT of the retry cache
# (_APPLIED_HOMES) only because a warning-only command helper returned no KEY=VALUE map (#166299).
# Loop-side callers treat them as settled (``secret_sources_ready``), while a later in-process apply or
# hydrate still retries the helper because ``_loaded_snapshot`` and the apply guard read only
# _APPLIED_HOMES.
_ATTEMPTED_HOMES: set[str] = set()
# Homes whose secret-source hydration is RUNNING in this process right now (under the record lock).
# In-flight ownership, kept apart from the completed-report exemption above: a pass clears the
# attempted marker before its I/O, so without this a loop-side scope read made during the fetch would
# see (ready=False, retry_pending=False) and pull a synchronous hydrate back onto the event loop.
# A reset does not clear it (ownership follows the running call, not the cache). Counted per home:
# independent owners (a profile hydrate's lock-held retry loop and a process-global apply) can
# overlap, and a completed owner must release only its own share, so the last one out removes the key.
_HYDRATING_HOMES: dict[str, int] = {}
# The running hydrations (same counted owners) that are RETRYING an attempted-but-unloaded home
# (#166299): only those make a loop-side scope read report retry_pending while they run. A plain
# reload of a healthy home (reset + worker pull, #152902) is not a retry: an unawaited entry must
# still wait for that pull inline exactly as main did. A home that was attempted when the operation
# began stays marked for its whole lock-held retry lifetime, including a stale-attempt gap.
_RETRYING_HOMES: dict[str, int] = {}
_SECRET_SOURCE_CACHE_LOCK = threading.RLock()
# One hydration lock per canonical home: concurrent callers for one home still fetch once, while a slow
# pull for one home never blocks another home's hydration (#152902).
_HYDRATE_HOME_LOCKS: dict[str, threading.RLock] = {}
# Bumped (under the record lock) by every reset: a hydration commits its snapshot only when neither its
# home's generation nor the global one moved since it started, so a reset during a pull is never undone
# by that pull's stale result (it is discarded and re-pulled).
_HOME_GENERATIONS: dict[str, int] = {}
_GLOBAL_GENERATION = [0]
_STALE = object()
_STALE_RETRIES = 3
# Leaf lock (nothing is taken under it): every write, pop or clear of a home's values and restore records holds
# it, so a reader never sees half a change.
_SECRET_SOURCE_RECORD_LOCK = threading.Lock()

# What THIS process has published from dotenv files, per variable: (value before our first publish, or
# None if absent; last value we published; load pass that published it). Reloads run per gateway turn and
# per cron fire, and a line like ``PATH=/x:${PATH}`` interpolated against an environ that already holds the
# previous reload's output grows by ``/x:`` every time until child spawns fail with E2BIG (#109902). A new
# pass resolves against the baseline instead — but only where the environ still holds exactly what we
# published, so a value the shell, config bridge, or an external secret source changed since is not frozen.
# One process-wide record (not per home/project scope): the environ is process-wide, so alternating
# callers (gateway with a project .env, cron without; home A then B) must peel each other's output too.
_DOTENV_PUBLISHED: dict[str, tuple[str | None, str, int]] = {}
# /reload is a separate publisher. Keep only receipts, not a second secret
# store; do not change dotenv interpolation, launch ownership or reload policy.
_RELOAD_RECEIPTS: dict[str, bytes] = {}
_DOTENV_PASSES = itertools.count()
_DOTENV_LOCK = threading.RLock()
# The environment this process was launched with, copied by the first ``load_hermes_dotenv()`` (every entry
# point runs it before anything else writes ``os.environ``). ``docker -e`` / compose ``env_file`` credentials
# live only here, never in ``.env``, so ``reload_env()`` must not drop them for their absence (#69738).
# None until that first load: nothing is known to be launch-supplied, and reload keeps its old removal.
# ``environ_before_dotenv`` cannot serve: it peels back only what dotenv passes published, so a value
# code or a save wrote later would read as launch-supplied and a deleted .env line would never drop.
_LAUNCH_ENVIRON: dict[str, str] | None = None

# Per-process credentials a parent mints and injects into the child's environment (the Desktop shell /
# a link-style launcher spawns `hermes dashboard` with a fresh HERMES_DASHBOARD_SESSION_TOKEN and keeps
# the same token for its own /api probes). They are never .env configuration, so a persisted value in
# ~/.hermes/.env must not replace an injected one — the parent would then 401 against its own child
# (#115955). A value an earlier dotenv pass published is still reloaded normally.
_SPAWN_CREDENTIAL_KEYS: frozenset[str] = frozenset({"HERMES_DASHBOARD_SESSION_TOKEN"})

# Behavioral routing keys a parent Hermes process injects into child env that silently redirect a profile
# onto the wrong provider path; these — and ONLY these — are scrubbed at startup when absent from the
# profile's .env. Credentials are excluded: shell exports are a documented way to supply them, and
# read-time secret-scope checks (agent/secret_scope.py) own cross-profile credential isolation.
# Providers that left core keep theirs listed on their ``LEFT_CORE`` row (``profile_env``), read statically:
# this runs before provider discovery, and with the plugin absent nothing else names them.
_PROFILE_MANAGED_ENV_KEYS: frozenset[str] = frozenset({
    "HERMES_ACP_AUTH_METHOD", "HERMES_ACP_AUTO_APPROVE",
}) | profile_env_names()


def _env_keys_defined_in_dotenv(path: Path) -> set[str]:
    """KEY names assigned in a dotenv file (including empty ``KEY=``), via the same tokenizer that installs
    profile scopes — a key the installer sees is a key the dashboard scrub sees (BOM'd first line included)."""
    return set(load_env_file(path))


def _clear_known_keys_missing_from_dotenv(path: Path) -> None:
    """After ``.env`` loaded with override, delete inherited ``_PROFILE_MANAGED_ENV_KEYS`` it does not
    define. Deliberately NARROW: only keys that change *which provider path* is used.

    Does **not** run when the ``.env`` file does not exist (bare-profile case, which follows ``#66930`` /
    ``#67027`` semantics).
    """
    if not path.exists():
        return
    defined = _env_keys_defined_in_dotenv(path)
    for key in _PROFILE_MANAGED_ENV_KEYS:
        if key not in defined and key in os.environ:
            del os.environ[key]


def get_secret_source(env_var: str) -> str | None:
    """Source label that supplied ``env_var`` (``"bitwarden"`` …), None for .env/shell keys. Metadata only —
    never authorization to persist the raw value."""
    return _SECRET_SOURCES.get(env_var)


def _record_supplied_names(report) -> set[str]:
    """Every name *report*'s sources supplied — applied, or skipped because a value already existed —
    recorded into ``_SOURCE_SUPPLIED_NAMES`` so the routed-child scrub knows the source owns it."""
    supplied = set(report.provenance)
    for src in report.sources:
        supplied.update(src.skipped_existing)
    _SOURCE_SUPPLIED_NAMES.update(supplied)
    return supplied


def secret_source_names() -> tuple[str, ...]:
    """Every env-var name some profile's external secret source APPLIED (names only — the map is
    process-wide, so a value must be resolved through the active profile's secret scope). Consumers that
    forward source values into a child (MCP stdio env) want exactly these; see ``source_supplied_names``
    for the wider set the routed-child scrub needs."""
    return tuple(_SECRET_SOURCES)


def source_supplied_names() -> tuple[str, ...]:
    """Every env-var name an external source supplied for any home — applied, or lost to a pre-existing
    process value (``skipped_existing``). The launch value in ``os.environ`` is still not a routed
    profile's to inherit, so the strip must see the skipped names too."""
    return tuple(sorted(set(_SECRET_SOURCES) | _SOURCE_SUPPLIED_NAMES))


def launch_dotenv_keys() -> frozenset[str]:
    """KEY names any NON-managed dotenv file loaded into this process's ``os.environ`` so far (see
    ``_LOADED_DOTENV_KEYS``); the launch profile's residue set for routed children."""
    return frozenset(_LOADED_DOTENV_KEYS)


def dotenv_published_values(name: str) -> frozenset[str]:
    """The values dotenv loads in this process last wrote to ``name``, its name matched case-insensitively:
    on Windows ``https_proxy`` in a .env and an inherited ``HTTPS_PROXY`` are one environment variable."""
    folded = name.upper()
    with _DOTENV_LOCK:
        return frozenset(value for key, (_base, value, _pass) in _DOTENV_PUBLISHED.items() if key.upper() == folded)


def has_nonblank_dotenv_value(name: str) -> bool:
    """Whether dotenv supplied an override, not merely an empty assignment later filled by YAML.

    A known key without a publication receipt is conservatively treated as explicit provenance.
    On Windows the name matches case-insensitively: a ``telegram_reactions`` line in ``.env`` and
    ``TELEGRAM_REACTIONS`` are one environment variable there, and two distinct ones elsewhere.
    """
    from hermes_platform.host.facts import os_family

    fold = str.upper if os_family() == "win32" else str
    with _DOTENV_LOCK:
        keys = [key for key in (*_LOADED_DOTENV_KEYS, *_MANAGED_DOTENV_KEYS) if fold(key) == fold(name)]
        if not keys:
            return False
        published = [_DOTENV_PUBLISHED[key] for key in keys if key in _DOTENV_PUBLISHED]
        return not published or any(record[1].strip() for record in published)


def release_dotenv_claim(name: str) -> None:
    """The launch profile removed *name* from its own ``.env``: record that the file no longer supplies a
    value, so :func:`has_nonblank_dotenv_value` stops vouching for it and the YAML bridge may own the key
    again. Only the published value is blanked, exactly as a ``NAME=`` line leaves it; the name stays in
    ``_LOADED_DOTENV_KEYS`` (the launch-residue strip for routed children, not a value claim) and the
    administrator's managed record is untouched."""
    from hermes_platform.host.facts import os_family

    fold = str.upper if os_family() == "win32" else str
    with _DOTENV_LOCK:
        keys = [key for key in _LOADED_DOTENV_KEYS
                if fold(key) == fold(name) and key not in _MANAGED_DOTENV_KEYS]
        for key in keys:
            baseline, value, load_pass = _DOTENV_PUBLISHED.get(key, (None, "", 0))
            if key not in _DOTENV_PUBLISHED or value.strip():
                _DOTENV_PUBLISHED[key] = (baseline, "", load_pass)  # a receipt, so no claim resurfaces


def managed_dotenv_keys() -> frozenset[str]:
    """KEY names the administrator-managed ``.env`` loaded (see ``_MANAGED_DOTENV_KEYS``). Policy for
    every profile: never stripped from a routed child, and re-applied over the routed scope."""
    return frozenset(_MANAGED_DOTENV_KEYS)


def pinned_env_keys() -> frozenset[str]:
    """:func:`managed_dotenv_keys` as ``os.environ`` spells them: what a later read of the user's ``.env``
    must leave alone. The value startup published stays, since a managed change applies at the next start."""
    return frozenset(map(process_env_key, managed_dotenv_keys()))


def env_provenance() -> dict[str, list[str]]:
    """Names only: which keys in ``os.environ`` this process's sources, dotenvs and managed ``.env`` put
    there. A fresh interpreter handed this environ inherits the values but not where they came from, so
    one that builds routed-child envs (the update's abort recovery) adopts this with ``adopt_env_provenance``."""
    return {"source_supplied": list(source_supplied_names()), "dotenv_loaded": sorted(_LOADED_DOTENV_KEYS),
            "managed": sorted(_MANAGED_DOTENV_KEYS)}


def adopt_env_provenance(provenance: dict[str, list[str]]) -> None:
    """Record the parent's ``env_provenance`` as this process's own (additive, like a load)."""
    _SOURCE_SUPPLIED_NAMES.update(provenance.get("source_supplied", ()))
    _LOADED_DOTENV_KEYS.update(provenance.get("dotenv_loaded", ()))
    _MANAGED_DOTENV_KEYS.update(provenance.get("managed", ()))


def get_secret_source_values(hermes_home: str | os.PathLike) -> dict[str, str]:
    """Return the external-secret value snapshot for ``hermes_home``."""
    return dict(_SECRET_SOURCE_VALUES_BY_HOME.get(hermes_home_key(hermes_home), {}))


def get_secret_source_record(hermes_home: str | Path) -> tuple[dict[str, str], frozenset[str]]:
    """The home's source values (``get_secret_source_values``) and the names among them a source applied over the
    ``.env`` (``AppliedVar.authoritative``), read as one pair under the record lock. A name holds authority only
    where both records hold the same value, so a values record replaced without its restore record (as tests
    do) lends no stale value authority."""
    with _SECRET_SOURCE_RECORD_LOCK:
        values = get_secret_source_values(hermes_home)
        restore = _SECRET_SOURCE_RESTORE_BY_HOME.get(hermes_home_key(hermes_home), {})
    return values, frozenset(n for n, v in restore.items() if values.get(n) == v)


def _applied_over_dotenv(report, values: dict[str, str]) -> dict[str, str]:
    """The recorded *values* a source applied over the ``.env`` (``AppliedVar.authoritative``)."""
    return {n: values[n] for n, a in report.provenance.items() if a.authoritative and n in values}


def hydrate_profile_secret_sources(hermes_home: str | os.PathLike) -> dict[str, str]:
    """Resolve one profile's configured sources without mutating ``os.environ``: multiplex gateways route
    turns to profiles that never ran the process-global dotenv path, so resolve against a private mapping
    seeded from that ``.env`` and record the per-home snapshot for ``build_profile_secret_scope()``.
    Fail-open / once-per-home like ``_apply_external_secret_sources``; never returns plaintext .env entries.
    The one fail-closed case is D32's: under the remote config backend, a source that supplies a
    protected name raises :class:`ConfigBackendUnavailable` and records nothing for the home."""
    from agent.safe_worker_policy import worker_config_snapshot

    if worker_config_snapshot() is not None:
        return {}
    home = Path(hermes_home)
    home_key = hermes_home_key(home)
    # Loop-side callers (sender authorization, dashboard handlers) land here on every request. A home
    # already loaded must never wait, and a pull holds only ITS home's lock: one profile's slow vault
    # fetch never stalls another profile's scope (#152902).
    loaded = _loaded_snapshot(home_key)
    if loaded is not None:
        return loaded
    with _SECRET_SOURCE_RECORD_LOCK:
        home_lock = _HYDRATE_HOME_LOCKS.setdefault(home_key, threading.RLock())
    with home_lock:
        # Ownership spans the complete lock-held retry lifetime, not one attempt: a stale attempt's
        # retry gap is still this operation, and a loop-side scope read in that gap must see it
        # in flight (#170910 F1). Retry ownership is registered only when this operation retries an
        # attempted-but-unloaded (#166299) home: its pass clears the attempted marker, so the count
        # is what keeps the home retry-pending for the whole window. A plain reload of a healthy
        # home is not a retry (an unawaited entry still waits for that pull as main did, #152902).
        with _SECRET_SOURCE_RECORD_LOCK:
            retry = home_key in _ATTEMPTED_HOMES and home_key not in _APPLIED_HOMES
            _increment_hydration_ownership_locked(home_key, retry=retry)
        try:
            result: object = _STALE
            for _attempt in range(_STALE_RETRIES):
                result = _hydrate_profile_secret_sources(home, home_key)
                if result is not _STALE:
                    break
            return {} if result is _STALE else result  # type: ignore[return-value]
        finally:
            _end_hydration_ownership(home_key, retry=retry)


def secret_sources_ready(hermes_home: str | os.PathLike) -> bool:
    """Whether loop-side callers may treat *hermes_home* as settled now: it is loaded, its last source
    pass was fully attempted and only a warning-only command helper kept it retryable (#166299; a later
    in-process apply/hydrate still retries the helper), or its current config has no ``secrets:`` section
    (read through the signature-cached loader, so one added later is seen at once). A section whose
    sources are all inactive still counts as not ready: activation is each source's own rule
    (``SecretSource.is_enabled``), so preparing it is the safe answer. A gateway check that cannot await
    reads this before binding the profile on the loop (#152902)."""
    from hermes_cli.config_backend import ConfigBackendUnavailable

    home = Path(hermes_home)
    home_key = hermes_home_key(home)
    with _SECRET_SOURCE_RECORD_LOCK:
        if home_key in _APPLIED_HOMES or home_key in _ATTEMPTED_HOMES:
            return True
    try:
        cfg = _load_secrets_config(home)
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- unreadable: a hydrate would retry it
        return False
    return not cfg


def secret_sources_retry_pending(hermes_home: str | os.PathLike) -> bool:
    """Whether a hydrate of *hermes_home* would retry a warning-only command helper (#166299): the
    home is attempted-but-unloaded, or a retry of it is running right now. Async callers must retry
    such a home off the loop instead of letting a loop-side scope hydrate it inline (#170910). A
    plain reload of a healthy home (attempted marker absent, no retry running) is not pending."""
    home_key = hermes_home_key(Path(hermes_home))
    with _SECRET_SOURCE_RECORD_LOCK:
        if home_key in _RETRYING_HOMES:
            return True
        return home_key in _ATTEMPTED_HOMES and home_key not in _APPLIED_HOMES


def secret_sources_scope_state(hermes_home: str | os.PathLike) -> tuple[bool, bool]:
    """Atomic ``(ready, retry_pending)`` for a loop-side scope decision (#170910 F11).

    *ready* is True when a bind pulls no source: the home is loaded (``_APPLIED_HOMES``), or its
    current config has no ``secrets:`` section and it is not an attempted-but-unloaded home.
    *retry_pending* is True for an attempted-but-unloaded home (a warning-only command helper kept
    retryable in-process, #166299) or while a retry of one runs: it is NOT ready because a hydrate
    still runs that helper. A plain in-flight reload of a healthy home is neither ready (its loaded
    marker was reset) nor retry_pending, so an unawaited entry waits for that pull as main did.

    Both marker reads happen under one acquisition of the record lock, so a concurrent hydrate
    clearing ``_ATTEMPTED_HOMES`` between two separate calls can never make an attempted home look
    settled (``secret_sources_ready`` True, ``secret_sources_retry_pending`` False) while its
    retry is in flight."""
    from hermes_cli.config_backend import ConfigBackendUnavailable

    home = Path(hermes_home)
    home_key = hermes_home_key(home)
    with _SECRET_SOURCE_RECORD_LOCK:
        if home_key in _APPLIED_HOMES:
            return True, False
        retrying = home_key in _RETRYING_HOMES
        attempted = home_key in _ATTEMPTED_HOMES
    if retrying or attempted:
        return False, True
    try:
        cfg = _load_secrets_config(home)
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- unreadable: a hydrate would retry it
        return False, False
    return not cfg, False


def _loaded_snapshot(home_key: str) -> dict[str, str] | None:
    """The home's values when it is marked loaded, read together with the marker (None when not loaded)."""
    with _SECRET_SOURCE_RECORD_LOCK:
        if home_key not in _APPLIED_HOMES:
            return None
        return dict(_SECRET_SOURCE_VALUES_BY_HOME.get(home_key, {}))


def _generation(home_key: str) -> tuple[int, int]:
    return _GLOBAL_GENERATION[0], _HOME_GENERATIONS.get(home_key, 0)


def _increment_hydration_ownership_locked(home_key: str, *, retry: bool = False) -> None:
    """Count one running secret-source operation; the caller holds ``_SECRET_SOURCE_RECORD_LOCK``
    (#170910 P1 delta). The record lock is non-reentrant, so every state transition that must be
    published together uses this lock-held primitive inside ONE acquisition."""
    _HYDRATING_HOMES[home_key] = _HYDRATING_HOMES.get(home_key, 0) + 1
    if retry:
        _RETRYING_HOMES[home_key] = _RETRYING_HOMES.get(home_key, 0) + 1


def _retire_attempted_marker_for_retry(home_key: str) -> bool:
    """Retire the completed-attempt marker AND publish this pass's retry ownership in ONE record-lock
    acquisition (#170910 P1 delta). Two separate acquisitions left a window where
    ``secret_sources_scope_state`` saw neither marker, treated the retryable home as ordinary pending
    policy and let the loop-side fallback hydrate it inline. Returns whether this pass retries an
    attempted home."""
    with _SECRET_SOURCE_RECORD_LOCK:
        retry = home_key in _ATTEMPTED_HOMES
        _ATTEMPTED_HOMES.discard(home_key)
        _increment_hydration_ownership_locked(home_key, retry=retry)
    return retry


def _end_hydration_ownership(home_key: str, *, retry: bool = False) -> None:
    """Release one operation's share; a key leaves only when no other owner still runs (#170910 F1)."""
    with _SECRET_SOURCE_RECORD_LOCK:
        remaining = _HYDRATING_HOMES.get(home_key, 0) - 1
        if remaining > 0:
            _HYDRATING_HOMES[home_key] = remaining
        else:
            _HYDRATING_HOMES.pop(home_key, None)
        if retry:
            remaining = _RETRYING_HOMES.get(home_key, 0) - 1
            if remaining > 0:
                _RETRYING_HOMES[home_key] = remaining
            else:
                _RETRYING_HOMES.pop(home_key, None)


def _hydrate_profile_secret_sources(home: Path, home_key: str):
    """Implementation for :func:`hydrate_profile_secret_sources`, under *home*'s hydration lock. The
    source fetch runs outside ``_SECRET_SOURCE_CACHE_LOCK``; only the process-wide bookkeeping takes it.
    Returns ``_STALE`` when a reset landed during the attempt (nothing of it is recorded)."""
    loaded = _loaded_snapshot(home_key)
    if loaded is not None:
        return loaded

    # A retry must not keep serving a partial result after the source is removed, disabled, or can no
    # longer be evaluated. Publish only the snapshot established by this attempt.
    with _SECRET_SOURCE_RECORD_LOCK:
        _SECRET_SOURCE_VALUES_BY_HOME.pop(home_key, None)
        _SECRET_SOURCE_RESTORE_BY_HOME.pop(home_key, None)
        # A new pass supersedes any earlier #166299 retry marker: the latch below re-adds it only when
        # THIS report was all ok and only the command helper's empty map blocked latching, so early
        # returns and failing reports cannot leave secret_sources_ready() true from a stale marker.
        _ATTEMPTED_HOMES.discard(home_key)
        generation = _generation(home_key)
    return _hydrate_profile_secret_sources_attempt(home, home_key, generation)


def _hydrate_profile_secret_sources_attempt(home: Path, home_key: str, generation: tuple[int, int]):
    """The fetch and record half of one registered hydration pass
    (see :func:`_hydrate_profile_secret_sources`; the caller owns the in-flight marker)."""
    try:
        cfg = _load_secrets_config(home)
    except Exception:  # health: allow BLE001 -- fail-open secret-source boundary: an unreadable config must not block startup
        return {}
    if not cfg:  # removed: its earlier values are no longer applied, so stop masking them
        from agent.redact_secret_sources import publish_secret_source_values

        publish_secret_source_values(home, {})
        return {}
    if _home_runs_elsewhere(home):  # that backend's sources: none is resolved on this host
        return {}

    try:
        from agent.secret_sources.registry import apply_all

        local_env = {name: value for name, value in os.environ.items() if is_global_env(name)}
        local_env.update(load_env_file(home / ".env"))
        # Mirror load_hermes_dotenv()'s .op.env bootstrap (1Password token lives in gitignored .op.env)
        # or cold profiles fail 1Password hydration. .env wins.
        # Without seeding it here a cold profile configured for the supported .op.env flow fails 1Password
        # hydration (sweeper review on #74549). .env values win — never override an existing key.
        op_env = home / ".op.env"
        if op_env.exists():
            for _name, _value in load_env_file(op_env).items():
                local_env.setdefault(_name, _value)
        local_env["HERMES_HOME"] = str(home)
        env_before = dict(local_env)
        report = apply_all(cfg, home, environ=local_env)
    except Exception:  # health: allow BLE001 -- fail-open secret-source boundary: one failing source must not break a profile scope
        return {}

    from hermes_cli.config_backend import get_config_backend

    # The fetch above ran under this home's lock alone; the process-wide maps are written under the
    # shared lock, held only for this in-memory bookkeeping. The backend is resolved before it: its
    # first call may import a module, and nothing that can wait on a home lock runs under the shared one.
    backend = get_config_backend()
    with _SECRET_SOURCE_CACHE_LOCK:
        return _record_hydrated_sources(home, home_key, report, local_env, env_before, backend, generation)


def _record_hydrated_sources(home: Path, home_key: str, report, local_env: dict, env_before: dict,
                             backend, generation: tuple[int, int]):
    """Record one finished hydration of *home* (see :func:`_hydrate_profile_secret_sources`)."""
    if not report.sources:  # every source disabled: nothing is applied any more, so stop masking it
        from agent.redact_secret_sources import publish_secret_source_values

        publish_secret_source_values(home, {})
        return {}
    # D32, as on the process-global path: a source must never supply the config backend's own
    # deployment or plane credential, for a routed profile either (this snapshot feeds that
    # profile's secret scope, which the Portal/plane resolvers read). Checked before anything of
    # this attempt is recorded: the remote backend refuses the profile (raises, nothing cached, so
    # every retry refuses again until the mapping is removed); the file backend drops the selector.
    _refuse_protected_env_from_sources(report, backend, env_before, env=local_env, routed_home=home)

    # Same ownership bookkeeping as the process-global path: a name this profile's source supplied — applied,
    # or skipped because the private mapping already had it — is a source-owned name the routed-child scrub
    # must know about, or a sibling still inherits the launch value for it (review on f5f88d5058).
    _record_supplied_names(report)
    values: dict[str, str] = {}
    for name, applied in report.provenance.items():
        value = local_env.get(name)
        if value is None:
            continue
        _SECRET_SOURCES[name] = applied.source
        values[name] = value
    # Values and the loaded marker commit together, and only when no reset landed since this attempt
    # began: a reset mid-pull otherwise leaves its old values, or a loaded marker with none, in place.
    # Routed profiles have no runtime reset path. Keep a failed source retryable so correcting its
    # profile-local bootstrap credentials takes effect on the next turn; successful sources from a
    # mixed report are still snapshotted and can be used while the failed source recovers.
    with _SECRET_SOURCE_RECORD_LOCK:
        if _generation(home_key) != generation:
            return _STALE
        _SECRET_SOURCE_VALUES_BY_HOME[home_key] = values
        _SECRET_SOURCE_RESTORE_BY_HOME[home_key] = _applied_over_dotenv(report, values)
        # A warning-only command helper result is ok=True, so the all-ok check alone would latch it and
        # defeat the process-global retry exemption (#166299). If the helper was the ONLY blocker, mark
        # the home settled for loop-side callers without latching the retry cache; a later hydrate
        # still retries the helper because _loaded_snapshot reads only _APPLIED_HOMES.
        all_ok = all(src.result.ok for src in report.sources)
        if all_ok and _should_latch(report):
            _APPLIED_HOMES.add(home_key)
            _ATTEMPTED_HOMES.discard(home_key)
        elif all_ok:
            _ATTEMPTED_HOMES.add(home_key)
        else:
            _ATTEMPTED_HOMES.discard(home_key)
    from agent.redact_secret_sources import publish_secret_source_values

    publish_secret_source_values(home, values)
    return dict(values)


def reset_secret_source_cache(hermes_home: str | os.PathLike | None = None) -> None:
    """Forget applied homes so the next load re-pulls (tests, long-running processes after config edits).

    ``hermes_home`` limits the reset to ONE home: a multiplex gateway keeps every profile's snapshot in
    this process, and a per-fire cron re-pull or a plugin-discovery refresh for one home must not wipe
    a sibling's hydrated snapshot — the sibling's next scope build would run empty until it re-hydrated
    (#102041)."""
    if hermes_home is None:
        _SECRET_SOURCES.clear()
        _SOURCE_SUPPLIED_NAMES.clear()
        with _SECRET_SOURCE_RECORD_LOCK:
            _GLOBAL_GENERATION[0] += 1
            _APPLIED_HOMES.clear()
            _ATTEMPTED_HOMES.clear()
            _SECRET_SOURCE_VALUES_BY_HOME.clear()
            _SECRET_SOURCE_RESTORE_BY_HOME.clear()
        _SECRET_SOURCE_WRITES_BY_HOME.clear()
        _SKIPPED_SOURCE_VALUES_BY_HOME.clear()
        _RELEASED_BRIDGE_CLAIMS_BY_HOME.clear()
        return
    home_key = hermes_home_key(hermes_home)
    with _SECRET_SOURCE_RECORD_LOCK:
        _HOME_GENERATIONS[home_key] = _HOME_GENERATIONS.get(home_key, 0) + 1
        _APPLIED_HOMES.discard(home_key)
        _ATTEMPTED_HOMES.discard(home_key)
        _SECRET_SOURCE_VALUES_BY_HOME.pop(home_key, None)
        _SECRET_SOURCE_RESTORE_BY_HOME.pop(home_key, None)


on_retire(reset_secret_source_cache)


def format_secret_source_suffix(env_var: str) -> str:
    """``" (from Bitwarden)"``-style suffix; ``""`` for .env/shell keys (only external sources are named)."""
    source = get_secret_source(env_var)
    if not source:
        return ""
    if source == "bitwarden":
        return " (from Bitwarden)"
    # Registry label (e.g. "1Password"); raw name for unknown sources (uninstalled plugin, tests).
    try:
        from agent.secret_sources.registry import get_source

        registered = get_source(source)
        if registered is not None and registered.label:
            return f" (from {registered.label})"
    except Exception:
        pass
    return f" (from {source})"


def _format_offending_chars(value: str, limit: int = 3) -> str:
    """Compact ``U+XXXX ('c'), ...`` summary of non-ASCII codepoints."""
    seen: list[str] = []
    for ch in value:
        if ord(ch) > 127:
            label = f"U+{ord(ch):04X}"
            if ch.isprintable():
                label += f" ({ch!r})"
            if label not in seen:
                seen.append(label)
            if len(seen) >= limit:
                break
    return ", ".join(seen)


def cleaned_credential(key: str, value: str) -> str:
    """*value* as ``_sanitize_loaded_credentials`` leaves it: non-ASCII stripped from a credential name."""
    if value.isascii() or not any(key.endswith(suffix) for suffix in _CREDENTIAL_SUFFIXES):
        return value
    return value.encode("ascii", errors="ignore").decode("ascii")


def _sanitize_loaded_credentials() -> None:
    """Strip non-ASCII from credential env vars (``_CREDENTIAL_SUFFIXES``) so the codebase never sees them.

    Emits a one-line warning to stderr when characters are stripped. Silent stripping would mask copy-paste
    corruption (Unicode lookalike glyphs from PDFs / rich-text editors, ZWSP from web pages) as opaque
    provider-side "invalid API key" errors (see #6843).
    """
    for key, value in list(os.environ.items()):
        cleaned = cleaned_credential(key, value)
        if cleaned == value:
            continue
        os.environ[key] = cleaned
        if key in _WARNED_KEYS:
            continue
        _WARNED_KEYS.add(key)
        stripped = len(value) - len(cleaned)
        detail = _format_offending_chars(value) or "non-printable"
        print(f"  Warning: {key} contained {stripped} non-ASCII character"
              f"{'s' if stripped != 1 else ''} ({detail}) — stripped so the "
              f"key can be sent as an HTTP header.", file=sys.stderr)
        print(
            "  This usually means the key was copy-pasted from a PDF, "
            "rich-text editor, or web page that substituted lookalike\n"
            "  Unicode glyphs for ASCII letters. If authentication fails "
            "(e.g. \"API key not valid\"), re-copy the key from the\n"
            "  provider's dashboard and run `hermes setup` (or edit the "
            ".env file in a plain-text editor).",
            file=sys.stderr,
        )


def _dotenv_lookup_env(load_pass: int | None) -> dict[str, str]:
    """``os.environ`` with every value an earlier pass (any pass, for ``None``) published peeled back to
    its baseline — what ``${VAR}`` resolves against (see ``_DOTENV_PUBLISHED``). Caller holds the lock."""
    return _peel_dotenv_output(dict(os.environ), _DOTENV_PUBLISHED, load_pass)


def _peel_dotenv_output(env: dict[str, str], published: dict[str, tuple[str | None, str, int]],
                        load_pass: int | None) -> dict[str, str]:
    """*env* with every value *published* records from a pass other than *load_pass* peeled back to its
    baseline, in place."""
    for name, (baseline, value, published_pass) in published.items():
        if published_pass != load_pass and env.get(name) == value:
            if baseline is None:
                del env[name]  # absent, so ``${VAR:-default}`` takes the default again
            else:
                env[name] = baseline
    return env


def dotenv_publication_lock() -> threading.RLock:
    """The lock a dotenv load holds while it publishes into ``os.environ`` and ``_DOTENV_PUBLISHED``.
    Holding it, a copy of both is one moment's (``launch_profile_policy``'s capture). Lock order: this
    lock before ``launch_profile_policy``'s own; this module never calls into that one while holding it."""
    return _DOTENV_LOCK


def dotenv_publication_record() -> dict[str, tuple[str | None, str, int]]:
    """A copy of this process's dotenv publication record (``_DOTENV_PUBLISHED``)."""
    with _DOTENV_LOCK:
        return dict(_DOTENV_PUBLISHED)


def dotenv_lookup_from(env: dict[str, str], record: dict[str, tuple[str | None, str, int]]) -> dict[str, str]:
    """What ``${VAR}`` resolves against in *env*, a copy of ``os.environ`` taken with *record*: this
    process's dotenv output peeled back by that record (a later reload's record no longer matches it)."""
    return _peel_dotenv_output(dict(env), record, None)


def _capture_launch_environ() -> None:
    global _LAUNCH_ENVIRON
    with _DOTENV_LOCK:
        if _LAUNCH_ENVIRON is None:
            _LAUNCH_ENVIRON = dict(os.environ)


def _reload_published_names(env: dict[str, str]) -> frozenset[str]:
    """For launch capture under the publication lock: keep provenance, not previous grants."""
    return frozenset(name for name, digest in _RELOAD_RECEIPTS.items()
                     if name in env and hashlib.sha256(os.fsencode(env[name])).digest() == digest)


def is_dotenv_publication(name: str, value: str) -> bool:
    """A multiplexed RPC may still see the launch publication after the live one rotated."""
    with _DOTENV_LOCK:
        if (value in dotenv_published_values(name)
                or _RELOAD_RECEIPTS.get(name) == hashlib.sha256(os.fsencode(value)).digest()):
            return True
    policy = _launch_policy()
    return policy is not None and policy._launch_env_dotenv_publication(name, value)


def publish_env_changes(before: dict[str, str], staged: dict[str, str], dotenv_names: set[str]) -> int:
    """Make ``os.environ`` go from *before* to *staged* and return how many names changed. New values are
    set before any name is removed, so a concurrent reader never sees a name missing that *staged* keeps.
    A name neither set before nor read from ``.env`` (a first-time default backfill) is not counted."""
    changed = {name for name in before.keys() | staged.keys() if staged.get(name) != before.get(name)}
    with _DOTENV_LOCK:
        for name in dotenv_names & staged.keys():
            _RELOAD_RECEIPTS[name] = hashlib.sha256(os.fsencode(staged[name])).digest()
        # Launch capture takes this lock to freeze the environment and its provenance together.
        os.environ.update({name: staged[name] for name in changed if name in staged})
        for name in changed - staged.keys():
            os.environ.pop(name, None)
    return sum(name in before or name in dotenv_names for name in changed)


def disown_launch_value(name: str) -> None:
    """Hand *name* to ``.env``: a save, a removal, or a reload that reads it there ends its launch claim,
    even when the value matches what the process was launched with — or deleting the line later would
    keep it, unlike the same line present at startup (``_LOADED_DOTENV_KEYS``)."""
    with _DOTENV_LOCK:
        if _LAUNCH_ENVIRON is not None:
            _LAUNCH_ENVIRON.pop(name, None)


def launch_supplied(name: str) -> bool:
    """Whether ``os.environ[name]`` still holds the value this process was launched with (before its first
    dotenv load; credential cleanup by ``_sanitize_loaded_credentials`` included). A value set or replaced
    since — by a dotenv file, a save, or code — is not. Neither is a name a non-managed dotenv file
    defined (``_LOADED_DOTENV_KEYS``): ``.env`` owns it, even when the launch environment already held the
    same value, as in the ``hermes --tui`` gateway child, which inherits its parent's loaded ``.env``."""
    with _DOTENV_LOCK:
        if name in _LOADED_DOTENV_KEYS:
            return False
        launch = (_LAUNCH_ENVIRON or {}).get(name)
        return launch is not None and os.environ.get(name) in (launch, cleaned_credential(name, launch))


def environ_before_dotenv(name: str) -> str | None:
    """*name* as the environment this process was started with set it: ``os.environ`` with what this
    process's dotenv passes published peeled back. None when it was not set there."""
    with _DOTENV_LOCK:
        return _dotenv_lookup_env(None).get(name)


def environ_before_dotenv_all() -> dict[str, str]:
    """:func:`environ_before_dotenv` for every name at once, as a copy."""
    with _DOTENV_LOCK:
        return _dotenv_lookup_env(None)


def resolve_project_dotenv(project_env: Path, home: Path, *, removed: frozenset[str] = frozenset()) -> dict[str, str]:
    """What ``load_hermes_dotenv`` would publish from the checkout's *project_env* in a process started
    for *home* now, read-only, with the names in *removed* gone from *home*'s ``.env``: the process's own
    environment (this process's dotenv output peeled back), then *home*'s ``.env`` with override, then
    *project_env* with override only when *home* has no ``.env`` (else it fills gaps), ``${VAR}`` expanded
    by the same rules at each layer."""
    with _DOTENV_LOCK:
        lookup_env = _dotenv_lookup_env(None)
    user_env = home / ".env"
    try:
        home_assignments = [item for item in _parse_dotenv_file(user_env) if item[0] not in removed]
    except OSError:
        home_assignments = []
    for name, value in _resolve_dotenv_assignments(home_assignments, lookup_env, override=True).items():
        if value is not None:
            lookup_env[name] = value
    try:
        assignments = _parse_dotenv_file(project_env)
    except OSError:
        return {}
    override = not user_env.exists()
    return {name: value for name, value in
            _resolve_dotenv_assignments(assignments, lookup_env, override=override).items()
            if value is not None and (override or name not in lookup_env)}


def resolve_home_dotenv(home: Path, *, include_managed: bool = True, process_home: bool | None = None,
                        lookup_env: dict[str, str] | None = None,
                        live_names: Callable[[str], bool] | None = None) -> dict[str, str]:
    """What ``load_hermes_dotenv`` would publish from *home*'s dotenv layers, read-only: the layers of
    :func:`resolve_home_dotenv_layers`, the managed one over the home's."""
    own, managed = resolve_home_dotenv_layers(home, include_managed=include_managed, process_home=process_home,
                                              lookup_env=lookup_env, live_names=live_names)
    return {**own, **managed}


def resolve_home_dotenv_layers(home: Path, *, include_managed: bool = True, process_home: bool | None = None,
                               lookup_env: dict[str, str] | None = None,
                               live_names: Callable[[str], bool] | None = None,
                               source_fill: Mapping[str, str] | None = None,
                               source_overrides: Mapping[str, str] | None = None,
                               ) -> tuple[dict[str, str], dict[str, str]]:
    """*home*'s ``.env`` and the administrator-managed ``.env`` as ``load_hermes_dotenv`` would publish them,
    read-only and each on its own: both with override and ``${VAR}`` expanded by the same rules, the managed
    layer seeing the home's. Before managed expansion, *source_fill* fills missing or empty profile values
    and *source_overrides* replaces existing ones. Neither mapping is returned as file content. The project
    ``.env`` is not included.

    A home whose profile a plugin runs elsewhere has no layer of its own (its ``.env`` is that backend's), as in
    the load. *include_managed=False* leaves the managed layer out, for a check about the profile's own file.

    ``${VAR}`` falls back to *lookup_env* when given (*process_home* is then not asked). Otherwise, for this
    process's own home (*process_home*, by default ``is_process_home``) it falls back to the process environment
    with this process's dotenv output peeled back; for any other home only to the process-global names
    (``is_global_env``) and ``HERMES_HOME=home``, never the launch profile's secrets.

    *live_names* applies only with *lookup_env*: it marks the names that read the process's own environment
    instead. A line naming one sees its live value, set or unset, and one a line assigns takes what the live
    resolution gives it (what a load published), which later lines then see. ``HERMES_HOME`` then reads *home*
    in the lookup and in the live expansion alike, as the load of *home* saw it: an embedding host mirrors the
    active turn's profile into the live env's."""
    from hermes_cli import managed_scope

    home = Path(home)
    managed_dir = managed_scope.get_managed_dir() if include_managed else None
    own_path = None if _home_runs_elsewhere(home) else home / ".env"
    managed_path = managed_dir / ".env" if managed_dir is not None else None
    if own_path is None and managed_path is None:
        return {}, {}
    live_env = None
    if lookup_env is not None:
        lookup_env = dict(lookup_env)
        if live_names is not None:
            with _DOTENV_LOCK:
                live_env = _dotenv_lookup_env(None)
            lookup_env = {k: v for k, v in lookup_env.items() if not live_names(k)}
            lookup_env.update((k, v) for k, v in live_env.items() if live_names(k))
            live_env["HERMES_HOME"] = lookup_env["HERMES_HOME"] = str(home)
    elif (is_process_home(home) if process_home is None else process_home):
        with _DOTENV_LOCK:
            lookup_env = _dotenv_lookup_env(None)
    else:
        lookup_env = global_env_snapshot(home)

    def layer(path: Path | None) -> dict[str, str]:
        if path is None:
            return {}
        try:
            assignments = _parse_dotenv_file(path)
        except OSError:
            return {}
        values: dict[str, str] = {}
        resolved = _resolve_dotenv_assignments(assignments, lookup_env, override=True, live_env=live_env,
                                               live_names=live_names)
        for name, value in resolved.items():
            if value is not None:
                lookup_env[name] = values[name] = value
        return values

    own = layer(own_path)
    if source_fill:
        for name, value in source_fill.items():
            if not cleaned_credential(name, own.get(name, "")):
                lookup_env[name] = value
    if source_overrides:
        lookup_env.update(source_overrides)
    return own, layer(managed_path)


def _release_bridge_claim(name: str) -> None:
    """An operator source now owns *name*: drop the YAML bridge's marker for it, or a value equal to an
    earlier bridged one would still read as the bridge's and be scrubbed from child envs."""
    from gateway.bridged_env import BRIDGED_ENV_MARKER_PREFIX

    os.environ.pop(BRIDGED_ENV_MARKER_PREFIX + name, None)


def _load_dotenv_with_fallback(
    path: Path, *, override: bool, load_pass: int | None = None, managed: bool = False,
) -> None:
    """Load one dotenv file into ``os.environ`` like ``dotenv.load_dotenv`` — same parser, same
    ``${VAR}`` / ``${VAR:-default}`` / precedence rules — except that ``${VAR}`` resolves against the value
    VAR had before this process's earlier passes published it (see ``_DOTENV_PUBLISHED``).

    ``load_pass`` groups the layered files of one ``load_hermes_dotenv`` call: within a pass a later layer
    (project, managed) still sees the earlier layer's output, as it always did; only OTHER passes' output
    is peeled. A bare call (``hermes send``'s direct reload) is its own pass, with no managed layer after
    it: it leaves the names the managed ``.env`` pinned at startup alone."""
    assignments = _parse_dotenv_file(path)
    pinned = pinned_env_keys() if load_pass is None else frozenset()
    with _DOTENV_LOCK:
        if load_pass is None:
            load_pass = next(_DOTENV_PASSES)
        resolved = _resolve_dotenv_assignments(assignments, _dotenv_lookup_env(load_pass), override=override)
        for name, value in resolved.items():
            if value is None or (not override and name in os.environ) or process_env_key(name) in pinned:
                continue
            if is_launch_only_env_key(name):
                _warn_launch_only_key(f"dotenv {path}", name)
                continue  # deployment bootstrap knob (#135200, #144685)
            current = os.environ.get(name)
            record = _DOTENV_PUBLISHED.get(name)
            ours = record is not None and current == record[1]
            if name in _SPAWN_CREDENTIAL_KEYS and current and not ours:
                continue  # parent-minted per-process credential: .env must not split it from the parent
            # Ours and untouched since → keep the original baseline; anything else is a newer outside value.
            baseline = record[0] if ours else current
            if name == "PATH":
                remember_inherited_path()  # a new terminal never reads this file; doctor judges that PATH
            os.environ[name] = value
            _DOTENV_PUBLISHED[name] = (baseline, value, load_pass)
            if value.strip():
                _release_bridge_claim(name)
    # Every key this file defines, for the launch-residue strip: dotenv never unsets, so a key later
    # removed from the launch .env stays in os.environ and a re-parse of the file no longer names it.
    # Managed keys are recorded separately: they are administrator policy, not launch-profile residue.
    # Launch-only keys are recorded nowhere: they were never published, so a leftover file entry must
    # not strip the launch value from a routed child either (#135200).
    (_MANAGED_DOTENV_KEYS if managed else _LOADED_DOTENV_KEYS).update(
        name for name, value in assignments
        if not is_launch_only_env_key(name) and (value is not None or not managed))  # a bare name pins nothing
    _sanitize_loaded_credentials()  # httpx encodes headers as ASCII


_LAUNCH_ONLY_WARNED: set[tuple[str, str, str]] = set()


def _warn_launch_only_key(source: str, name: str) -> None:
    """Log a skipped launch-only key once per (profile home, source, name): the gateway reloads
    ``.env`` every turn, and a multiplex process serves several homes that each deserve the warning."""
    marker = (hermes_home_key(), source, name)
    if marker not in _LAUNCH_ONLY_WARNED:
        _LAUNCH_ONLY_WARNED.add(marker)
        logger.warning("%s: ignoring launch-only key %s — only the launch environment may set it",
                       source, name)


def bridge_config_scalars(cfg: dict, target) -> None:
    """Copy top-level ``config.yaml`` scalars into ``target`` (env or scope mapping) where unset.

    Launch-only keys are refused like a ``.env`` entry: config.yaml is user-writable, so a
    ``HERMES_MANAGED_DIR:`` line there must not repoint the managed scope (#135200, #144685).
    The backend selector is refused too: the backend is what serves config, so a value it served
    must not replace it (D11), and a file deployment switched to another backend mid-process
    stops reading the managed config.yaml. So are the names the selected backend protects: they
    decide where it asks for config and which credential it sends there."""
    from hermes_cli.config_backend import BACKEND_ENV, get_config_backend

    protected = get_config_backend().protected_env_names() | {BACKEND_ENV}
    for name, value in cfg.items():
        if not isinstance(value, (str, int, float, bool)) or name in target:
            continue
        if is_launch_only_env_key(name):
            _warn_launch_only_key("config.yaml", name)
            continue
        if name.upper() in protected:
            logger.warning("config.yaml: ignoring %s — only the environment or a .env may set how the "
                           "config backend is selected and reached", name)
            continue
        target[name] = str(value)


def _dotenv_assignments(path: Path) -> list:
    """``(name, raw value)`` pairs of one dotenv file as the loader will see it once
    ``_sanitize_env_file_if_needed`` has run: :func:`_parse_dotenv_file` plus the sanitizer's UTF-16
    rewrite and NUL strip, for the pre-boot bootstrap reads that run before the sanitizer."""
    return _parse_dotenv_file(path, decode_utf16=True, strip_nul=True)


def _home_runs_elsewhere(home: Path) -> bool:
    """Whether a plugin runs the profile at *home* elsewhere (``hermes_cli.profiles_run_elsewhere``).

    That backend writes the home, so no dotenv load on this host takes anything from it: no
    ``.env``, no ``.op.env``, no ``secrets:`` source. The load at the import of every ``hermes``
    start is one of them, and it runs before any command can refuse. The backend itself is denied
    the marker folder and loads its own files as before. A marker folder that cannot be read counts
    as marked for every home, as it does for running a profile. For a home that is not marked this
    is one path resolve and one listing of a folder that is not there.
    """
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_for_home

    return run_elsewhere_for_home(home) is not None


def load_launch_home_dotenv(home: Path, project_env: Path) -> bool:
    """:func:`load_hermes_dotenv` for a process's launch home; returns whether a plugin runs that
    home's profile elsewhere, asked once for the load and for the caller.

    The backend that writes a marked home's ``.env`` writes its ``config.yaml`` too. A caller that
    copies ``config.yaml`` settings into the process environment (``gateway.run`` at import: every
    top-level scalar under its own name, among others) copies none of them when this is True, or
    that backend would choose ``LD_PRELOAD`` or a proxy for this process and the programs it starts.
    """
    elsewhere = _home_runs_elsewhere(home)
    load_hermes_dotenv(hermes_home=home, project_env=project_env, home_elsewhere=elsewhere)
    return elsewhere


def _bootstrap_env(home: Path | None = None, project_env: Path | None = None, *,
                   home_elsewhere: bool | None = None) -> dict:
    """The process env as ``load_hermes_dotenv`` leaves it for the names its dotenv layers define:
    the home's ``.env`` (override), ``.op.env`` (fills gaps, only without a process
    ``OP_SERVICE_ACCOUNT_TOKEN``), the caller's *project_env* (fills gaps when the home has a
    ``.env``, else overrides) and the managed ``.env`` (override, last); ``${VAR}`` resolved, the
    loader's parser. A home whose profile a plugin runs elsewhere has no layer of its own here
    (*home_elsewhere* is a caller's answer to that; None asks).
    Read-only: nothing is published and no file is rewritten (sanitizing imports
    hermes_cli.config, whose import-time config read must not run before the backend is decided)."""
    home = Path(home) if home is not None else _process_hermes_home()
    env = dict(os.environ)
    user_env = home / ".env"
    elsewhere = _home_runs_elsewhere(home) if home_elsewhere is None else home_elsewhere
    layers: list[tuple[Path, bool]] = [] if elsewhere else [(user_env, True)]
    if not elsewhere and not os.environ.get("OP_SERVICE_ACCOUNT_TOKEN"):
        layers.append((home / ".op.env", False))
    if project_env is not None:
        layers.append((Path(project_env), elsewhere or not user_env.exists()))
    try:
        from hermes_cli import managed_scope

        managed_dir = managed_scope.get_managed_dir()
    except Exception:  # health: allow BLE001 -- managed scope never blocks startup, as in _apply_managed_env
        managed_dir = None
    if managed_dir is not None:
        layers.append((managed_dir / ".env", True))
    for path, override in layers:
        try:
            assignments = _dotenv_assignments(path)
        except OSError:
            continue
        resolved = _resolve_dotenv_assignments(assignments, env, override=override)
        for name, value in resolved.items():
            if value is not None and (override or name not in env):
                env[name] = value
    return env


def selected_config_backend_name(home: Path | None = None) -> str:
    """The config backend ``load_hermes_dotenv`` selects for *home*, decided without loading or
    booting anything. For a caller that must decide before Hermes starts (Docker stage2 skips the
    config-file migration in remote mode, D12)."""
    from hermes_cli.config_backend import BACKEND_ENV

    return (_bootstrap_env(home).get(BACKEND_ENV) or "").strip().lower() or "file"


def apply_config_bootstrap_env(backend_names, home: Path | None = None, project_env: Path | None = None, *,
                               home_elsewhere: bool | None = None) -> None:
    """Publish ``backend_names(kind)`` (the selected backend's deployment and credential, D26/D32) from the
    launch home's ``.env`` and the managed ``.env``, with the values ``load_hermes_dotenv`` gives
    them. Called before the first config read of a process, which can come before
    ``load_hermes_dotenv`` (``hermes_cli.config`` reads config at import time): the backend is
    selected and authenticated from the same deployment either way. A file deployment gets only its
    selector (the file backend needs nothing else before boot); values the process env holds and
    no file defines are left alone; ``load_hermes_dotenv`` later publishes the same values."""
    from agent.safe_worker_policy import worker_config_snapshot
    from hermes_cli.config_backend import BACKEND_ENV

    # A frozen-policy worker reads no profile dotenv (``load_hermes_dotenv`` returns early there):
    # its bootstrap supplied the process env explicitly, so nothing is published from the files.
    if worker_config_snapshot() is not None:
        return
    env = _bootstrap_env(home, project_env, home_elsewhere=home_elsewhere)
    # The selector itself always, so a file deployment is not read as another kind meanwhile.
    names = {BACKEND_ENV} | set(backend_names((env.get(BACKEND_ENV) or "").strip().lower() or "file"))
    for name in names:
        value = env.get(name)
        if value is not None and os.environ.get(name) != value:
            os.environ[name] = value


def _dotenv_rewrite(raw: bytes) -> str | None:
    """The gateway's UTF-8 replacement text, or None to parse the original bytes instead."""
    from hermes_cli.config import _sanitize_env_lines

    # UTF-32 LE shares its prefix with UTF-16 LE. Never rewrite a UTF-32 file.
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return None
    utf16 = raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    try:
        with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-16" if utf16 else "utf-8-sig",
                              errors="strict" if utf16 else "replace", newline=None) as stream:
            original = stream.readlines()
    except UnicodeDecodeError:
        return None
    if not utf16 and original and original[0].startswith("\ufffd"):
        return None  # Don't persist undecodable leading bytes as part of the first key.
    sanitized = _sanitize_env_lines([line.replace("\x00", "") for line in original])
    return "".join(sanitized) if utf16 or sanitized != original else None


def dotenv_text_for_load(raw: bytes) -> str:
    """Read-only equivalent of sanitizing the file before the gateway's dotenv parser reads it."""
    replacement = _dotenv_rewrite(raw)
    if replacement is not None:
        raw = replacement.replace("\n", os.linesep).encode("utf-8")
    return decode_dotenv_bytes(raw)


def _sanitize_env_file_if_needed(path: Path) -> None:
    """Pre-sanitize a .env file before python-dotenv reads it. Sniffs a leading BOM *before* any text
    decode: UTF-16 (Notepad "Unicode") is rewritten as clean UTF-8; UTF-32 is refused (left untouched) so
    we never fall through to the errors=replace corruption path."""
    if not path.exists():
        return
    try:
        raw = path.read_bytes()
        sanitized = _dotenv_rewrite(raw)
    except Exception:
        return  # best effort, including early bootstrap before config is available
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        path_key = str(path.resolve())
        if path_key not in _WARNED_UTF32_PATHS:
            _WARNED_UTF32_PATHS.add(path_key)
            logger.warning("Skipping .env sanitize for %s: UTF-32 BOM detected; "
                           "leaving file untouched to avoid corruption", path)
        return
    try:
        if sanitized is not None:
            fd, tmp = mkstemp_beside(path, suffix=".tmp", prefix=".env_")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(sanitized)
                    f.flush()
                    os.fsync(f.fileno())
                atomic_replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
    except Exception:
        pass  # best-effort — don't block gateway startup


def dotenv_unreadable(path: Path) -> bool:
    """True when *path* exists but this process may not read it."""
    try:
        with open(path, "rb"):
            return False
    except PermissionError:
        return True
    except OSError:  # missing, or a failure that is not a refusal
        return False


class DotenvNotUtf8(OSError):
    """A ``.env`` with a quoted value over several lines that is not UTF-8: removing an assignment from it would
    re-encode every other byte, so it is refused."""


def remove_whole_dotenv_assignments(env_path: Path, key: str, write) -> bool | None:
    """Remove every assignment of *key* from the ``.env`` at *env_path* whole, as python-dotenv reads it, when the
    file holds a quoted value over several lines or assigns *key* under a quoted name; every other byte stays
    (the blank lines before one included), written once by ``write(path, lines, preserve_mode=True, newline="")``.
    Returns whether one was removed, or None for any other file (the line-by-line edit is exact there). A file
    that is not UTF-8 with an assignment to remove raises :class:`DotenvNotUtf8`; with none it is left alone."""
    raw = env_path.read_bytes()
    if not dotenv_multiline(raw) and not _quoted_name(raw, key):
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        if key in dotenv_assigned(raw):
            raise DotenvNotUtf8(f"{env_path} is not UTF-8 text, so {key} cannot be removed from it safely: remove "
                                f"it there by hand") from None
        return False
    bom = "\ufeff" if text.startswith("\ufeff") else ""
    kept, found = [bom], False
    for binding in parse_dotenv_bindings_text(text[len(bom):]):
        if binding.key == key and not binding.error:
            lead = binding.original.string[:len(binding.original.string) - len(binding.original.string.lstrip())]
            kept.append(lead[:lead.rfind("\n") + 1])
            found = True
        else:
            kept.append(binding.original.string)
    if found:
        write(env_path, ["".join(kept)], preserve_mode=True, newline="")  # its own line endings, once
    return found


def save_whole_dotenv_assignment(env_path: Path, key: str, new_line: str, write) -> bool:
    """Put *new_line* (``KEY=value`` and a newline) in place of the first assignment of *key* and drop the later
    ones, in the same files and by the same whole-assignment rule as :func:`remove_whole_dotenv_assignments`; a
    new key goes last. False, with nothing written, for any other file (the line-by-line edit is exact there).
    Bytes that are not UTF-8 are replaced, as in the line-by-line edit."""
    raw = env_path.read_bytes()
    if not dotenv_multiline(raw) and not _quoted_name(raw, key):
        return False
    from hermes_cli.config import _env_line_defines_key, _env_var_policy_name
    name = _env_var_policy_name(key)  # Windows names ignore case
    text = raw.decode("utf-8", errors="replace")
    bom = "\ufeff" if text.startswith("\ufeff") else ""
    eol = "\r\n" if "\r\n" in text else "\n"
    new_line = new_line.rstrip("\n") + eol
    kept, found = [bom], False
    todo = list(parse_dotenv_bindings_text(text[len(bom):]))
    while todo:
        binding = todo.pop(0)
        original = binding.original.string
        body = original.lstrip()
        first, _, rest = body.partition("\n")
        broken = binding.error and _env_line_defines_key(first, key)
        if not broken and (binding.error or _env_var_policy_name(binding.key or "") != name):
            kept.append(original)
            continue
        lead = original[:len(original) - len(body)]
        kept += [lead[:lead.rfind("\n") + 1], "" if found else new_line]
        found = True
        if broken:  # an unclosed quote: only its own line goes, and what follows reads differently without it
            todo = list(parse_dotenv_bindings_text(rest + "".join(b.original.string for b in todo)))
    if not found:
        kept += ["" if text.endswith("\n") else eol, new_line]
    write(env_path, ["".join(kept)], preserve_mode=True, newline="")
    return True


def _load_user_dotenv(path: Path, *, load_pass: int, override: bool = True) -> bool:
    """Load a profile env file (``.env``, or ``.op.env`` with ``override=False``); False when it exists
    but cannot be read and managed scope pins ``terminal.backend``. A sandbox launcher withholds the
    file, passes the keys it allows in as environment and pins the backend. Without that pin the
    ``PermissionError`` propagates: the file may be the only place the backend is set, and skipping it
    would run terminal commands on the host."""
    try:
        _load_dotenv_with_fallback(path, override=override, load_pass=load_pass)
    except PermissionError:
        from hermes_cli import managed_scope

        if managed_scope.pinned_terminal_backend() is None:
            raise
        if str(path) not in _WARNED_UNREADABLE_PATHS:
            _WARNED_UNREADABLE_PATHS.add(str(path))
            logger.warning("Cannot read %s; managed scope pins terminal.backend, so it loads as absent", path)
        return False
    return True


def load_hermes_dotenv(
    *,
    hermes_home: str | os.PathLike | None = None,
    project_env: str | os.PathLike | None = None,
    load_external_secrets: bool = True,
    home_elsewhere: bool | None = None,
) -> list[Path]:
    """Load Hermes env files: ``~/.hermes/.env`` overrides stale shell exports; project ``.env`` is a dev
    fallback that only fills gaps when the user env exists (and overrides shell vars when it does not).
    *home_elsewhere* is a caller's answer to :func:`_home_runs_elsewhere` for the home; None asks."""
    from agent.safe_worker_policy import worker_config_snapshot
    from hermes_cli.terminal_notify import claim_osc7577_token

    # Every entry point loads its env here first: the pane's OSC 7577 token leaves os.environ before a
    # secret source (or anything after it) can start a child that inherits it.
    claim_osc7577_token()
    # The private bootstrap supplies credentials explicitly; do not rehydrate
    # profile behavior, external secret plugins, or managed env in this worker.
    if worker_config_snapshot() is not None:
        return []
    _capture_launch_environ()
    # Process home on purpose (never the per-turn override): a startup .env load must not follow a routed
    # profile — see the multiplex guard below.
    from hermes_constants import get_process_hermes_home
    home_path = Path(hermes_home) if hermes_home else get_process_hermes_home()

    # Multiplex gateway: while a routed profile-home override is active, copying that profile's .env
    # into os.environ would expose its credentials to sibling turns and every spawned child. The launch
    # home's own .env is process configuration and still loads: the launch profile's scoped bodies bind
    # an override naming the launch home too, and skipping it hid launch-only credentials such as a
    # fallback_providers key from the process env (#125530). Both the load's target AND the active
    # home must be the launch home: a launch-targeted load inside a FOREIGN turn re-bridges terminal.*
    # from the config the override resolves to, i.e. the routed profile's cwd into the shared env.
    # External sources still refresh against the profile mapping.
    # (``is_multiplex_active()`` is also true, context-locally, for a routed cron fire in the desktop
    # backend — see ``cron.scheduler_provider.routed_profile_fire``.)
    from agent.secret_scope import is_multiplex_active
    from hermes_constants import get_hermes_home, get_hermes_home_override

    launch_home = _process_hermes_home().resolve()
    if (is_multiplex_active() and get_hermes_home_override() is not None
            and (home_path.resolve() != launch_home or get_hermes_home().resolve() != launch_home)):
        home_key = hermes_home_key(home_path)
        if home_key not in _SCOPED_SKIP_LOGGED:
            _SCOPED_SKIP_LOGGED.add(home_key)
            logger.debug("multiplex: skipping process-global dotenv load for routed "
                         "profile home %s (credentials resolve via the profile scope)", home_path)
        if load_external_secrets:
            from hermes_cli import _early_recovery

            if not _early_recovery._should_skip_external_secret_sources():
                hydrate_profile_secret_sources(home_path)
        return []

    loaded: list[Path] = []
    user_env = home_path / ".env"
    project_env_path = Path(project_env) if project_env else None
    load_pass = next(_DOTENV_PASSES)  # one pass: later layers below see the earlier layers' output

    # Before anything below imports hermes_cli.config (the .env sanitizer does), whose import-time
    # config read selects and boots the backend: publish the deployment and plane credential from
    # THIS load's layers, the project .env included, with the precedence the loads below give them.
    from hermes_cli.config_backend import bootstrap_deployment

    # While a plugin runs this profile elsewhere, that backend writes the home: nothing in it is
    # loaded here. Its .env and .op.env count as absent and no secrets: source is resolved. The
    # project .env, the managed .env and the terminal bridge below are the host's own and apply.
    # Asked once per load, or answered by the caller; the bootstraps reuse it.
    elsewhere = _home_runs_elsewhere(home_path) if home_elsewhere is None else home_elsewhere
    bootstrap_deployment(home_path, project_env_path, home_elsewhere=elsewhere)

    has_user_env = not elsewhere and user_env.exists()
    if has_user_env:  # normalize formatting / strip NULs before parsing
        _sanitize_env_file_if_needed(user_env)
    if project_env_path and project_env_path.exists():
        _sanitize_env_file_if_needed(project_env_path)

    if has_user_env and _load_user_dotenv(user_env, load_pass=load_pass):
        loaded.append(user_env)
        _clear_known_keys_missing_from_dotenv(user_env)  # mirrors reload_env(): inherited keys must not leak

    # .op.env AFTER .env so .env wins, but the bootstrap OP_SERVICE_ACCOUNT_TOKEN reaches
    # apply_onepassword_secrets() even in cron with no shell state; gitignored so the token never enters
    # the committed .env. override=False lets a systemd `EnvironmentFile=-…/.op.env` token win.
    op_env = home_path / ".op.env"
    if not elsewhere and op_env.exists() and not os.environ.get("OP_SERVICE_ACCOUNT_TOKEN"):
        _load_user_dotenv(op_env, load_pass=load_pass, override=False)

    if project_env_path and project_env_path.exists():
        _load_dotenv_with_fallback(project_env_path, override=not has_user_env, load_pass=load_pass)
        loaded.append(project_env_path)

    # The override=True loads above wrote the raw .env line (``__BITWARDEN_MANAGED__`` placeholder, stale
    # token) back over a value an external source resolved on an earlier call, and the source pass below is a
    # once-per-home no-op — so the clobber stuck for the life of the process (#74265). Re-assert only what the
    # source is authoritative for; managed scope, applied last with override=True, still wins on purpose.
    if _SECRET_SOURCE_RESTORE_BY_HOME:
        for name, value in _SECRET_SOURCE_RESTORE_BY_HOME.get(hermes_home_key(home_path), {}).items():
            if os.environ.get(name) != value:
                os.environ[name] = value

    # The config backend is selected here — after the .env files, before the first config.yaml read
    # (``_apply_external_secret_sources`` reads ``secrets:``) — so an unavailable backend stops the
    # process before any reader could fall back to defaults (config-config design §4.4, D11/D32). A
    # remote backend fetches this home's config here, failing closed; the file backend does nothing.
    from hermes_cli.config_backend import get_config_backend

    # The administrator-managed .env is part of the deployment the backend boots from (it may be
    # where the selector, plane URL or instance id live). The override=True loads above may have
    # replaced those names with the home's values, so re-publish the deployment names (only those)
    # with the bootstrap precedence -- managed last -- before the boot. The full managed overlay
    # still applies once, last below, where it keeps its precedence over secret-source results.
    bootstrap_deployment(home_path, project_env_path, home_elsewhere=elsewhere)
    get_config_backend().boot(home_path)

    # External sources are skipped for the updater (dotenv + managed env still load): ``update`` must not
    # import optional secret-manager libs (Bitwarden → cryptography → _rust.pyd) into the process replacing
    # that env on Windows, and a fresh retry after a deferred dependency install would otherwise make the
    # self-lock preflight exit 2 again.
    from hermes_cli import _early_recovery

    # External secret sources are skipped in two updater situations: 1. ``load_external_secrets=False`` —
    # the caller is an ``update`` invocation that must not import optional secret-manager libraries
    # (Bitwarden → cryptography → ``_rust.pyd``) into the process that replaces that same environment on
    # Windows (#73381, #86735). 2. A fresh ``hermes update`` retry just completed a deferred dependency
    # install before importing this module. Do not remap native secret-source dependencies in that same
    # updater process or the self-lock preflight will recreate the marker and exit 2 again. Dotenv and
    # managed env still load in both cases; only external source resolution is unnecessary for the updater.
    if load_external_secrets and not elsewhere and not _early_recovery._should_skip_external_secret_sources():
        _apply_external_secret_sources(home_path)
    _apply_managed_env(load_pass=load_pass)

    # config.yaml owns terminal.*, but the override=True loads above let a stale TERMINAL_ENV=docker in
    # ~/.hermes/.env win on every reload and flip the backend mid-session in long-lived processes.
    # Re-apply the explicit terminal keys LAST, after the managed overlay, so the merged config lands.
    # config.yaml is the documented source of truth for terminal.* settings, but the dotenv loads above run
    # with override=True — so a stale TERMINAL_ENV=docker left in ~/.hermes/.env (e.g. written by an older
    # `hermes setup` before the user switched terminal.backend in config.yaml) silently wins again on every
    # reload. Startup launchers bridge config→env once, but long-lived processes (gateway per-turn reload,
    # cron standalone runs) call load_hermes_dotenv() repeatedly and used to flip the effective backend back
    # to the stale .env value mid-session (#29186, #67323).
    _reapply_terminal_config_bridge(home_path)

    return loaded


def _reapply_terminal_config_bridge(home_path: Path, env: dict[str, str] | None = None) -> None:
    """Re-assert config.yaml's explicit ``terminal.*`` keys over reloaded .env via the single shared bridge
    ``apply_terminal_config_to_env`` (also used by terminal_tool and the TUI/dashboard launchers) so the
    semantics can't drift between sites. *env* is a staged mapping to settle instead of ``os.environ``;
    config.yaml's ``${VAR}`` refs then read it too. Unless a gateway runner lives in this process, its
    ``TERMINAL_CWD`` is kept: it is the folder the CLI selected (its launch dir for a local backend, ``-w``,
    ``/resume``) or a ``.env`` line, not a config.yaml mirror. ``gateway.run`` merely imported is no sign
    of a runner, and it is never imported here (its import reloads ``.env`` itself)."""
    runner = getattr(sys.modules.get("gateway.run"), "_gateway_runner_ref", lambda: None)()
    cwd = None if env is None or runner is not None else env.get("TERMINAL_CWD")
    try:
        if Path(home_path).resolve() != _process_hermes_home().resolve():
            return
        from hermes_cli.config import apply_terminal_config_to_env

        with refs_read_from(os.environ if env is None else env):
            apply_terminal_config_to_env(env=env)
    except Exception:
        pass
    if env is not None and cwd is not None:
        env["TERMINAL_CWD"] = cwd
    if env is not None:  # reload_env's staged copy of os.environ: a session's claimed folder still wins
        from hermes_cli.terminal_env import reapply_session_cwd_claim
        reapply_session_cwd_claim(env, staged_process_env=True)


def _apply_managed_env(*, load_pass: int | None = None) -> None:
    """Apply the managed-scope .env last, with override, so it beats user/shell. Does NOT stop the agent
    from later mutating os.environ (v1 relies on filesystem permissions). Fail-open: never blocks startup."""
    try:
        from hermes_cli import managed_scope

        managed_dir = managed_scope.get_managed_dir()
    except Exception:
        return
    if managed_dir is None:
        return
    managed_env = managed_dir / ".env"
    if not managed_env.exists():
        return
    _sanitize_env_file_if_needed(managed_env)
    _load_dotenv_with_fallback(managed_env, override=True, load_pass=load_pass, managed=True)


def _revoke_secret_source_writes(home_path: Path, *, keep) -> None:
    """Take back what a source wrote into ``os.environ`` for *home_path* once nothing backs it.

    ``keep(name, source)`` says which recorded writes are still owned. Every other write is revoked,
    but only while ``os.environ`` still holds exactly the value the source wrote: a value another owner
    replaced since (the profile's ``.env``, the administrator-managed ``.env``, a shell export, a later
    source) is theirs and stays. A revoked name gets back the value it held before the source's first
    write, or is removed when it had none."""
    home_key = hermes_home_key(home_path)
    writes = _SECRET_SOURCE_WRITES_BY_HOME.get(home_key)
    claims = _RELEASED_BRIDGE_CLAIMS_BY_HOME.get(home_key)
    # The frozen launch env's copies of this home's writes, revoked by their own record: the
    # os.environ record may be gone or retargeted since (another writer, a failed fetch).
    policy = _launch_policy()
    if policy is not None:
        for name, source in policy._launch_env_source_writes(home_key).items():
            if not keep(name, source):
                policy._revoke_launch_env_write(home_key, name)
    if not writes and not claims:
        return
    try:
        owned_by_dotenv = set(load_env_file(Path(home_path) / ".env")) | _MANAGED_DOTENV_KEYS
    except Exception:
        owned_by_dotenv = set(_MANAGED_DOTENV_KEYS)
    _revoke_value_writes(home_key, writes or {}, keep, owned_by_dotenv)
    _restore_bridge_claims(home_key, claims or {}, keep, owned_by_dotenv)


def _restore_bridge_claims(home_key: str, claims: dict, keep, owned_by_dotenv: set) -> None:
    """Give a revoked source's name back to the YAML bridge when it again holds the bridged value."""
    from gateway.bridged_env import BRIDGED_ENV_MARKER_PREFIX, bridged_env_digest

    kept = {name: claim for name, claim in claims.items() if keep(name, claim[0])}
    for name, (_source, marker) in claims.items():
        if name not in kept and name not in owned_by_dotenv and bridged_env_digest(os.environ.get(name)) == marker:
            os.environ[BRIDGED_ENV_MARKER_PREFIX + name] = marker
    if kept:
        _RELEASED_BRIDGE_CLAIMS_BY_HOME[home_key] = kept
    else:
        _RELEASED_BRIDGE_CLAIMS_BY_HOME.pop(home_key, None)


def _revoke_value_writes(home_key: str, writes: dict, keep, owned_by_dotenv: set) -> None:
    if not writes:
        return
    kept: dict[str, tuple[str, str, str | None]] = {}
    for name, (source, value, prior) in writes.items():
        if keep(name, source):
            kept[name] = (source, value, prior)
            continue
        if name not in owned_by_dotenv and os.environ.get(name) == value:
            if prior is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = prior
        still_attributed = any(
            other.get(name, ("",))[0] == source
            for key, other in _SECRET_SOURCE_WRITES_BY_HOME.items() if key != home_key)
        if _SECRET_SOURCES.get(name) == source and not still_attributed:
            _SECRET_SOURCES.pop(name, None)
    if kept:
        _SECRET_SOURCE_WRITES_BY_HOME[home_key] = kept
    else:
        _SECRET_SOURCE_WRITES_BY_HOME.pop(home_key, None)


def _refuse_protected_env_from_sources(report, backend=None, environ_before=None, env=None, *, routed_home=None) -> None:
    """D32: the config backend's own credential (which plane, which agent, which token) must never
    come from a secret source — a source that could change it could point config at another plane.
    Exits (the backend is unusable), even when the pre-existing value won.

    *backend* is the backend selected BEFORE the sources ran: judging by the backend selected after
    them would let a source that writes ``HERMES_CONFIG_BACKEND=file`` switch remote mode off and
    disarm this very check. The selector itself is never a source's to change, under any backend:
    a source's write to it is reverted in *env* (the mapping the sources wrote into; default
    ``os.environ``) to its *environ_before* value before anything else.

    Startup runs the sources against a private staging copy of the environment and calls this
    BEFORE publishing it (:func:`_publish_staged_env`), so a refused value is never visible to a
    concurrent request — the poller reads the plane URL and credential live from ``os.environ``."""
    if env is None:
        env = os.environ
    from hermes_cli.config_backend import BACKEND_ENV, ConfigBackendUnavailable, get_config_backend

    if backend is None:
        backend = get_config_backend()
    supplied = set(report.provenance)
    for src in report.sources:
        supplied.update(getattr(src, "skipped_existing", ()) or ())
    protected = backend.protected_env_names() | {BACKEND_ENV}
    clash = sorted(supplied & protected)
    if not clash:
        return
    if environ_before is not None:  # undo the source's writes to protected names before deciding
        for name in clash:
            if name in environ_before:
                env[name] = environ_before[name]
            else:
                env.pop(name, None)
    if not backend.protected_env_names():
        # The file backend has no plane credential: only the selector clashed. Reverted, and dropped
        # from the report so no provenance/snapshot re-applies it later; keep going.
        for name in clash:
            report.provenance.pop(name, None)
            for src in report.sources:
                for bucket in (getattr(src, "applied", None), getattr(src, "skipped_existing", None)):
                    if isinstance(bucket, list) and name in bucket:
                        bucket.remove(name)
        print(f"  Secret sources: ignored {BACKEND_ENV} from a secrets: source (the config backend is "
              "chosen by .env or the process environment only).", file=sys.stderr)
        return
    outcome = (f"Hermes does not serve profile home {routed_home} with it." if routed_home is not None
               else "Hermes does not start with it.")
    raise ConfigBackendUnavailable(
        f"A secrets: source supplies {', '.join(clash)}, which the {backend.name!r} config "
        "backend uses to reach its config plane. That credential must come from auth.json or .env, never "
        f"from a secret source; remove the mapping. {outcome}")


def _publish_staged_env(staged: dict, environ_before: dict) -> None:
    """Copy into ``os.environ`` exactly the names the sources set in *staged* (value differs from
    *environ_before*). Sources only ever set names, so nothing is removed; a name nobody's source
    touched is left alone even if another thread changed it meanwhile."""
    for name, value in staged.items():
        if environ_before.get(name) != value:
            os.environ[name] = value
            _release_bridge_claim(name)


def _apply_external_secret_sources(home_path: Path) -> None:
    """Pull secrets from every enabled external source into env — AFTER dotenv (sources need .env bootstrap
    tokens), BEFORE Hermes reads credentials; failures never block startup. Precedence/conflicts/provenance
    live in ``registry.apply_all``; this wrapper owns the once-per-home guard, the post-apply ASCII sweep,
    the ``_SECRET_SOURCES`` map and status lines."""
    home_key = hermes_home_key(home_path)
    if home_key in _APPLIED_HOMES:
        return

    # A new pass supersedes any earlier #166299 retry marker: the latch below re-adds it only when
    # THIS report was all ok and only the command helper's empty map blocked latching, so early
    # returns and failing reports cannot leave secret_sources_ready() true from a stale marker.
    # An apply that starts on an attempted home is a retry: its ownership reports retry_pending
    # for as long as it runs (#170910 F1).
    # ... and the retry ownership is published in the SAME record-lock acquisition that retires the
    # marker (#170910 P1 delta): a loop-side scope read between two acquisitions saw neither marker
    # and hydrated the retryable home inline on the loop.
    retry = _retire_attempted_marker_for_retry(home_key)
    try:
        _apply_external_secret_sources_attempt(home_path, home_key)
    finally:
        _end_hydration_ownership(home_key, retry=retry)


def _apply_external_secret_sources_attempt(home_path: Path, home_key: str) -> None:
    """One registered process-global apply pass (see :func:`_apply_external_secret_sources`)."""
    # Neither early return marks the home applied: a malformed config.yaml would otherwise permanently
    # disable secret loading for this process, and an unmarked home picks up a config change on the next
    # load (the signature-cached read is cheap).
    try:
        cfg = _load_secrets_config(home_path)
    except Exception:  # health: allow BLE001 -- fail-open secret-source boundary: an unreadable config must not block startup
        # See #40597.
        return
    # No source configured / enabled any more: whatever one wrote earlier is no longer backed (#126982
    # review). A config READ failure above keeps them — fail-open, same as the fetch-failure path below.
    if not cfg:
        _revoke_secret_source_writes(home_path, keep=lambda _name, _source: False)
        _publish_live_source_values(home_key, home_path, {})
        return

    # Defer the registry import until a source is enabled — bitwarden eagerly loads cryptography._rust.pyd,
    # which makes the Windows updater self-lock before its preflight. Detect by *shape* (dict with enabled
    # flag), not names, so plugin/test sources pass and a plain dict entry never forces the crypto load.
    any_enabled = any(isinstance(v, dict) and v.get("enabled") is True for v in cfg.values())
    if not any_enabled:
        _revoke_secret_source_writes(home_path, keep=lambda _name, _source: False)
        _publish_live_source_values(home_key, home_path, {})
        return

    try:
        from agent.secret_sources.registry import apply_all, enabled_source_names
    except ImportError:
        return

    # Revoke a removed/disabled source's writes BEFORE the pass: left in place, its stale value would make
    # a still-enabled source that supplies the same name skip it as pre-existing (``skipped_existing``).
    try:
        active = enabled_source_names(cfg, home_path)
    except Exception:  # health: allow BLE001 -- fail-open secret-source boundary: unknown active set revokes nothing
        active = None
    if active is not None:
        _revoke_secret_source_writes(home_path, keep=lambda _name, source: source in active)
    environ_before = dict(os.environ)
    # Read the capture state AFTER the copy (and before the publish: see _record_secret_source_writes):
    # an activation landing first is then seen as captured, so an adopted prior always predates capture.
    policy = _launch_policy()
    launch_env_captured = policy is not None and policy._launch_env_captured()
    # Latched before the sources run: a source must not be able to re-select the backend (D32).
    from hermes_cli.config_backend import get_config_backend

    backend_before = get_config_backend()

    # The sources write into a private staging copy, published only after the D32 check: written
    # straight into os.environ, a forbidden plane URL or credential would be live for any request
    # (the config poller, another thread's write) until the check reverted it.
    staged = dict(environ_before)
    try:
        report = apply_all(cfg, home_path, environ=staged)
    except Exception:  # health: allow BLE001 -- fail-open secret-source boundary: one failing source must not block startup
        return

    if not report.sources:  # no source enabled: keep retrying cheaply so flipping one on takes effect
        _publish_live_source_values(home_key, home_path, {})
        return
    _refuse_protected_env_from_sources(report, backend_before, environ_before, env=staged)
    _publish_staged_env(staged, environ_before)

    # A real fetch attempt happened (success OR error): mark the home so the 3-5 import-time calls per
    # startup don't re-fetch / re-print (error retries are opt-in via reset_secret_source_cache()).
    # The command helper answering ok with nothing that parses as a KEY=VALUE map is a misconfiguration
    # the user can fix in-process: leave that home unmarked so the fix applies without a restart
    # (#166299). Only the command source's case is exempt; an ok source whose warnings are failed reads
    # (1Password, Bitwarden) still latches. A successful other source in the same report must not latch
    # it either, or fixing the helper would still be skipped until restart. Marking AFTER the attempt
    # keeps the earlier failure paths retryable. When every source was ok and only the command helper's
    # empty map blocked latching, record the home as settled for loop-side callers without putting it
    # in the retry cache, so secret_sources_ready() is True while the next in-process apply retries.
    with _SECRET_SOURCE_RECORD_LOCK:
        if _should_latch(report):
            _APPLIED_HOMES.add(home_key)
            _ATTEMPTED_HOMES.discard(home_key)
        elif all(src.result.ok for src in report.sources):
            _ATTEMPTED_HOMES.add(home_key)
        else:
            _ATTEMPTED_HOMES.discard(home_key)

    if report.applied_any:
        _sanitize_loaded_credentials()  # vault values carry the same copy-paste corruption risk as .env
        for name, applied in report.provenance.items():
            _SECRET_SOURCES[name] = applied.source

    # Snapshot EVERY name a source supplied, not just the newly applied ones. A name the source supplied
    # but the pre-existing process value won (``skipped_existing``) is still this home's effective value
    # for it — and on the unscoped path os.environ IS this home's environment. Skipping those names
    # latched an EMPTY snapshot whenever the key was already in the env: after the first cron/plugin
    # re-pull (the previous apply's own write-back shadows every key) or from boot under systemd
    # ``EnvironmentFile=``. Under multiplex the scope is the only credential source, so an empty
    # snapshot failed every default-profile turn for the process lifetime (#102041).
    values: dict[str, str] = {}
    supplied = _record_supplied_names(report)
    _record_released_bridge_claims(home_key, report, supplied, environ_before)
    for name in supplied:
        if name in os.environ:
            values[name] = os.environ[name]
            _release_bridge_claim(name)  # a value a source supplies is the operator's, even one it skipped
    _record_secret_source_writes(home_key, report, supplied, environ_before, staged, launch_env_captured)
    with _SECRET_SOURCE_RECORD_LOCK:
        if values:
            _SECRET_SOURCE_VALUES_BY_HOME[home_key] = values
        _SECRET_SOURCE_RESTORE_BY_HOME[home_key] = _applied_over_dotenv(report, values)
    _publish_live_source_values(home_key, home_path, values, report.sources)
    _print_secret_source_report(report, cfg, home_key)


def _command_helper_returned_no_map(src) -> bool:
    """The command source answered ok but its output parsed to no KEY=VALUE binding (#166299)."""
    return (
        src.name == "command"
        and src.result.ok
        and not src.result.secrets
        and not src.applied
        and any("not a KEY=VALUE map" in warning for warning in src.result.warnings)
    )


def _should_latch(report) -> bool:
    """Whether a finished report with sources may mark its home applied (not left retryable for #166299).

    Independent of whether another source in the same mixed report applied a secret: the command helper's
    empty-map warning is a misconfiguration the user can fix in-process, so the home must stay unlatched
    until the helper produces a map.
    """
    return not any(_command_helper_returned_no_map(src) for src in report.sources)


def _print_secret_source_report(report, cfg: dict, home_key: str) -> None:
    """Status lines for one apply pass (stderr), including the per-source remediation hint."""
    for src in report.sources:
        if src.applied:
            print(f"  {src.label}: applied {len(src.applied)} "
                  f"secret{'s' if len(src.applied) != 1 else ''}", file=sys.stderr)
        if src.result.error:
            print(f"  {src.label}: {src.result.error}", file=sys.stderr)
            hint = _remediation_hint(src.name, src.result.error_kind, cfg, scope=home_key)
            if hint:
                print(f"  {src.label}: → {hint}", file=sys.stderr)
        for warn in src.result.warnings:
            print(f"  {src.label}: {warn}", file=sys.stderr)
    for conflict in report.conflicts:
        print(f"  Secret sources: {conflict}", file=sys.stderr)


def _record_released_bridge_claims(home_key: str, report, supplied: set[str], environ_before: dict) -> None:
    """Remember each bridge-owned value (marker matched before this pass) a source now supplies."""
    from gateway.bridged_env import BRIDGED_ENV_MARKER_PREFIX, bridged_env_digest

    owner = {name: src.name for src in report.sources for name in src.skipped_existing}
    owner.update({name: applied.source for name, applied in report.provenance.items()})
    claims = _RELEASED_BRIDGE_CLAIMS_BY_HOME.setdefault(home_key, {})
    for name in supplied:
        marker = environ_before.get(BRIDGED_ENV_MARKER_PREFIX + name)
        if marker and name in owner and bridged_env_digest(environ_before.get(name)) == marker:
            claims[name] = (owner[name], marker)
    if not claims:
        _RELEASED_BRIDGE_CLAIMS_BY_HOME.pop(home_key, None)


def _publish_live_source_values(home_key: str, home_path: Path, values: dict[str, str], sources=()) -> None:
    """Hand the redactor every source value live in ``os.environ`` for this home. A source whose re-pull
    FAILED keeps its earlier write (not a revocation), so its value must stay masked: publish every
    recorded write still holding its value, not only this pass's supplied names. The same holds for a
    value the source supplied but the shell/.env already held (``skipped_existing``): it is no recorded
    write, so *sources* (this pass's report) carries it forward for a failed source while still live.
    Revoked writes were already dropped from the record and a removed/disabled source is not in
    *sources*, so both unregister here — an empty set included."""
    from agent.redact_secret_sources import publish_secret_source_values

    failed = {src.name for src in sources if not src.result.ok}
    # Concurrent refreshes must not publish the gap between taking and replacing the skipped values.
    with _DOTENV_LOCK:
        previous = _SKIPPED_SOURCE_VALUES_BY_HOME.pop(home_key, {})
        skipped = {(source, name): value for (source, name), value in previous.items()
                   if source in failed and os.environ.get(name) == value}
        skipped.update({(src.name, name): values[name] for src in sources
                        for name in src.skipped_existing if name in values})
        if skipped:
            _SKIPPED_SOURCE_VALUES_BY_HOME[home_key] = skipped

        live = {name: rec[1] for name, rec in _SECRET_SOURCE_WRITES_BY_HOME.get(home_key, {}).items()
                if os.environ.get(name) == rec[1]}
        live.update({name: value for (_, name), value in skipped.items()})
        live.update(values)
        publish_secret_source_values(home_path, live)


def _published_value(name: str, staged: dict) -> str | None:
    """The value this pass published for *name*, in the form ``_sanitize_loaded_credentials`` leaves it."""
    value = staged.get(name)
    return None if value is None else cleaned_credential(name, value)


def _launch_policy():
    """``tui_gateway.launch_profile_policy`` once something imported it, else None: until then no
    launch env is frozen, and a boot path must not import the gateway package just to learn that."""
    return sys.modules.get("tui_gateway.launch_profile_policy")


def _recorded_environ_writes() -> list[tuple[str, str, str, str, str | None]]:
    """For ``launch_profile_policy`` at capture: every recorded write as
    ``(home key, name, source, value written, os.environ prior)``."""
    return [(home, name, *rec) for home, writes in list(_SECRET_SOURCE_WRITES_BY_HOME.items())
            for name, rec in list(writes.items())]


def _record_secret_source_writes(home_key: str, report, supplied: set[str], environ_before: dict,
                                 staged: dict, launch_env_captured: bool = True) -> None:
    """Refresh ``_SECRET_SOURCE_WRITES_BY_HOME`` after one process-global pass, revoking a write its
    still-enabled source has stopped supplying (rotated out, mapping removed). A source whose fetch
    FAILED this pass keeps its earlier writes: a transient vault outage is not a revocation.

    The frozen launch env keeps its own record of the writes it holds and follows only the value
    the source published (*staged*): another thread may write the same name into os.environ during
    the fetch, and that value must never enter the snapshot. *launch_env_captured* is whether the
    launch env was frozen before this pass published: when activation landed mid-pass, the snapshot
    may hold this pass's write without any record of it yet."""
    failed = {src.name for src in report.sources if not src.result.ok}
    previous = _SECRET_SOURCE_WRITES_BY_HOME.get(home_key, {})
    _revoke_secret_source_writes(
        Path(home_key),
        keep=lambda name, source: name in report.provenance or name in supplied or source in failed)
    writes = {name: rec for name, rec in _SECRET_SOURCE_WRITES_BY_HOME.get(home_key, {}).items()
              if name not in report.provenance and os.environ.get(name) == rec[1]}
    held: list[str] = []  # names whose published value os.environ still holds
    for name, applied in report.provenance.items():
        if name not in os.environ:
            continue
        before = environ_before.get(name)
        earlier = previous.get(name)
        # Re-applied over our own earlier write: the pre-source value is the one recorded then.
        prior = earlier[2] if earlier is not None and earlier[1] == before else before
        pub = _published_value(name, staged)
        assert pub is not None
        writes[name] = (applied.source, pub, prior)
        if os.environ[name] == writes[name][1]:
            held.append(name)
    if writes:
        _SECRET_SOURCE_WRITES_BY_HOME[home_key] = writes
    else:
        _SECRET_SOURCE_WRITES_BY_HOME.pop(home_key, None)
    # Tracked only once the record is published: an activation landing before this point adopts the
    # writes (adopt=), one landing after it finds them in the record at capture.
    policy = _launch_policy()
    for name in held if policy is not None else ():
        policy._track_launch_env_write(home_key, name, *writes[name], adopt=not launch_env_captured)


def _remediation_hint(source_name: str, error_kind, secrets_cfg: dict, *, scope: str | None = None) -> str:
    """The failed source's one-line fix-it hint; a plugin remediation() could raise and startup must not."""
    try:
        from agent.secret_sources.registry import get_source

        source = get_source(source_name, scope=scope)
        if source is None:
            return ""
        src_cfg = secrets_cfg.get(source_name)
        src_cfg = src_cfg if isinstance(src_cfg, dict) else {}
        return str(source.remediation(error_kind, src_cfg) or "").strip()
    except Exception:
        return ""


def _load_secrets_config(home_path: Path) -> dict:
    """Read just the ``secrets:`` section of config.yaml, isolated so a malformed config can't break dotenv."""
    from hermes_cli.config_backend import config_exists, read_config_doc_readonly

    config_path = home_path / "config.yaml"
    if not config_exists(config_path):
        return {}
    # Prefer the shared raw-config cache: this is the first config.yaml read of a normal startup, so
    # populating it lets main.py's early bridge and hermes_logging reuse one parse instead of 3-4.
    # read_raw_config() reads get_config_path(), which follows a routed task's home override, so it
    # is only this home's config when that path is ours; a routed task asking for the launch home
    # would otherwise get its own profile's secrets: section.
    if home_path == _process_hermes_home():
        try:
            from hermes_cli.config import get_config_path, read_raw_config

            if get_config_path() == config_path:
                data = read_raw_config() or {}
                return data.get("secrets") or {}
        except Exception:
            pass
    # Routed profiles re-enter their scope on every poll/turn; only re-parse after the file changed.
    try:
        data = read_config_doc_readonly(config_path) or {}
    except Exception:
        return {}
    return data.get("secrets") or {}


def _process_hermes_home() -> Path:
    """The HERMES_HOME the running process was launched under.

    Must be the *true* process home, ignoring any context-local
    ``set_hermes_home_override`` a per-request task has installed. Both
    callers depend on that:

    * ``_reapply_terminal_config_bridge`` guards "only re-bridge config into
      the shared ``os.environ`` when THIS load is for the process's own
      profile". If this followed the task override, a per-turn handler scoped
      to a *secondary* profile (the multiplex dashboard serving every profile
      from one process) would satisfy the guard and bridge that profile's
      ``terminal.backend`` into the shared env — e.g. a ``local`` sibling
      profile clobbering the launch profile's ``TERMINAL_ENV=ssh`` while
      leaving its ``TERMINAL_SSH_*`` untouched, so the session silently runs
      commands locally (cross-profile terminal-backend leak).
    * ``_load_secrets_config`` uses it to decide whether the shared
      (mtime,size)-keyed config cache is safe to reuse; under an override it
      must fall through to an isolated parse of the scoped profile.

    ``hermes_constants.get_routing_process_hermes_home()`` is the override-immune
    resolver built for exactly this; delegate to it. It is also immune to a host
    that mirrors the served profile into the live ``HERMES_HOME`` env var
    (``pin_process_hermes_home``): without that, the mirrored profile satisfied
    the guard above and bridged ITS ``terminal.*`` into the shared env.
    """
    try:
        from hermes_constants import get_routing_process_hermes_home

        return get_routing_process_hermes_home()
    except Exception:
        return Path.home() / ".hermes"
