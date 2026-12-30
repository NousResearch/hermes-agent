"""One profile's secrets as one immutable snapshot, built by walking a declared precedence list.

``PROFILE_SECRET_PRECEDENCE`` is the order a profile's secret layers apply, lowest first: a name takes
its value from the highest layer that supplies it, and ``ProfileSecretSnapshot.provenance`` records
which layer that was. ``agent.secret_scope.build_profile_secret_scope`` and
``tui_gateway.launch_profile_policy.launch_secret_scope`` return a snapshot's ``as_env()``.

The layers are read raw, the walk picks each name's winner, and a ``${VAR}`` in a value a dotenv layer won
then resolves as ``load_hermes_dotenv`` resolves it (against the process env, or the caller's template env,
for the process's own profile; process-global names only for another; a templated name the managed file sets
but the managed layer left out takes the managed file's result). Only the process's own profile gets the
allow-all grant.

Process-global names (``profile_env.is_global_env``) never come from a profile's sources or a scope's managed
layer: a scope's readers take those from ``os.environ``. ``current_profile_secret_snapshot`` keeps both files'
process-global names for the process's own home, as the load applies them, and neither file's for another
(launch-only keys never). The launch process's
``.op.env`` and the project ``.env`` are not layers here (a routed profile never sees them); what the launch
process loaded from them is already in the launch env a caller passes.
"""
from __future__ import annotations

import enum
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Collection, Iterator, Mapping, Optional

from hermes_cli import profile_env, profiles_run_elsewhere


class Layer(str, enum.Enum):
    """One source of a profile's secrets, in precedence order: a later member beats an earlier one."""

    LAUNCH_ENV = "launch_env"
    """The launch profile's own env (systemd ``Environment=``, ``op run``, docker ``-e``), only when the caller
    passes it: no other profile ever sees it."""
    ALLOW_ALL_BRIDGE = "allow_all_bridge"
    """The process's own profile's ``config.yaml`` ``allow_all_users`` grant, which lives only in
    ``os.environ`` (bridged by ``gateway.config_loader``)."""
    SOURCE_FILL = "source_fill"
    """A name a secret source supplied but did not apply over the ``.env`` (``override_existing`` off, or the
    name in ``preserve_existing``): it fills a name the ``.env`` lacks or leaves empty once expanded and cleaned
    (the load treats both as unset), and a later ``.env`` edit beats it (the recorded value is what the name held
    at the load)."""
    PROFILE_DOTENV = "profile_dotenv"
    """``<home>/.env``, launch-only keys dropped, ``${VAR}`` expanded as the load expands it (a templated
    process-global name the managed ``.env`` also sets takes the managed file's value)."""
    SECRET_SOURCES = "secret_sources"
    """The names a secret source applied over the ``.env`` (``override_existing`` on, not in
    ``preserve_existing``) where its two records agree (``get_secret_source_record``), as
    ``load_hermes_dotenv`` / ``hydrate_profile_secret_sources`` recorded them."""
    MANAGED_DOTENV = "managed_dotenv"
    """The administrator-managed ``.env``: policy beats a user's own value, as in the launch process."""


PROFILE_SECRET_PRECEDENCE: tuple[Layer, ...] = tuple(Layer)


@dataclass(frozen=True)
class ProfileSecretSnapshot:
    """A profile's resolved secrets and, per name, the layer that put it in the snapshot. A templated value
    resolves as the load resolves it, so it can read another layer (a process-global name the managed ``.env``
    also sets resolves to the managed value under ``PROFILE_DOTENV``). Read-only: ``as_env()`` is the copy a
    caller may change."""

    home: Path
    values: Mapping[str, str] = field(repr=False)  # secrets: a traceback or log line showing a snapshot names none
    provenance: Mapping[str, Layer]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))

    def as_env(self) -> dict[str, str]:
        return dict(self.values)


def build_profile_secret_snapshot(hermes_home: Path, *, process_home: Optional[bool] = None,
                                  template_env: Optional[dict[str, str]] = None,
                                  launch_env: Optional[Mapping[str, str]] = None) -> ProfileSecretSnapshot:
    """*hermes_home*'s secrets, ``PROFILE_SECRET_PRECEDENCE`` applied in order.

    *process_home* says whether *hermes_home* is this process's own profile, for a caller that decided it by
    another rule (the plugin host's launcher, by the key remembered for the process's own path); by default it
    is ``profile_env.is_process_home``. *template_env* is what the process's own profile's ``.env`` templates
    resolve against in place of the live process env (``env_loader.dotenv_lookup_from``); a process-global key
    keeps the live env's value. *launch_env* is ``Layer.LAUNCH_ENV`` as given (process-global names already
    dropped); only ``launch_secret_scope`` passes it."""
    home = Path(hermes_home)
    layers = _layers(home, process_home=process_home, launch_env=launch_env)
    return _walk(home, layers, process_home=process_home, template_env=template_env)


def _walk(home: Path, layers: Mapping[Layer, Mapping[str, str]], *, process_home: Optional[bool],
          template_env: Optional[dict[str, str]]) -> ProfileSecretSnapshot:
    values: dict[str, str] = {}
    provenance: dict[str, Layer] = {}
    for layer in PROFILE_SECRET_PRECEDENCE:
        for name, value in layers[layer].items():
            values[name] = value
            provenance[name] = layer
    _expand_winning_templates(home, values, provenance, layers=layers,
                              process_home=process_home, template_env=template_env)
    from hermes_cli.env_loader import cleaned_credential

    # A source fills a name the .env leaves empty as well as one it lacks: the load treats both as unset, once
    # it cleans the value. The values stay as written: only the readers clean them (``prefer_profile_value``).
    for name, value in layers[Layer.SOURCE_FILL].items():
        if provenance.get(name) is Layer.PROFILE_DOTENV and cleaned_credential(name, values[name]) == "":
            values[name], provenance[name] = value, Layer.SOURCE_FILL
    return ProfileSecretSnapshot(home, values, provenance)


_SNAPSHOT_BATCH: ContextVar[Optional[dict[tuple[str, bool, Optional[str]], ProfileSecretSnapshot]]] = ContextVar(
    "profile_secret_snapshot_batch", default=None
)
_ENV_FILE_BATCH: ContextVar[Optional[dict[tuple[str, bool], dict[str, str]]]] = ContextVar(
    "profile_env_file_batch", default=None
)
_AUTH_STORE_BATCH: ContextVar[Optional[dict[str, dict[str, Any]]]] = ContextVar(
    "profile_auth_store_batch", default=None
)
_RESOLVED_PATH_BATCH: ContextVar[Optional[dict[str, Path]]] = ContextVar(
    "profile_resolved_path_batch", default=None
)
_HOME_LAYER_BATCH: ContextVar[Optional[dict[str, Any]]] = ContextVar(
    "profile_home_layer_batch", default=None
)
_CONFIG_LOAD_BATCH: ContextVar[Optional[dict[tuple[str, bool, bool], dict[str, Any]]]] = ContextVar(
    "profile_config_load_batch", default=None
)
_ENV_POLICY_NOTED_BATCH: ContextVar[Optional[set[str]]] = ContextVar(
    "profile_env_policy_noted_batch", default=None
)
_POOL_USABLE_BATCH: ContextVar[Optional[dict[tuple[str, str, bool, bool], bool]]] = ContextVar(
    "profile_pool_usable_batch", default=None
)


def invalidate_auth_store_batch() -> None:
    batch = _AUTH_STORE_BATCH.get()
    if batch is not None:
        batch.clear()
    pbatch = _POOL_USABLE_BATCH.get()
    if pbatch is not None:
        pbatch.clear()


def invalidate_config_load_batch() -> None:
    batch = _CONFIG_LOAD_BATCH.get()
    if batch is not None:
        batch.clear()


@contextmanager
def secret_snapshot_batch() -> Iterator[None]:
    """Memoize profile secret/env/auth/config/provider-layer lookups across
    a read-only multi-provider fan-out.

    Nested calls reuse the outer batch; standalone callers outside this context
    still rebuild fresh on every call.
    """
    if _SNAPSHOT_BATCH.get() is not None:
        yield
        return
    t1 = _SNAPSHOT_BATCH.set({})
    t2 = _ENV_FILE_BATCH.set({})
    t3 = _AUTH_STORE_BATCH.set({})
    t4 = _RESOLVED_PATH_BATCH.set({})
    t5 = _HOME_LAYER_BATCH.set({})
    t6 = _CONFIG_LOAD_BATCH.set({})
    t7 = _ENV_POLICY_NOTED_BATCH.set(set())
    t8 = _POOL_USABLE_BATCH.set({})
    try:
        yield
    finally:
        _POOL_USABLE_BATCH.reset(t8)
        _ENV_POLICY_NOTED_BATCH.reset(t7)
        _CONFIG_LOAD_BATCH.reset(t6)
        _HOME_LAYER_BATCH.reset(t5)
        _RESOLVED_PATH_BATCH.reset(t4)
        _AUTH_STORE_BATCH.reset(t3)
        _ENV_FILE_BATCH.reset(t2)
        _SNAPSHOT_BATCH.reset(t1)


def current_profile_secret_snapshot(*, read: Optional[tuple[Path, Mapping[str, str]]] = None) -> ProfileSecretSnapshot:
    """The snapshot of the profile this code runs for: the active secret scope's home, else ``get_hermes_home()``.
    Empty in a frozen-policy worker, whose installed scope is its only source. Under multiplexing with no scope
    bound, only that home's own ``.env`` as written, as the readers read it before: no profile is named, so no
    source or managed value is lent. A home not the process's own sets no process-global name (the process's, as
    ``get_secret`` reads it); the process's own takes the managed ``.env``'s too, launch-only keys still dropped,
    as the load applies them over the user's. Built on every call, from the files as they are."""
    from agent.safe_worker_policy import worker_config_snapshot
    from agent.secret_scope import current_secret_scope, current_secret_scope_home, is_multiplex_active
    from hermes_constants import get_hermes_home

    scope = current_secret_scope()
    home = Path(current_secret_scope_home() or get_hermes_home())
    if worker_config_snapshot() is not None:
        return ProfileSecretSnapshot(home, {}, {})
    multiplex = is_multiplex_active()
    batch = _SNAPSHOT_BATCH.get()
    batch_key: Optional[tuple[str, bool, Optional[str]]] = None
    if batch is not None:
        batch_key = (str(home), multiplex, str(scope) if scope is not None else None)
        cached = batch.get(batch_key)
        if cached is not None:
            return cached
    if multiplex and scope is None:
        own = _own_dotenv(home, read)
        snap = ProfileSecretSnapshot(home, own, dict.fromkeys(own, Layer.PROFILE_DOTENV))
    else:
        owned = _owns(home, None)
        layers = _layers(home, process_home=owned, launch_env=None, process_globals=_DOTENV_LAYERS if owned else (), read=read)
        snap = _walk(home, layers, process_home=owned, template_env=None)
    if batch is not None and batch_key is not None:
        batch[batch_key] = snap
    return snap


def _own_dotenv(home: Path, read: Optional[tuple[Path, Mapping[str, str]]]) -> Mapping[str, str]:
    path = home / ".env"
    return read[1] if read is not None and read[0] == path else profile_env.load_env_file(path)


def prefer_profile_value(name: str, values: Mapping[str, str],
                         fallback: Callable[[str], Optional[str]]) -> Optional[str]:
    """*name* from a profile's snapshot *values*, cleaned as the load leaves ``os.environ`` (a credential's
    copy-paste non-ASCII stripped), else *fallback* (the scope-aware environ read); a blank value counts as unset.
    An unresolved ``op://`` reference yields to a set fallback (``op run`` resolves only into the process env)."""
    from hermes_cli.env_loader import cleaned_credential

    value = cleaned_credential(name, values.get(name) or "")
    if value.lstrip().startswith("op://"):
        return fallback(name) or value
    return value if value.strip() else fallback(name)


def _layers(home: Path, *, process_home: Optional[bool], launch_env: Optional[Mapping[str, str]],
            process_globals: Collection[Layer] = (Layer.PROFILE_DOTENV,),
            read: Optional[tuple[Path, Mapping[str, str]]] = None) -> dict[Layer, dict[str, str]]:
    """Each layer's values as read, dotenv templates still raw: the walk decides which value wins first. A dotenv
    layer keeps its process-global names only if in *process_globals*: a scope's ``.env`` (whatever the file
    says), the readers' both files for the process's own home (as the load applies them) and neither for another."""
    from gateway.config_loader import bridged_allow_all_users
    from hermes_cli.managed_scope import load_managed_env  # fail-open: {} when no managed scope
    from hermes_constants import is_launch_only_env_key

    def dotenv_layer(layer: Layer, values: Mapping[str, str]) -> dict[str, str]:
        # Launch-only keys are never profile secrets (#135200): direct scope.get readers (platform_gate_env
        # under multiplexing) don't consult is_global_env, so a planted entry would otherwise be readable.
        keep_global = layer in process_globals
        return {k: v for k, v in values.items()
                if not is_launch_only_env_key(k) and (keep_global or not profile_env.is_global_env(k))}

    dotenv = dotenv_layer(Layer.PROFILE_DOTENV, _own_dotenv(home, read))
    managed = dotenv_layer(Layer.MANAGED_DOTENV, load_managed_env())
    try:
        from hermes_cli.env_loader import get_secret_source_record
        sources, overrides = get_secret_source_record(home)
    except Exception:  # health: allow BLE001 -- moved as is from build_profile_secret_scope: a scope builds without sources
        sources, overrides = {}, frozenset()
    sources = {k: v for k, v in sources.items() if not profile_env.is_global_env(k)}
    if profiles_run_elsewhere.home_runs_elsewhere(home):  # that backend's, as its .env is
        sources = {}
    bridged = bridged_allow_all_users()
    # A secondary never inherits the process's own profile's grant (#80099 class).
    owned_grant = bridged is not None and _owns(home, process_home)
    return {
        Layer.LAUNCH_ENV: dict(launch_env or {}),
        Layer.ALLOW_ALL_BRIDGE: {"GATEWAY_ALLOW_ALL_USERS": bridged} if owned_grant else {},
        Layer.SOURCE_FILL: {k: v for k, v in sources.items() if k not in overrides},
        Layer.PROFILE_DOTENV: dotenv,
        Layer.SECRET_SOURCES: {k: v for k, v in sources.items() if k in overrides},
        Layer.MANAGED_DOTENV: managed,
    }


def _owns(home: Path, process_home: Optional[bool]) -> bool:
    """*process_home* when a caller decided it, else whether *home* is where the process's own path leads now.
    Asked only where an answer is needed: it resolves both paths."""
    return profile_env.is_process_home(home) if process_home is None else process_home


_DOTENV_LAYERS = (Layer.PROFILE_DOTENV, Layer.MANAGED_DOTENV)


def _expand_winning_templates(home: Path, values: dict[str, str], provenance: Mapping[str, Layer], *,
                              layers: Mapping[Layer, Mapping[str, str]], process_home: Optional[bool],
                              template_env: Optional[dict[str, str]]) -> None:
    """Resolve ``${VAR}`` / ``${VAR:-default}`` in each value a dotenv layer won, in place, with
    ``load_hermes_dotenv``'s own resolver, so the scope and ``os.environ`` agree on what a file says:
    ``TELEGRAM_HOME_CHANNEL=${TELEGRAM_USER_ID}`` otherwise reached cron delivery as the literal template
    (#137080). A value another layer won (a secret source's) is used as given.

    Another profile's fallback is limited to process-global vars: the launch process's shell exports
    and external secrets are the launch profile's, and ``${OPENAI_API_KEY:-default}`` in a satellite must take its
    default, never the gateway's key."""
    templated = [k for k, v in values.items() if provenance[k] in _DOTENV_LAYERS and "${" in v]
    if not templated:
        return
    from hermes_cli.env_loader import resolve_home_dotenv_layers
    owned = _owns(home, process_home)
    # A process-global key is read from os.environ, where the dotenv load expanded it against the live env: with
    # a template env it keeps that expansion, and a later line naming it sees it.
    live_names = profile_env.is_global_env if owned and template_env is not None else None
    # The launch environment already reflects its sources. A satellite has only its private source record.
    own, managed = resolve_home_dotenv_layers(
        home, process_home=owned, lookup_env=template_env if owned else None, live_names=live_names,
        source_fill=None if owned else layers[Layer.SOURCE_FILL],
        source_overrides=None if owned else layers[Layer.SECRET_SOURCES],
    )
    # A name the managed file sets but the managed layer left out (a process-global one, or every name when the
    # layer could not read the file) resolves through the managed file's value, as the load publishes it. Every
    # other profile winner keeps its own file's resolution; references inside that file resolve within it.
    managed_dropped = {k: v for k, v in managed.items() if k not in layers[Layer.MANAGED_DOTENV]}
    resolved = {Layer.PROFILE_DOTENV: {**own, **managed_dropped}, Layer.MANAGED_DOTENV: managed}
    for name in templated:
        if name in resolved[provenance[name]]:
            values[name] = resolved[provenance[name]][name]
