"""The observer host: owner-side preparation, capture and admission for a process that serves observers.

The writer-owned side runs outside requests. :func:`prepare_backend_observer` attaches one
``LayerPublisher`` to a backend that publishes observer layers, once per backend object, process and
deployment, before that backend's first state or poller (``config_backend.get_config_backend`` calls
it). :func:`start_observer_host` (web lifespan) and :func:`refresh_observer_profile` (profile lifecycle)
classify each authorized home BEFORE entering any scope: a file deployment and a remote home the writer
already booted in this process are captured inside ``profile_config_scope``; a remote home nobody
booted here is registered cold, with no context, and nothing is booted for it.

The request side, :func:`observe_profile`, only looks the immutable registration up, checks its admission
epoch, and reads the layer files (file) or peeks the published slot (remote) under a bounded, non-blocking
admission (two evaluations at a time; a third is ``OBSERVER_BUSY``). It never enters a scope, reads dotenv,
boots, resolves a credential or waits for a lock. One clock (``_observer_clock``) serves the publisher's
confirmation instants and every peek. Imports have no side effect; nothing here logs.
"""
from __future__ import annotations

import os
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

from hermes_cli.config_backend import ConfigBackendUnavailable, ObserverTiming, observer_capability
from hermes_cli.config_observer import lifecycle
from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.inputs import ObserverContext, capture_env, capture_policy
from hermes_cli.config_observer.lifecycle import InvalidationCause, Registration
from hermes_cli.config_observer.model import (
    Budget, DeploymentDescriptor, Reason, ScopeIdentity, SnapshotOutcome, Unavailable)
from hermes_cli.config_observer.published import _PROCESS_LAYERS, LayerPublisher, peek_published

# Product limits of the activity observer (D04): a policy, not a measurement of real configs.
ACTIVITY_OBSERVER_BUDGET = Budget(max_bytes=262144, max_nodes=16384, max_depth=32, max_aliases=256)
_FILE_DESCRIPTOR = DeploymentDescriptor(kind="file", origin="", instance="")

# The one monotonic clock of this host: the publisher's confirmation instants and every peek.
_observer_clock: Callable[[], float] = time.monotonic
_ADMISSION = threading.BoundedSemaphore(2)
_STARTED = False


@dataclass
class _Prepared:
    pid: int
    deployment: tuple
    publisher: LayerPublisher
    pending: bool                 # attached during the bootstrap's own re-entry; identity bound at its end
    restart_required: bool = False


# backend object -> its preparation in this process (weak: a discarded backend frees its entry)
_PREPARED: weakref.WeakKeyDictionary[Any, _Prepared] = weakref.WeakKeyDictionary()


def observer_ttl(timing: ObserverTiming) -> float:
    """Freshness window after a remote confirmation: one maximal jittered poll interval, one credential
    resolution and one request timeout, plus a scheduling slack (D04)."""
    poll = max(timing.poll_seconds, 30.0)
    slack = min(30.0, max(1.0, 0.1 * poll))
    return timing.jitter_upper * poll + timing.credential_timeout_seconds + timing.request_timeout_seconds + slack


def _bootstrap_in_progress() -> bool:
    from hermes_cli import config_backend
    return config_backend._BOOTSTRAP_OWNER == threading.get_ident()


def _restart_required() -> bool:
    return any(p.restart_required and p.pid == os.getpid() for p in list(_PREPARED.values()))


def prepare_backend_observer(backend: Any, *, deployment_env: Mapping[str, str]) -> None:
    """Attach this process's publisher to *backend* (writer/startup only; idempotent per backend, pid and
    deployment). During the bootstrap's own re-entry the publisher is pending: no lease until the
    bootstrap ends. A later different deployment never re-labels the attached states: every registration
    then requires a restart."""
    attach = getattr(backend, "attach_observer_publisher", None)
    if attach is None:
        return
    deployment = tuple(sorted(deployment_env.items()))
    pending = _bootstrap_in_progress()
    known = _PREPARED.get(backend)
    if (known is not None and known.pid == os.getpid() and known.deployment == deployment
            and not known.pending and not known.restart_required):
        return  # the common case: prepared already, nothing to do (no lock, no publisher call)
    with lifecycle._REGISTRY_LOCK:
        record = _PREPARED.get(backend)
        if record is not None and record.pid == os.getpid():
            changed = record.deployment != deployment and not record.restart_required
            if changed:
                record.restart_required = True
            fresh = None
        else:
            changed = False
            fresh = LayerPublisher(kind=observer_capability(deployment_env).kind,
                                   ttl_seconds=observer_ttl(backend.observer_timing()),
                                   budget=ACTIVITY_OBSERVER_BUDGET, clock=_observer_clock, admission=lifecycle,
                                   bound=not pending)
            _PREPARED[backend] = _Prepared(os.getpid(), deployment, fresh, pending)
    if changed:
        lifecycle.revoke_all_observers(cause=InvalidationCause.DEPLOYMENT)
    elif fresh is not None:
        attach(fresh)
    elif not pending:
        finish_backend_observers()


def finish_backend_observers() -> None:
    """The deployment bootstrap ended: pending publishers get their identity and retire provisional epochs."""
    for record in list(_PREPARED.values()):
        if record.pid == os.getpid() and record.pending:
            record.pending = False
            record.publisher.bind_identity()


def capture_observer_context(scope: ScopeIdentity, *, deployment_env: Mapping[str, str],
                             descriptor: DeploymentDescriptor, env: Any, policy: Any, managed_dir: Optional[Path],
                             budget: Budget, admission_epoch: int) -> ObserverContext:
    """The owner's context: capability computed from the captured deployment env, descriptor from the
    writer backend's value; ``ValueError`` when the two disagree (never a request's descriptor)."""
    return ObserverContext(scope=scope, deployment=descriptor, env=env, policy=policy, managed_dir=managed_dir,
                           budget=budget, capability=observer_capability(deployment_env),
                           admission_epoch=admission_epoch)


def _deployment_env(backend: Any) -> dict[str, str]:
    return {name: os.environ.get(name, "") for name in sorted(backend.deployment_env_names())}


def _auth_paths() -> frozenset:
    from hermes_cli import auth
    paths = [auth._auth_file_path(), auth._global_auth_file_path()]
    return frozenset(str(Path(p).resolve(strict=False)) for p in paths if p is not None)


def _scope_identity(home: Path) -> ScopeIdentity:
    from persistence_assembly import profile_scope
    scope = profile_scope(home=home)
    return ScopeIdentity(home_key=scope.hermes_home_key, profile=scope.name)


def _captured_env() -> Any:
    from agent import secret_scope
    from hermes_cli.config_env_refs import env_ref_view
    from hermes_cli.env_loader import dotenv_publication_lock
    with dotenv_publication_lock():
        process = dict(os.environ)
        bound = secret_scope.current_secret_scope()
        scoped = dict(bound) if bound is not None else None
        routed = secret_scope.serves_routed_profile()
    view = env_ref_view(process, scoped, routed=routed, global_name=secret_scope._is_global_env)
    return capture_env(view, view)


def _capture_context(home: Path, backend: Any) -> tuple[ObserverContext, frozenset]:
    """Capture *home*'s context inside its profile scope (owner side, outside any backend lock)."""
    from agent import safe_worker_policy, secret_scope
    from hermes_cli import config_backend, managed_scope
    from hermes_constants import hermes_home_key
    from tui_gateway.launch_profile_policy import profile_config_scope
    identity = _scope_identity(home)
    deployment_env = _deployment_env(backend)
    kind = observer_capability(deployment_env).kind
    epoch = _PROCESS_LAYERS.epoch((kind, identity.home_key))
    with profile_config_scope(home):
        stamp = secret_scope.current_secret_scope_home()
        if stamp is not None and hermes_home_key(stamp) != identity.home_key:
            raise RuntimeError("the bound secret scope belongs to another home")
        env = _captured_env()
        ignore = config_backend.user_config_ignored()
        worker = None if ignore else safe_worker_policy.worker_config_snapshot()
        policy = capture_policy(ignore_user_config=ignore, worker_document=worker, budget=ACTIVITY_OBSERVER_BUDGET)
        managed_dir = managed_scope.get_managed_dir()
        descriptor = _FILE_DESCRIPTOR if kind == "file" else DeploymentDescriptor(kind, *backend.observer_deployment())
        auth_paths = frozenset() if kind == "file" else _auth_paths()
    context = capture_observer_context(identity, deployment_env=deployment_env, descriptor=descriptor, env=env,
                                       policy=policy, managed_dir=managed_dir, budget=ACTIVITY_OBSERVER_BUDGET,
                                       admission_epoch=epoch)
    return context, auth_paths


def _register_captured(home: Path, backend: Any, kind: str) -> None:
    key = _scope_identity(home).home_key
    for _ in range(2):  # an owner event racing the capture gets one more try, then the home stays stale
        before = lifecycle.lookup(key)
        try:
            context, auth_paths = _capture_context(home, backend)
        except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- one profile's capture fails alone
            lifecycle.register(Registration(key, kind, os.getpid(), needs_capture=True))
            return
        fresh = Registration(key, kind, os.getpid(), context=context, auth_paths=auth_paths,
                             restart_required=_restart_required())
        if lifecycle.register(fresh, expected=before):
            return
    lifecycle.register(Registration(key, kind, os.getpid(), needs_capture=True))


def _classify_and_register(homes: Iterable[Any], backend: Any) -> None:
    from hermes_constants import hermes_home_key
    kind = observer_capability(_deployment_env(backend)).kind
    booted_homes = getattr(backend, "observer_booted_homes", None)
    booted = booted_homes() if kind != "file" and booted_homes is not None else frozenset()
    seen: set[str] = set()
    for home in homes:
        key = hermes_home_key(home)
        if key in seen:
            continue
        seen.add(key)
        if kind == "file" or key in booted:
            _register_captured(Path(home), backend, kind)
        else:  # a remote home no writer booted in this process: authorized, cold, nothing booted for it
            lifecycle.register(Registration(key, kind, os.getpid(), restart_required=_restart_required()))


def start_observer_host(app: Any, *, profile_homes: Iterable[Any]) -> None:
    """Register every authorized home (classified before any scope), then complete the generations the
    writer already booted here. Listener readiness is not observer readiness: a home without material is 503."""
    global _STARTED
    from hermes_cli.config_backend import get_config_backend
    backend = get_config_backend()
    _classify_and_register(profile_homes, backend)
    lifecycle.set_recapture(_recapture)
    _STARTED = True
    complete = getattr(backend, "complete_observer_profiles", None)
    if complete is not None:
        complete()


def stop_observer_host() -> None:
    """Shutdown: close every admission and drop the registrations and preparations of this process."""
    global _STARTED
    lifecycle.set_recapture(None)
    lifecycle.clear()
    _PREPARED.clear()
    _STARTED = False


def refresh_observer_profile(home: Any) -> None:
    """A profile the lifecycle writer just prepared (served, created, imported, renamed): classify and
    capture it again. Never called from a request."""
    from hermes_cli.config_backend import get_config_backend
    _classify_and_register([home], get_config_backend())


def _recapture(home_key: Optional[str]) -> None:
    if home_key is not None and _STARTED:
        try:
            refresh_observer_profile(Path(home_key))
        except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- the home stays unavailable
            return


def register_frozen_worker(home: Any, *, env: Mapping[str, str], worker_document: Any,
                           managed_dir: Optional[Path] = None) -> None:
    """A frozen-policy worker's registration from its bootstrap material only (file deployment): the env
    view and document its owner handed it. No scope, dotenv, hydration or managed lookup."""
    identity = _scope_identity(Path(home))
    view = capture_env(dict(env), dict(env))
    policy = capture_policy(ignore_user_config=False, worker_document=worker_document,
                            budget=ACTIVITY_OBSERVER_BUDGET)
    context = capture_observer_context(identity, deployment_env={}, descriptor=_FILE_DESCRIPTOR, env=view,
                                       policy=policy, managed_dir=managed_dir, budget=ACTIVITY_OBSERVER_BUDGET,
                                       admission_epoch=_PROCESS_LAYERS.epoch(("file", identity.home_key)))
    lifecycle.register(Registration(identity.home_key, "file", os.getpid(), context=context))


def _admitted(scope: Any) -> Registration | Unavailable:
    reg = lifecycle.lookup(scope.hermes_home_key)
    if reg is None or not reg.host_allowed or reg.pid != os.getpid():
        return Unavailable(Reason.HOST_UNREGISTERED)
    if reg.restart_required:
        return Unavailable(Reason.RESTART_REQUIRED)
    if reg.needs_capture or reg.updating:
        return Unavailable(Reason.INPUTS_CHANGED)
    if reg.context is None:
        return Unavailable(Reason.PUBLISHED_COLD)
    if reg.context.scope.profile != scope.name:
        return Unavailable(Reason.HOST_UNREGISTERED)
    return reg


def _acquire(reg: Registration) -> SnapshotOutcome:
    ctx = reg.context
    assert ctx is not None
    epoch_key = (reg.kind, reg.home_key)
    epoch = _PROCESS_LAYERS.epoch(epoch_key)
    if ctx.admission_epoch != epoch:
        return Unavailable(Reason.INPUTS_CHANGED if ctx.capability.reads_files else Reason.PUBLISHED_REVOKED)
    outcome = acquire_file(ctx) if ctx.capability.reads_files else peek_published(ctx, clock=_observer_clock)
    if lifecycle.lookup(reg.home_key) is not reg or _PROCESS_LAYERS.epoch(epoch_key) != epoch:
        return Unavailable(Reason.INPUTS_CHANGED)  # an owner event crossed this acquisition
    return outcome


def observe_profile(scope: Any) -> SnapshotOutcome:
    """The config snapshot of *scope* (a ``persistence.ProfileScope``) from its host registration, or why not."""
    reg = _admitted(scope)
    if isinstance(reg, Unavailable):
        return reg
    if not _ADMISSION.acquire(blocking=False):
        return Unavailable(Reason.OBSERVER_BUSY)
    try:
        return _acquire(reg)
    finally:
        _ADMISSION.release()


def observer_profile_readiness(scope: Any) -> SnapshotOutcome:
    """Readiness derived from the same registration and slot (no admission slot taken, no new state)."""
    reg = _admitted(scope)
    return reg if isinstance(reg, Unavailable) else _acquire(reg)


def _reset_observer_host_in_child() -> None:
    """A forked child keeps nothing of its parent's host: no preparation, a fresh admission semaphore."""
    global _ADMISSION, _STARTED, _PREPARED
    _PREPARED = weakref.WeakKeyDictionary()
    _ADMISSION = threading.BoundedSemaphore(2)
    _STARTED = False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_observer_host_in_child)
