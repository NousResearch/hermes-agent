"""Prepare, off the event loop, the profile scopes a gateway body re-enters synchronously on it.

Entering a profile's scope reads its ``.env`` and ``config.yaml``. The async entries here read them
in a worker thread and record the result for their body (``agent.prepared_scopes``), so the
synchronous ``_profile_runtime_scope`` / ``launch_profile_runtime_scope`` binds that authorization,
the activity probe, media delivery and native validation make on the loop inside it read nothing
(#153063). A scope whose preparation raises (``ConfigBackendUnavailable`` included: it is a
``SystemExit`` the message task contains to one turn) is left unprepared: the body's own bind then
reads it and raises at the site that handles that error today.

Sender authorization (#152902): an async entry defers its event until the transport profile's scope is
prepared (:func:`authorize_prepared`): a cold or reloading secret-source pull runs in a worker while the
event waits, and the check then reads the fresh policy, so the loop never stalls and no sender is
refused because a pull had not finished. A synchronous check on the loop that cannot await (adapter
callbacks, guards) binds through :func:`authorization_scope`: a ready home binds as before; a home whose
pull is still running binds the last scope prepared for it (the policy in force before the pull) and
refreshes it off the loop, so it neither waits nor judges on an empty allowlist.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterable, Optional

from agent.prepared_scopes import prepared_for, remember_prepared, scope_generation
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import hermes_home_key

logger = logging.getLogger("gateway.run")
# Per home key: (scope generation, (secrets, terminal policy)) of the last scope a worker prepared, and
# the refreshes in flight; read by synchronous on-loop checks while that home's pull runs (#152902).
_LAST_PREPARED: dict[str, tuple] = {}
_REFRESHING: dict[str, asyncio.Task] = {}
_LAST_LOCK = threading.Lock()


async def prepare_profile_scope(profile_home: Path, *, fresh: bool = False) -> tuple:
    """``(secrets, terminal policy, scope generation)`` for *profile_home*, read in a worker thread
    (#144883) unless the enclosing body already prepared it (and *fresh* is False)."""
    from gateway.run import _load_profile_secret_scope, _profile_runtime_scope
    from gateway.run_profile_scope import prepare_profile_runtime_scope
    generation = scope_generation()
    prepared = None if fresh else prepared_for(profile_home)
    if prepared is None:
        prepared = await asyncio.to_thread(
            prepare_profile_runtime_scope, Path(profile_home), _load_profile_secret_scope, _profile_runtime_scope)
        with _LAST_LOCK:
            _LAST_PREPARED[hermes_home_key(profile_home)] = (generation, prepared)
    return (*prepared, generation)


def _last_prepared(profile_home: Path) -> Optional[tuple]:
    with _LAST_LOCK:
        entry = _LAST_PREPARED.get(hermes_home_key(profile_home))
    return entry[1] if entry is not None and entry[0] == scope_generation() else None


def _refresh_off_loop(profile_home: Path) -> None:
    """Start one off-loop preparation of *profile_home* unless one is already running."""
    key = hermes_home_key(profile_home)
    with _LAST_LOCK:
        if key in _REFRESHING:
            return
        task = asyncio.get_running_loop().create_task(prepare_profile_scope(Path(profile_home), fresh=True))
        _REFRESHING[key] = task

    def _done(done: asyncio.Task) -> None:
        with _LAST_LOCK:
            _REFRESHING.pop(key, None)
        if not done.cancelled() and done.exception() is not None:
            logger.debug("Off-loop refresh of %s failed", profile_home, exc_info=done.exception())
    task.add_done_callback(_done)


@contextlib.contextmanager
def authorization_scope(profile_home: Path):
    """``gateway.run._profile_runtime_scope`` for a synchronous authorization check. On the event loop,
    outside a body that prepared *profile_home*, while its secret-source pull is still needed: bind the
    last scope prepared for it and refresh it off the loop, instead of pulling on the loop. With no
    earlier scope (nothing prepared it yet in this process) the bind pulls inline, as before: it never
    judges on a policy it has not read."""
    from gateway.run import _profile_runtime_scope
    from hermes_cli.env_loader import secret_sources_ready
    home = Path(profile_home)
    last = None
    if _on_loop() and prepared_for(home) is None and not secret_sources_ready(home):
        last = _last_prepared(home)
        if last is not None:
            _refresh_off_loop(home)
    secrets, terminal = last if last is not None else (None, None)
    with _profile_runtime_scope(home, secrets, prepared_terminal_scope=terminal):
        yield


_DEFERRED_RERUN: ContextVar[bool] = ContextVar("authorization_deferred_rerun", default=False)


def authorization_scope_ready(profile_home: Any) -> bool:
    """Whether :func:`authorization_scope` binds *profile_home* on the loop without pulling a source: no
    home, off the loop, prepared by the enclosing body, ready in the loader, or a last prepared scope to
    bind. Inside a :func:`deferred_rerun` it is True, so a deferred path never defers twice."""
    if profile_home is None or _DEFERRED_RERUN.get() or not _on_loop():
        return True
    from hermes_cli.env_loader import secret_sources_ready
    home = Path(profile_home)
    return prepared_for(home) is not None or secret_sources_ready(home) or _last_prepared(home) is not None


def deferred_rerun(then: Any) -> Any:
    """Run *then()*, the synchronous path a not-ready scope deferred, once its scope was prepared."""
    token = _DEFERRED_RERUN.set(True)
    try:
        return then()
    finally:
        _DEFERRED_RERUN.reset(token)


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


async def authorize_prepared(runner: Any, source: Any, check: Optional[Any] = None, **kwargs: Any) -> Any:
    """``runner._is_user_authorized_for_source(source, **kwargs)`` (or *check()*) for an async entry: the
    transport profile's scope is prepared off the loop first, so the event waits for a cold or reloading
    pull and is then judged on the fresh policy, never refused for it."""
    async with prefetched_profile_scopes([runner._authorization_home_for_source(source)]):
        return check() if check is not None else runner._is_user_authorized_for_source(source, **kwargs)


@contextlib.asynccontextmanager
async def prepared_profile_runtime_scope(profile_home: Path):
    """``gateway.run._async_profile_runtime_scope``: bind *profile_home*'s scope with its secrets and
    terminal policy read off the loop, and record them for the body."""
    from gateway.run import _profile_runtime_scope
    secrets, terminal, generation = await prepare_profile_scope(profile_home)
    with _profile_runtime_scope(Path(profile_home), secrets, prepared_terminal_scope=terminal), \
            remember_prepared(profile_home, (secrets, terminal), generation):
        yield


@contextlib.asynccontextmanager
async def prefetched_profile_scopes(profile_homes: Iterable[Any], *, launch: bool = False, fresh: bool = False):
    """Bind nothing, but prepare each home in *profile_homes* (``None`` entries skipped), and with
    *launch* the launch profile's own scope once the process multiplexes, for the body."""
    from tui_gateway.launch_profile_policy import prepare_launch_profile_scope
    with contextlib.ExitStack() as stack:
        for home in dict.fromkeys(h for h in profile_homes if h is not None):
            try:
                secrets, terminal, generation = await prepare_profile_scope(Path(home), fresh=fresh)
            except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- the body's own bind meets it where it is handled
                logger.debug("Off-loop scope preparation for %s failed; the body binds it inline", home, exc_info=True)
                if fresh:  # nor may the record this re-read replaces answer for it instead
                    stack.enter_context(remember_prepared(home, None, scope_generation()))
                continue
            stack.enter_context(remember_prepared(home, (secrets, terminal), generation))
        launch_scope: Optional[tuple] = None
        if launch:
            try:
                launch_scope = await prepare_launch_profile_scope()
            except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- as above, for the launch scope
                logger.debug("Off-loop launch scope preparation failed; the body binds it inline", exc_info=True)
        if launch_scope is not None:
            home, prepared, generation = launch_scope
            stack.enter_context(remember_prepared(home, prepared, generation, "launch"))
        yield


def prefetched_delivery_scopes(adapter: Any, event: Any):
    """The scopes *adapter* binds on the loop while it handles and answers *event*, prepared for the
    body: the transport profile (activity authorization), the routed one (media delivery) and the
    launch profile's own scope (the activity probe's ``_standalone_launch_scope``). Without a runner
    or a source, a no-op."""
    runner = getattr(adapter, "gateway_runner", None)
    source = getattr(event, "source", None)
    if runner is None or source is None:
        return contextlib.nullcontext()
    homes: list = []
    if getattr(getattr(runner, "config", None), "multiplex_profiles", False):
        try:
            homes = [runner._authorization_home_for_source(source), runner._resolve_profile_home_for_source(source)]
        except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- the task's own binds meet it where it is handled
            logger.debug("Delivery scope homes unresolvable for %s; binding inline", source, exc_info=True)
    return prefetched_profile_scopes(homes, launch=True)
