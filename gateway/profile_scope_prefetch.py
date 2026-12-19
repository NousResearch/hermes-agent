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
from pathlib import Path
from typing import Any, Iterable, Optional

from agent.prepared_scopes import prepared_for, remember_prepared, scope_generation
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import hermes_home_key

logger = logging.getLogger("gateway.run")
# Per home key: (secrets, terminal policy) of the newest scope prepared or bound ready for it, and the
# refreshes in flight. Updated by every worker preparation AND every ready synchronous bind, so a reload
# a worker finished (``session_tui_ops`` re-pulls without this module) is the snapshot the next pull sees.
# Only a synchronous check with no async entry to wait at binds it while a pull runs (#152902); async
# entries await the pull itself (:func:`await_authorization_ready`) and never judge on a snapshot.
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
            _LAST_PREPARED[hermes_home_key(profile_home)] = prepared
    return (*prepared, generation)


def _last_prepared(profile_home: Path) -> Optional[tuple]:
    with _LAST_LOCK:
        return _LAST_PREPARED.get(hermes_home_key(profile_home))


def _refresh_off_loop(profile_home: Path) -> asyncio.Task:
    """The off-loop preparation of *profile_home* in flight, started if none is."""
    key = hermes_home_key(profile_home)
    with _LAST_LOCK:
        if (running := _REFRESHING.get(key)) is not None:
            return running
        task = asyncio.get_running_loop().create_task(prepare_profile_scope(Path(profile_home), fresh=True))
        _REFRESHING[key] = task

    def _done(done: asyncio.Task) -> None:
        with _LAST_LOCK:
            _REFRESHING.pop(key, None)
        if not done.cancelled() and done.exception() is not None:
            logger.debug("Off-loop refresh of %s failed", profile_home, exc_info=done.exception())
    task.add_done_callback(_done)
    return task


async def await_authorization_ready(profile_home: Any) -> None:
    """For an async adapter entry about to call a synchronous authorization predicate (a button tap, an
    inline query): wait, off the loop, for *profile_home*'s current secret-source pull (starting one if
    it is cold), so the predicate then reads the loaded policy, never a snapshot or an empty record. A
    failed pull leaves the predicate to answer as it would without this wait."""
    if profile_home is None or authorization_scope_ready(profile_home):
        return
    with contextlib.suppress(Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- the predicate meets it
        await asyncio.shield(_refresh_off_loop(Path(profile_home)))


def with_authorization_prepare(check: Any, profile_home: Any) -> Any:
    """Give an adapter authorization predicate its ``prepare()`` coroutine: the off-loop wait for
    *profile_home*'s policy that async adapter entries await first (``helpers.authorization_ready``)."""
    async def prepare() -> None:
        await await_authorization_ready(profile_home)
    check.prepare = prepare
    return check


@contextlib.contextmanager
def authorization_scope(profile_home: Path, *, hydrate_secrets: bool = True, snapshot: bool = True):
    """``gateway.run._profile_runtime_scope`` for a synchronous authorization check. On the event loop,
    outside a body that prepared *profile_home*, while its secret-source pull is still needed: bind the
    newest loaded snapshot for it and refresh it off the loop. ``snapshot=False`` (or no snapshot yet):
    bind as main did, a pending home pulled inline (waiting for a pull already in flight); see
    :func:`authorize_under` for when each is the answer. Every bind of loaded policy records it."""
    from gateway.run import _profile_runtime_scope
    from hermes_scope import current_state
    home = Path(profile_home)
    ready = authorization_scope_ready(home)
    last = None if ready or not snapshot else _last_prepared(home)
    if last is not None:
        _refresh_off_loop(home)
    secrets, terminal = last if last is not None else (None, None)
    pull = hydrate_secrets or not (ready or snapshot)
    with _profile_runtime_scope(home, secrets, hydrate_secrets=pull, prepared_terminal_scope=terminal):
        if last is None and (ready or pull) and _on_loop() and (bound := current_state()).secrets is not None:
            with _LAST_LOCK:  # the newest loaded policy, e.g. after a reload a worker finished
                _LAST_PREPARED[hermes_home_key(home)] = (dict(bound.secrets.mapping), bound.terminal)
        yield


def under_authorization_home(profile_home: Any, check: Any, *, settle: bool = False) -> Any:
    """``GatewayRunner._under_authorization_profile``: *check()* under the transport home (none: as is).
    *settle* (sender authorization): :func:`authorize_under`'s rule; otherwise one ``authorization_scope``
    bind (the bot-loop guard, whose count must not run twice)."""
    if profile_home is None:
        return check()
    if settle:
        return authorize_under(Path(profile_home), check)
    with authorization_scope(Path(profile_home)):
        return check()


def authorize_under(profile_home: Path, check: Any, *, hydrate_secrets: bool = True) -> Any:
    """THE rule for a synchronous authorization predicate (#152902): it never denies because policy is
    pending. Loaded (or prepared by the enclosing async body): one bind, the loaded answer. Pending (cold,
    or a pull in flight) on the event loop: an allow from the newest loaded snapshot returns at once while
    the refresh runs off the loop; a deny, or no snapshot yet, blocks for the pull exactly as main did and
    is answered from the loaded policy. So an entry that awaited ``await_authorization_ready`` first is
    fast, and one that did not behaves like main (correct, possibly slow). A falsy result is a deny."""
    home = Path(profile_home)
    if authorization_scope_ready(home) or _last_prepared(home) is not None:
        with authorization_scope(home, hydrate_secrets=hydrate_secrets):
            if (verdict := check()) or authorization_scope_ready(home):
                return verdict
    with authorization_scope(home, snapshot=False):
        return check()


def authorization_scope_ready(profile_home: Any) -> bool:
    """Whether a synchronous bind of *profile_home* pulls no source: no home, off the loop, prepared by the
    enclosing body, or loaded (or needing no pull) in the loader."""
    if profile_home is None or not _on_loop():
        return True
    from hermes_cli.env_loader import secret_sources_ready
    home = Path(profile_home)
    return prepared_for(home) is not None or secret_sources_ready(home)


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
