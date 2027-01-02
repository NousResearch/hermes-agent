"""Prepare, off the event loop, the profile scopes a gateway body re-enters synchronously on it.

Entering a profile's scope reads its ``.env`` and ``config.yaml``. The async entries here read them
in a worker thread and record the result for their body (``agent.prepared_scopes``), so the
synchronous ``_profile_runtime_scope`` / ``launch_profile_runtime_scope`` binds that authorization,
the activity probe, media delivery and native validation make on the loop inside it read nothing
(#153063). A scope whose preparation raises (``ConfigBackendUnavailable`` included: it is a
``SystemExit`` the message task contains to one turn) is left unprepared: the body's own bind then
reads it and raises at the site that handles that error today.

Sender authorization (#152902): an async entry defers its event until the transport profile's scope is
prepared (:func:`authorize_prepared`, :func:`await_authorization_ready`): a cold or reloading
secret-source pull runs in a worker while the event waits, and the check then reads the fresh policy,
so the loop never stalls and no sender is refused because a pull had not finished. A synchronous
sender check that cannot await follows :func:`authorize_under`: it never denies because policy is
pending. An allow from the newest loaded snapshot returns at once; a deny, or no snapshot (none yet, or
dropped by a failed refresh), blocks for the pull exactly as main did and answers from what loaded.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import weakref
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterable, Optional

from agent.prepared_scopes import prepared_for, remember_prepared, scope_generation
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import hermes_home_key

logger = logging.getLogger("gateway.run")
# Per home key: (secrets, terminal policy) of the newest scope prepared or bound ready for it, and the
# refreshes in flight. Updated by every worker preparation AND every ready synchronous bind (epoch
# fenced), so a reload a worker finished (``session_tui_ops`` re-pulls without this module) is the
# snapshot the next pull sees; a failed refresh drops it (``_clear_last_prepared``).
_LAST_PREPARED: dict[str, tuple] = {}
_LAST_EPOCH: dict[str, int] = {}
_REFRESHING: dict[str, asyncio.Task] = {}
_LAST_LOCK = threading.Lock()
# Per-request preparation receipts: a preparation THIS task awaited (await_authorization_ready),
# bound to the owning task and to the scope generation it was built from. The home-global
# ``_LAST_PREPARED`` is a cache for the non-final snapshot bind; a new request's snapshot-less deny
# fallback must re-pull instead of consuming an earlier request's result as its own receipt
# (#170910 F2). Entries: (home key, generation, weakref to the owning task, (secrets, terminal)).
_REQUEST_RECEIPTS: ContextVar[tuple] = ContextVar("profile_scope_request_receipts", default=())


def _clear_last_prepared(profile_home: Any) -> None:
    """Drop any cached fallback policy for *profile_home* and bump its epoch so an older in-flight
    preparation cannot repopulate it out of order. Best-effort on un-keyable paths."""
    with contextlib.suppress(Exception):
        key = hermes_home_key(Path(profile_home))
        with _LAST_LOCK:
            _LAST_PREPARED.pop(key, None)
            _LAST_EPOCH[key] = _LAST_EPOCH.get(key, 0) + 1


class _ScopeInvalidatedError(RuntimeError):
    """Raised when a profile scope is invalidated while its off-loop preparation is in flight.
    Inherits Exception (not SystemExit) so callers catching Exception never crash the shared loop."""


async def prepare_profile_scope(profile_home: Path, *, fresh: bool = False) -> tuple:
    """``(secrets, terminal policy, scope generation)`` for *profile_home*, read in a worker thread
    (#144883) unless the enclosing body already prepared it (and *fresh* is False)."""
    from gateway.run import _load_profile_secret_scope, _profile_runtime_scope
    from gateway.run_profile_scope import prepare_profile_runtime_scope
    for _attempt in range(2):
        generation = scope_generation()
        prepared = None if fresh else prepared_for(profile_home)
        if prepared is not None:
            return (*prepared, generation)
        key = hermes_home_key(profile_home)
        with _LAST_LOCK:
            epoch = _LAST_EPOCH.get(key, 0)
        prepared = await asyncio.to_thread(
            prepare_profile_runtime_scope, Path(profile_home), _load_profile_secret_scope, _profile_runtime_scope)
        with _LAST_LOCK:
            if _LAST_EPOCH.get(key, 0) != epoch:
                raise _ScopeInvalidatedError(f"profile scope for {profile_home} was invalidated during preparation")
            if scope_generation() == generation:
                _LAST_PREPARED[key] = prepared
                return (*prepared, generation)
    raise _ScopeInvalidatedError(f"profile scope generation for {profile_home} changed during preparation")


def _last_prepared(profile_home: Path) -> Optional[tuple]:
    with _LAST_LOCK:
        return _LAST_PREPARED.get(hermes_home_key(profile_home))


def _current_task() -> Optional[asyncio.Task]:
    try:
        return asyncio.current_task()
    except RuntimeError:  # no running event loop on this thread
        return None


def _remember_request_receipt(profile_home: Any, prepared: tuple) -> None:
    """Record the preparation this task awaited as its request receipt: bound to the owning task and
    to the scope generation it was built from, so only this request's own synchronous re-entries
    bind it (#170910 F2)."""
    task = _current_task()
    if task is None:
        return
    secrets, terminal, generation = prepared
    key = hermes_home_key(Path(profile_home))
    kept = tuple(e for e in _REQUEST_RECEIPTS.get() if e[0] != key and e[2] is not None and e[2]() is task)
    _REQUEST_RECEIPTS.set((*kept, (key, generation, weakref.ref(task), (secrets, terminal))))


def _request_receipt(profile_home: Path) -> Optional[tuple]:
    """``(secrets, terminal policy)`` this task awaited a preparation for, or ``None``: nothing was
    awaited for *profile_home* in this task (another task's receipt, a cache hit or a record a task
    this one spawned inherited matches nothing), or a Hermes ``.env``/config write retired it."""
    entries = _REQUEST_RECEIPTS.get()
    if not entries:
        return None
    task = _current_task()
    if task is None:
        return None
    key, generation = hermes_home_key(profile_home), scope_generation()
    for entry_key, entry_generation, owner, prepared in reversed(entries):
        if entry_key == key and owner is not None and owner() is task:
            return prepared if entry_generation == generation else None
    return None


def _refresh_off_loop(profile_home: Path) -> asyncio.Task:
    """The off-loop preparation of *profile_home* in flight, started if none is. Resolves to the
    ``(secrets, terminal policy, generation)`` it prepared (``None`` when it failed)."""
    key = hermes_home_key(profile_home)

    async def _run_refresh() -> Optional[tuple]:
        # Contain ConfigBackendUnavailable (SystemExit) inside the task so it never terminates the
        # shared gateway event loop, and drop the stale fallback snapshot on failure.
        try:
            return await prepare_profile_scope(Path(profile_home), fresh=True)
        except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- background refresh must never crash the shared loop
            _clear_last_prepared(profile_home)
            logger.debug("Off-loop refresh of %s failed; cleared stale policy", profile_home, exc_info=True)
            return None

    with _LAST_LOCK:
        if (running := _REFRESHING.get(key)) is not None:
            return running
        task = asyncio.get_running_loop().create_task(_run_refresh())
        _REFRESHING[key] = task

    def _done(_done_task: asyncio.Task) -> None:
        with _LAST_LOCK:
            _REFRESHING.pop(key, None)
    task.add_done_callback(_done)
    return task


def _retire_request_receipt(profile_home: Any) -> None:
    """Drop THIS task's receipt for *profile_home* (#170910 F2 delta). A fresh preparation that
    failed must not leave the earlier request's receipt authoritative: the synchronous checks that
    follow then see no awaited result for this home, exactly like a request that never awaited."""
    task = _current_task()
    if task is None:
        return
    key = hermes_home_key(Path(profile_home))
    entries = _REQUEST_RECEIPTS.get()
    kept = tuple(e for e in entries if not (e[0] == key and e[2] is not None and e[2]() is task))
    if len(kept) != len(entries):
        _REQUEST_RECEIPTS.set(kept)


def _settle_awaited_preparation(profile_home: Any, prepared: Optional[tuple]) -> None:
    """Settle what a task awaited as its request receipt (#170910 F2 delta): success records the
    preparation (replacing any earlier receipt for the home); failure retires the earlier receipt
    instead of carrying its custody forward as this request's completed result. The outcomes stay
    distinct: a failed fresh preparation is pending policy answered as main, never a final deny
    judged on the previous request's snapshot."""
    if prepared is None:
        _retire_request_receipt(profile_home)
    else:
        _remember_request_receipt(profile_home, prepared)


async def await_authorization_ready(profile_home: Any) -> None:
    """For an async adapter entry about to call a synchronous authorization predicate (a button tap, an
    inline query, message intake): wait, off the loop, for *profile_home*'s current secret-source pull
    (starting one if it is cold), so the predicate then reads the loaded policy. The awaited result
    settles this task's request receipt explicitly (#170910 F2 delta): a successful preparation is
    this request's receipt, a failed one retires the earlier receipt (``_run_refresh`` already dropped
    the stale snapshot) so the predicate answers as main would instead of binding the earlier result."""
    if profile_home is None or authorization_scope_ready(profile_home):
        return
    with contextlib.suppress(Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- the predicate meets it
        prepared = await asyncio.shield(_refresh_off_loop(Path(profile_home)))
        _settle_awaited_preparation(profile_home, prepared)


def with_authorization_prepare(check: Any, profile_home: Any) -> Any:
    """Give an adapter authorization predicate its ``prepare()`` coroutine: the off-loop wait for
    *profile_home*'s policy that async adapter entries await first (``helpers.authorization_ready``).

    Fresh-prepare contract (#170910 F2): the preparation awaited here is recorded as a receipt for
    THIS task and its scope generation, and the synchronous checks that follow in the same task bind
    it without pulling again. A receipt belongs to the task, not to one logical action: an adapter
    that handles an independent request for the same profile in the same task must await
    ``prepare()`` again for it, so the new request re-pulls instead of reusing the earlier answer
    (a task that did not await for a new request keeps its existing receipt until the scope
    generation moves). A prepare whose fresh preparation fails retires the task's earlier receipt
    instead of leaving it authoritative as this request's result."""
    async def prepare() -> None:
        await await_authorization_ready(profile_home)
    check.prepare = prepare
    return check


@contextlib.contextmanager
def authorization_scope(profile_home: Path, *, hydrate_secrets: bool = True, snapshot: bool = True):
    """``gateway.run._profile_runtime_scope`` for a synchronous authorization check. On the event loop,
    outside a body that prepared *profile_home*, while its secret-source pull is still needed: bind the
    newest loaded snapshot for it and refresh it off the loop. ``snapshot=False`` (or no snapshot): bind
    as main did, a pending home pulled inline (waiting for a pull already in flight); see
    :func:`authorize_under` for when each is the answer. A home whose helper retry is in flight or
    pending (#166299) never pulls inline here: its retry runs off the loop (#170910). A request that
    awaited its preparation binds that request's own generation-bound receipt even on the
    snapshot-less deny fallback, so a deny after an awaited preparation cannot trigger a synchronous
    fetch; a bare cache hit (``_LAST_PREPARED``) is only a snapshot for a non-final bind. Every bind
    of loaded policy records it, unless a failure invalidated the home meanwhile (its epoch moved)."""
    from gateway.run import _profile_runtime_scope
    from hermes_scope import current_state
    home = Path(profile_home)
    key = hermes_home_key(home)
    with _LAST_LOCK:
        epoch = _LAST_EPOCH.get(key, 0)
    ready, retry_pending = _authorization_scope_state(home)
    # The preparation THIS request awaited (a generation-bound receipt, #170910 F2) is this request's
    # policy: bind it even when *snapshot* is False, so a deny after an awaited preparation never
    # falls back to a synchronous external fetch on the loop. A cached `_LAST_PREPARED` from another
    # request is only the non-final snapshot bind; the snapshot-less deny fallback re-pulls instead
    # of calling an earlier request's result final.
    receipt = None if ready else _request_receipt(home)
    last = receipt if receipt is not None else (None if ready or not snapshot else _last_prepared(home))
    if last is not None:
        _refresh_off_loop(home)
    elif retry_pending and _on_loop():
        # An unawaited sync path cannot wait for the retry: hand it to the off-loop preparation so
        # the helper runs in a worker and the next check binds its snapshot.
        _refresh_off_loop(home)
    secrets, terminal = last if last is not None else (None, None)
    # An attempted-but-unloaded home's helper retry runs off the loop only (#170910): never pull it
    # inline here, on the deny fallback or a snapshot-less bind; its loaded values/.env still bind.
    pull = (hydrate_secrets or not (ready or snapshot)) and not retry_pending
    with _profile_runtime_scope(home, secrets, hydrate_secrets=pull, prepared_terminal_scope=terminal):
        if last is None and (ready or pull) and _on_loop() and (bound := current_state()).secrets is not None:
            with _LAST_LOCK:  # the newest loaded policy, e.g. after a reload a worker finished
                if _LAST_EPOCH.get(key, 0) == epoch:
                    _LAST_PREPARED[key] = (dict(bound.secrets.mapping), bound.terminal)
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
    the refresh runs off the loop; a deny, or no snapshot (none yet, or dropped by a failed refresh, so a
    failed refresh never authorizes from a stale one), blocks for the pull exactly as main did and is
    answered from the loaded policy. An entry that awaited ``await_authorization_ready`` first is fast;
    one that did not behaves like main (correct, possibly slow). A deny judged on a snapshot is never
    final; one judged on this request's own awaited preparation (its receipt) is. A falsy result is a
    deny."""
    home = Path(profile_home)
    ready = authorization_scope_ready(home)
    receipt = None if ready else _request_receipt(home)
    if ready or receipt is not None or _last_prepared(home) is not None:
        with authorization_scope(home, hydrate_secrets=hydrate_secrets):
            if (verdict := check()) or ready or receipt is not None:
                return verdict
    with authorization_scope(home, snapshot=False):
        return check()


def _authorization_scope_state(profile_home: Path) -> tuple[bool, bool]:
    """``(ready, retry_pending)`` for *profile_home* as one decision: no home, off the loop or prepared
    by the enclosing body is ready; on the loop the loader's atomic state decides (one locked read,
    #170910 F11). An attempted-but-unloaded home is not ready and reports *retry_pending* so a bind
    never hydrates its warning-only command helper inline on the event loop."""
    if not _on_loop() or prepared_for(profile_home) is not None:
        return True, False
    from hermes_cli.env_loader import secret_sources_scope_state
    return secret_sources_scope_state(profile_home)


def authorization_scope_ready(profile_home: Any) -> bool:
    """Whether a synchronous bind of *profile_home* pulls no source: no home, off the loop, prepared by the
    enclosing body, or loaded (or needing no pull) in the loader. An attempted-but-unloaded home (a
    warning-only command helper kept retryable in-process, #166299) still runs its helper on hydrate, so
    it is NOT settled here: the async entries prepare it off the loop first and the sync authorize path
    binds that prepared snapshot instead of hydrating inline on the event loop (#170910)."""
    if profile_home is None:
        return True
    return _authorization_scope_state(Path(profile_home))[0]


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


async def authorize_prepared(runner: Any, source: Any, check: Optional[Any] = None) -> Any:
    """``runner._is_user_authorized_for_source(source)`` (or *check()*) for an async entry: the
    transport profile's scope is prepared off the loop first, so the event waits for a cold or reloading
    pull and is then judged on the fresh policy, never refused for it. If preparation fails, fails
    closed without falling back to inline on-loop hydration or a stale snapshot."""
    home = runner._authorization_home_for_source(source)
    if home is None:
        return check() if check is not None else runner._is_user_authorized_for_source(source)
    try:
        secrets, terminal, generation = await prepare_profile_scope(Path(home))
    except _ScopeInvalidatedError:  # a reload moved the scope mid-preparation: pending, not failed
        logger.debug("Authorization preparation for %s was invalidated; checking as main", home, exc_info=True)
        return check() if check is not None else runner._is_user_authorized_for_source(source)
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- fail closed off-loop; never pull inline or propagate SystemExit
        _clear_last_prepared(home)
        logger.debug("Off-loop authorization preparation for %s failed; refusing", home, exc_info=True)
        return None if check is not None else False
    with remember_prepared(home, (secrets, terminal), generation):
        return check() if check is not None else runner._is_user_authorized_for_source(source)


@contextlib.asynccontextmanager
async def prepared_profile_runtime_scope(profile_home: Path):
    """``gateway.run._async_profile_runtime_scope``: bind *profile_home*'s scope with its secrets and
    terminal policy read off the loop, and record them for the body. A preparation invalidated by a
    concurrent config/env write (``_ScopeInvalidatedError``: any profile's write bumps the process
    generation) falls back to an uncached off-loop preparation, so the admitted turn still runs and
    nothing stale is recorded for later bodies."""
    from gateway.run import _load_profile_secret_scope, _profile_runtime_scope
    from gateway.run_profile_scope import prepare_profile_runtime_scope
    try:
        secrets, terminal, generation = await prepare_profile_scope(profile_home)
    except _ScopeInvalidatedError:
        logger.debug("Scope preparation for %s was invalidated; binding uncached off-loop", profile_home, exc_info=True)
        secrets, terminal = await asyncio.to_thread(
            prepare_profile_runtime_scope, Path(profile_home), _load_profile_secret_scope, _profile_runtime_scope)
        with _profile_runtime_scope(Path(profile_home), secrets, prepared_terminal_scope=terminal):
            yield
        return
    with _profile_runtime_scope(Path(profile_home), secrets, prepared_terminal_scope=terminal), \
            remember_prepared(profile_home, (secrets, terminal), generation):
        yield


async def run_platform_event_in_scope(scope_cm: Any, profile_home: Any, handler: Any, event: Any, source: Any) -> Any:
    """Enter *scope_cm* and invoke *handler(event, source)*, containing ``ConfigBackendUnavailable``
    (a ``SystemExit``) so a broken remote backend drops the event without crashing the gateway loop."""
    try:
        async with scope_cm:
            return await handler(event, source)
    except ConfigBackendUnavailable:
        if profile_home is not None:
            _clear_last_prepared(profile_home)
        logger.warning("Dropping platform event for %s: config backend unavailable", profile_home, exc_info=True)
        return None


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
                _clear_last_prepared(home)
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
