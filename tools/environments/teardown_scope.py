"""Teardown scope for terminal environments: which profile a teardown runs in, and where a
garbage-collected environment's cleanup may run.

Teardown runs on the idle reaper thread, at exit or under GC, none of which carry the owning
profile's scope (``owner_scope``). A finalizer runs on whichever thread triggered the collection,
so ``BaseEnvironment.__del__`` asks :func:`finalizer_must_hand_off` and hands the cleanup to a
counted worker (:func:`start_finalizer_worker`, awaited by :func:`wait_for_finalizers` at exit)
instead of blocking an event loop or re-taking a lock its own thread holds (#158591).
"""

import asyncio
import contextlib
import logging
import threading
from pathlib import Path
from typing import Callable

from agent.runtime_scope import bind_profile_scope
from hermes_cli.config_backend import ConfigBackendUnavailable  # a SystemExit: a config-plane outage
from hermes_constants import get_hermes_home
from hermes_scope import current_scope
from tools.environments.sandbox_scope import hosted_scope

logger = logging.getLogger(__name__)

_TEARDOWN_STATE = threading.local()
# Reentrant: a GC pass can fire while this thread holds it (an allocation inside
# wait_for_finalizers) and finalize an env that registers another worker.
_FINALIZERS = threading.Condition(threading.RLock())
_finalizers_pending = 0


def _unbound_worker() -> bool:
    """A finalizer worker with nothing bound yet: its empty context resolves the launch home but
    carries none of the owner's secrets or terminal policy, so even that home is bound there."""
    if not getattr(_TEARDOWN_STATE, "on_worker", False):
        return False
    return current_scope() is None


@contextlib.contextmanager
def profile_home_scope(home):
    """Bind local profile *home* (home, secrets and terminal policy together) for a body that runs
    outside that profile's scope.

    A no-op when *home* is unknown, already the home in effect here (except on a finalizer worker
    with nothing bound, see :func:`_unbound_worker`), or inside a hosted scope: a
    hosted sandbox's operations already carry the scope that created them (``ScopedEnvironment``),
    and a hosted activity may not switch profiles. External secret sources are not hydrated; the
    body only needs the profile's paths and its own ``.env``. The no-op for the home in effect
    keeps a same-profile finalizer that runs inline away from the profile loaders and their locks
    (``load_env_file``), which the collecting thread may be holding. A bind that fails (a
    config-backend outage raises ``SystemExit``) is logged and the body runs unbound.
    """
    if home is None or hosted_scope() is not None or (Path(home) == get_hermes_home() and not _unbound_worker()):
        yield
        return
    with contextlib.ExitStack() as bound:
        try:
            bound.enter_context(bind_profile_scope(home, hydrate_secrets=False))
        except (Exception, ConfigBackendUnavailable):
            # The teardown itself (terminating a sandbox) matters more than where its files land.
            logger.warning("Could not bind profile %s for a teardown; running it unbound", home, exc_info=True)
        yield


@contextlib.contextmanager
def teardown_in_progress():
    """Mark this thread as inside a teardown or sync-back while the body runs.

    A garbage collection that fires here (any allocation can trigger one) must not run another
    environment's cleanup inline: that cleanup waits for the profile-wide ``.sync.lock`` this
    thread may already hold, a flock on a second open file description, so the thread waits on
    itself and CPython stays mid-collection for the rest of the process (#158591)."""
    depth = getattr(_TEARDOWN_STATE, "depth", 0)
    _TEARDOWN_STATE.depth = depth + 1
    try:
        yield
    finally:
        _TEARDOWN_STATE.depth = depth


@contextlib.contextmanager
def owner_scope(env):
    """Run *env*'s teardown in the profile that created it.

    Unscoped, sync-back and the persistent snapshot stores (modal, vercel and catalog-plugin
    backends) resolve the launch profile's home instead. The body counts as a teardown for
    :func:`teardown_in_progress`, marked before any profile state is built.
    """
    with teardown_in_progress(), profile_home_scope(getattr(env, "_owner_hermes_home", None)):
        yield


def finalizer_must_hand_off(env) -> bool:
    """True when a finalizer must not run *env*'s cleanup on the current thread: an asyncio loop
    runs here (the gateway, the TUI and dashboard servers, the CLI's prompt loop), the thread is
    inside a teardown (see :func:`teardown_in_progress`), or *env* belongs to another profile
    (binding it would build that profile's state from an arbitrary allocation site)."""
    if getattr(_TEARDOWN_STATE, "depth", 0) > 0 or asyncio._get_running_loop() is not None:
        return True
    owner = getattr(env, "_owner_hermes_home", None)
    return owner is not None and Path(owner) != get_hermes_home()


def _finalizer_done() -> None:
    global _finalizers_pending
    with _FINALIZERS:
        _finalizers_pending -= 1
        _FINALIZERS.notify_all()


def start_finalizer_worker(run: Callable[[], None], *, name: str) -> None:
    """Run *run* on a daemon worker that :func:`wait_for_finalizers` waits for. The worker starts
    with an empty context, and :func:`profile_home_scope` binds the owner there even when it is
    the launch home (the collecting thread's scope belongs to whatever turn happened to allocate).
    Counted before it starts, so a drain never misses a worker that has not run yet."""
    global _finalizers_pending

    def main() -> None:
        _TEARDOWN_STATE.on_worker = True
        try:
            run()
        finally:
            _finalizer_done()

    # health: allow HX012 -- the collecting thread's scope is not the owner's; run binds the owner
    worker = threading.Thread(target=main, daemon=True, name=name)
    with _FINALIZERS:
        _finalizers_pending += 1
    try:
        worker.start()
    except BaseException:
        _finalizer_done()
        raise


def wait_for_finalizers(timeout: float) -> bool:
    """Wait for the cleanup workers of collected environments; False when *timeout* ran out first."""
    with _FINALIZERS:
        return _FINALIZERS.wait_for(lambda: _finalizers_pending == 0, timeout=timeout)
