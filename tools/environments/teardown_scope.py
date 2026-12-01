"""Teardown scope for terminal environments: which profile a teardown runs in, and where a
garbage-collected environment's cleanup may run.

The idle reaper, atexit and a collecting thread need not carry the owning profile's scope, so a
teardown binds it (``owner_scope``). A finalizer runs on whichever thread triggered the collection,
so ``BaseEnvironment.__del__`` asks :func:`finalizer_must_hand_off` and hands the cleanup to a
counted worker (:func:`start_finalizer_worker`, awaited by :func:`wait_for_finalizers` at exit)
instead of blocking an event loop or re-taking a lock its own thread holds (#158591).
"""

import asyncio
import contextlib
import contextvars
import logging
import threading
from pathlib import Path
from typing import Callable

from agent.runtime_scope import bind_profile_scope
from hermes_cli.config_backend import ConfigBackendUnavailable  # a SystemExit: a config-plane outage
from hermes_constants import get_hermes_home
from tools.environments.sandbox_scope import hosted_scope

logger = logging.getLogger(__name__)

_TEARDOWN_STATE = threading.local()
# Reentrant: a GC pass can fire while this thread holds it (an allocation inside
# wait_for_finalizers) and finalize an env that registers another worker.
_FINALIZERS = threading.Condition(threading.RLock())
_finalizers_pending = 0


@contextlib.contextmanager
def profile_home_scope(home):
    """Bind local profile *home* (home, secrets and terminal policy together) for a body that runs
    outside that profile's scope.

    A no-op when *home* is unknown, already the home in effect here, or inside a hosted scope: a
    hosted sandbox's operations already carry the scope that created them (``ScopedEnvironment``),
    and a hosted activity may not switch profiles. External secret sources are not hydrated; the
    body only needs the profile's paths and its own ``.env``. The no-op for the home in effect
    keeps a same-profile finalizer that runs inline away from the profile loaders and their locks
    (``load_env_file``), which the collecting thread may be holding. When the config backend is
    unavailable for the bind (``ConfigBackendUnavailable``, a ``SystemExit`` that would end the
    caller's thread), the body runs in the profile already in effect, as it did before teardown
    was owner-bound: the sandbox still gets terminated, and its files land in that profile.
    """
    if home is None or hosted_scope() is not None or Path(home) == get_hermes_home():
        yield
        return
    with contextlib.ExitStack() as bound:
        try:
            bound.enter_context(bind_profile_scope(home, hydrate_secrets=False))
        except ConfigBackendUnavailable:
            logger.warning("Config for profile %s is unavailable; running its teardown in %s instead",
                           home, get_hermes_home(), exc_info=True)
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


def start_finalizer_worker(run: Callable[[], None], *, name: str, owner_home) -> None:
    """Run *run* on a daemon worker that :func:`wait_for_finalizers` waits for, counted before it
    starts so a drain never misses one that has not run yet. The worker counts itself down when it
    finishes; only a ``start()`` that refused to create the thread counts down here.

    An env of the profile in effect here (or of no recorded profile) runs in a copy of this
    thread's context: its secrets and terminal policy are the ones an inline cleanup would have
    seen. Another profile's env runs in an empty context, where *run* binds that profile; this
    thread's scope belongs to whichever turn happened to allocate.
    """
    global _finalizers_pending
    same_profile = owner_home is None or Path(owner_home) == get_hermes_home()
    context = contextvars.copy_context() if same_profile else contextvars.Context()
    def main() -> None:
        try:
            context.run(run)
        finally:
            _finalizer_done()

    # health: allow HX012 -- the context is chosen above: a copy for the same profile, else empty
    worker = threading.Thread(target=main, daemon=True, name=name)
    with _FINALIZERS:
        _finalizers_pending += 1
    try:
        worker.start()
    except RuntimeError:  # the thread was never created, so main() will not count it down
        _finalizer_done()
        raise


def _finalizer_done() -> None:
    global _finalizers_pending
    with _FINALIZERS:
        _finalizers_pending -= 1
        _FINALIZERS.notify_all()


def wait_for_finalizers(timeout: float) -> bool:
    """Wait for the cleanup workers of collected environments; False when *timeout* ran out first."""
    with _FINALIZERS:
        return _FINALIZERS.wait_for(lambda: _finalizers_pending == 0, timeout=timeout)
