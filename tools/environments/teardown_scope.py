"""Teardown scope for terminal environments: which profile a teardown runs in, and where a
garbage-collected environment's cleanup may run.

Teardown runs on the idle reaper thread, at exit or under GC, none of which carry the owning
profile's scope (``owner_scope``). A finalizer runs on whichever thread triggered the collection,
so ``BaseEnvironment.__del__`` asks :func:`finalizer_must_hand_off` and hands the cleanup to a
tracked worker (:func:`start_finalizer_worker`, joined by :func:`wait_for_finalizers` at exit)
instead of blocking an event loop or re-taking a lock its own thread holds (#158591).
"""

import asyncio
import contextlib
import threading
import time
from pathlib import Path
from typing import Callable

from hermes_constants import get_hermes_home

_TEARDOWN_STATE = threading.local()
_FINALIZER_THREADS: set[threading.Thread] = set()
_FINALIZER_LOCK = threading.Lock()


@contextlib.contextmanager
def profile_home_scope(home):
    """Bind local profile *home* (home, secrets and terminal policy together) for a body that runs
    outside that profile's scope.

    A no-op when *home* is unknown, already the home in effect here, or inside a hosted scope: a
    hosted sandbox's operations already carry the scope that created them (``ScopedEnvironment``),
    and a hosted activity may not switch profiles. External secret sources are not hydrated; the
    body only needs the profile's paths and its own ``.env``. The no-op for the home in effect
    keeps a same-profile finalizer that runs inline away from the profile loaders and their locks
    (``load_env_file``), which the collecting thread may be holding.
    """
    from tools.environments.sandbox_scope import hosted_scope
    if home is None or hosted_scope() is not None or Path(home) == get_hermes_home():
        yield
        return
    from agent.runtime_scope import bind_profile_scope
    with bind_profile_scope(home, hydrate_secrets=False):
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


def start_finalizer_worker(run: Callable[[], None], *, name: str) -> None:
    """Run *run* on a daemon worker that :func:`wait_for_finalizers` joins. The worker starts with
    an empty context: *run* binds the owning profile itself (the collecting thread's scope
    belongs to whatever turn happened to allocate)."""
    def main() -> None:
        try:
            run()
        finally:
            with _FINALIZER_LOCK:
                _FINALIZER_THREADS.discard(threading.current_thread())

    # health: allow HX012 -- the collecting thread's scope is not the owner's; run binds the owner
    worker = threading.Thread(target=main, daemon=True, name=name)
    with _FINALIZER_LOCK:
        _FINALIZER_THREADS.add(worker)
    worker.start()


def wait_for_finalizers(timeout: float) -> bool:
    """Join the cleanup workers of collected environments; False when *timeout* ran out first."""
    deadline = time.monotonic() + timeout
    while True:
        with _FINALIZER_LOCK:
            pending = [t for t in _FINALIZER_THREADS if t.is_alive()]
        remaining = deadline - time.monotonic()
        if not pending:
            return True
        if remaining <= 0:
            return False
        pending[0].join(timeout=remaining)
