"""Shut down the per-runner gateway turn pools a test leaked (autouse via tests/conftest.py)."""

import threading
import warnings

import pytest

# ``GatewayRunner._get_executor`` builds ``_UnboundedThreadExecutor(thread_name_prefix="hermes-gateway")``.
_RUNNER_POOL_STARTER = "hermes-gateway_starter"


def _shut_down_quietly(executor) -> None:
    try:
        executor.shutdown(wait=False, cancel_futures=True)  # parked workers exit; busy ones finish
    except Exception:
        pass  # teardown must never fail a passing test


class LeakedTurnPoolWedgedWarning(pytest.PytestWarning):
    """A leaked runner turn pool did not shut down within the teardown's bound."""


def _pool_thread_names(pool) -> list[str]:
    names = [pool._starter.name]
    try:  # read without the pool lock: a wedged pool may be holding it
        names += sorted(t.name for t in tuple(pool._threads))
        names += sorted(w.thread.name for w in tuple(pool._idle) if w.thread is not None)
    except Exception:
        pass
    return names


def _shut_down_pools_started_since(before: set, *, timeout: float = 5.0) -> None:
    """Shut every runner turn pool whose starter thread is not in ``before``.

    ``_UnboundedThreadExecutor.shutdown`` takes the pool lock and joins the starter without a
    timeout, so it runs on a daemon helper with a bounded wait. A pool that does not shut in time
    (lock held, starter wedged) is reported as a ``LeakedTurnPoolWedgedWarning`` naming its
    threads, never dropped silently: its starter is in every later snapshot, so no later teardown
    would see it again.
    """
    wedged = []
    for thread in threading.enumerate():
        target = getattr(thread, "_target", None)
        if (
            thread in before
            or thread.name != _RUNNER_POOL_STARTER
            or getattr(target, "__name__", "") != "_start_workers"
        ):
            continue
        pool = target.__self__
        stopper = threading.Thread(
            target=_shut_down_quietly, args=(pool,), name="leaked-turn-pool-shutdown", daemon=True,
        )
        stopper.start()
        stopper.join(timeout=timeout)
        if stopper.is_alive() or pool._starter.is_alive():
            wedged.append(_pool_thread_names(pool))
    # Warn only after every pool had its shutdown attempt: under -W error the first warning
    # raises, and the healthy pools after it would otherwise stay running.
    for names in wedged:
        warnings.warn(
            LeakedTurnPoolWedgedWarning(
                f"leaked gateway turn pool did not shut down within {timeout:g}s "
                f"(pool lock held or starter wedged); still alive: {names}"
            ),
            stacklevel=2,
        )


@pytest.fixture(autouse=True)
def _shut_down_leaked_turn_executors():
    """Shut down the per-runner gateway turn pools a test created but never shut down.

    Most gateway tests build a runner (``object.__new__(GatewayRunner)`` or ``GatewayRunner(...)``)
    and never call ``_shutdown_executor``. Its ``_UnboundedThreadExecutor`` keeps a starter thread
    blocked on its queue forever (the bound-method target pins the executor, so GC never frees it)
    plus a parked worker per finished item, so every such test left 2+ threads for the rest of the
    worker process. Found by thread scan, not by runner: no import, and it covers every way a test
    builds one.

    Only RUNNER-owned pools (``GatewayRunner._get_executor``'s ``hermes-gateway`` prefix) are shut:
    a runner pool dies with its runner. Process-wide lazy singletons (``api_server_runs``'
    ``hermes-api-turn`` pool) outlive any one test and a later test reuses them, so shutting one
    here poisons it ("cannot schedule new futures after shutdown"); their own fixtures retire them.
    Thread OBJECTS are snapshotted (not idents, which the OS recycles) so pools started before the
    test (wider-scoped fixtures) are left alone. See ``_shut_down_pools_started_since`` for the
    bounded, warned shutdown.
    """
    before = set(threading.enumerate())
    yield
    _shut_down_pools_started_since(before)
