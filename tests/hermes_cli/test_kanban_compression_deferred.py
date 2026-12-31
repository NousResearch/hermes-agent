"""Compression-deferral sentinel (EX_UNAVAILABLE/69): a soft agent-level turn
deferral must requeue a kanban card WITHOUT spending its retry budget.

The agent's ``compression_deferred`` turn result (lease held by a concurrent
compression path) assumes an interactive session with a next message; a one-shot
kanban worker has none, so it exits with the sentinel. The dispatcher must treat
that exactly like the rate-limit wall: release to the source phase, record a
``compression_deferred`` run outcome, count NO failure.

Regression: 2026-12-28/29 — 15 deferral crash events across three
researcher session cards in ~32h; each card auto-blocked at
``failure_limit=2``, silently stalling the crypto-learning course queue.
"""
import os

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kd
from hermes_cli.turn_exit import turn_exit_code


def _dead_pid() -> int:
    """A pid that does not exist, so no liveness check can see a live worker."""
    pid = 900000
    while pid < 4000000:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return pid
        except PermissionError:
            pass  # exists but not ours — keep looking
        pid += 7
    raise RuntimeError("no dead pid found")


def test_exit_code_kind_maps_the_sentinel():
    assert kb.KANBAN_COMPRESSION_DEFERRED_EXIT_CODE == 69
    assert kd._exit_code_kind(69) == ("compression_deferred", 69)
    # the existing sentinels keep their kinds
    assert kd._exit_code_kind(kb.KANBAN_RATE_LIMIT_EXIT_CODE)[0] == "rate_limited"
    assert kd._exit_code_kind(kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE)[0] == "terminal_provider"
    assert kd._exit_code_kind(1)[0] == "nonzero_exit"


def test_classify_dead_worker_exit_flags_the_deferral():
    dead = kd._classify_dead_worker_exit(_dead_pid(), "test:owner", exit_code=69)
    assert dead.compression_deferred is True
    assert dead.rate_limited is False
    assert dead.protocol_violation is False
    assert dead.terminal_provider is False
    assert dead.event_kind == "compression_deferred"
    assert dead.run_outcome == "compression_deferred"
    # a rate-limited death still labels itself, a plain crash still labels itself
    assert kd._DeadWorker("rate_limited", 75, "e", "rate_limited", {}, rate_limited=True).run_outcome == "rate_limited"
    assert kd._DeadWorker("nonzero_exit", 1, "e", "crashed", {}).run_outcome == "crashed"


def test_turn_exit_code_maps_deferral_only_for_workers():
    result = {
        "partial": True, "completed": False, "failed": False,
        "compression_deferred": True,
    }
    assert (
        turn_exit_code(result, kanban_worker=True)
        == kb.KANBAN_COMPRESSION_DEFERRED_EXIT_CODE
    )
    # An interactive session keeps the old behavior: a soft deferral is not a
    # process failure, and the session simply receives the next message.
    assert turn_exit_code(result, kanban_worker=False) == 1