"""SHA-5726 — ``hermes kanban dispatch`` must print a truthful, bucketed result.

Measured failure (three times in one evening): ``--max 3`` printed
``Spawned: 0`` while three workers started on the next dispatcher tick, and
``--max 1`` printed ``Spawned: 0`` while a worker started ~95 s later.

Root cause is not a misprinted number: ``--max`` is a CONCURRENCY cap
(``max_spawn``: running + this pass's spawns), so a board that already had
workers running made the dispatch a silent no-op. The one opaque zero meant
"nothing to do", "someone else claimed it", "no capacity" and "lock held"
alike — and an orchestrator that reads it as "no work happened" re-dispatches
onto a card that is already running.

Contract pinned here:
  * the printed count comes from the same ``DispatchResult`` that drove the
    spawns (K spawns -> ``Spawned: K``);
  * every non-spawn lands in a bucket: already_claimed / no_capacity /
    not_ready, one labeled count each;
  * a pass that starts nothing says WHY and names the next tick;
  * a pass that creates a run prints a positive count on that same invocation,
    and the (run, pid) it claims can be read back from the DB.
"""
from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
import tempfile

import pytest


@pytest.fixture()
def isolated_kanban_home(monkeypatch):
    """Fresh HERMES_HOME with a kanban DB and a real ``default`` profile."""
    test_home = tempfile.mkdtemp(prefix="kanban_dispatch_output_")
    for prof in ("default",):
        prof_dir = os.path.join(test_home, "profiles", prof)
        os.makedirs(prof_dir, exist_ok=True)
        with open(os.path.join(prof_dir, "config.yaml"), "w") as fh:
            fh.write("{}\n")  # identity marker: a bare dir is not a profile
    monkeypatch.setenv("HERMES_HOME", test_home)
    for mod in list(sys.modules.keys()):
        if mod.startswith("hermes_cli") or mod.startswith("hermes_state") or mod == "hermes_constants":
            del sys.modules[mod]
    from hermes_cli import kanban_db_dispatch as kbd

    # The module purge above discards the conftest's memory-sample neutralizer;
    # re-apply it so the host's live memory pressure cannot cap these ticks.
    monkeypatch.setattr(kbd, "_system_memory_sample", dict)
    yield test_home


def _dispatch_args(**overrides):
    base = dict(dry_run=False, max=None, failure_limit=2, json=False)
    base.update(overrides)
    return argparse.Namespace(**base)


def _fake_spawn(*args, **kwargs):
    # A LIVE pid: the reclaim phase reclaims running tasks whose pid is dead,
    # and a recycled fake pid would silently un-run the fixture between ticks.
    return os.getpid()


def _fresh_board(kb):
    # create_board opens its own connection; a second one here would just idle.
    kb.create_board(slug="default", name="Test")


def _ready_card(kb, title="card", assignee="default"):
    from hermes_cli import kanban_db_connect as kbc

    with kbc.connect_closing() as conn:
        return kb.create_task(conn, title=title, assignee=assignee)


# ---------------------------------------------------------------- count truth


@pytest.mark.parametrize("k", [0, 1, 3])
def test_printed_count_equals_the_spawns_that_happened(isolated_kanban_home, monkeypatch, capsys, k):
    """DONE-MEANS 1: K spawns printed as K, for K in {0, 1, 3}."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})
    monkeypatch.setattr(
        kbd,
        "dispatch_once",
        lambda conn, **kw: kb.DispatchResult(
            spawned=[(f"t_{i}", "default", f"/tmp/ws_{i}") for i in range(k)]
        ),
    )

    rc = kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out

    assert rc == 0
    assert f"Spawned:      {k}" in out, out
    assert "Already claimed: 0" in out, out
    assert "No capacity:  0" in out, out
    assert "Not ready:    0" in out, out
    if k == 0:
        # A zero must never be the whole story.
        assert "Nothing started this pass:" in out, out


def test_dry_run_reports_candidates_not_spawns(isolated_kanban_home, monkeypatch, capsys):
    """A dry run starts nothing, so it must not print ``Spawned:``."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})
    monkeypatch.setattr(
        kbd,
        "dispatch_once",
        lambda conn, **kw: kb.DispatchResult(
            spawned=[("t_0", "default", "/tmp/ws"), ("t_1", "default", "/tmp/ws")]
        ),
    )

    kb_cli._cmd_dispatch(_dispatch_args(dry_run=True))
    out = capsys.readouterr().out

    assert "Would spawn:  2" in out, out
    assert "nothing was started" in out, out
    assert "Spawned:" not in out, out


# ------------------------------------------------- the measured zero, explained


def test_zero_at_capacity_names_the_reason_and_the_next_tick(isolated_kanban_home, monkeypatch, capsys):
    """Occurrence 2, exactly: a running worker + ``--max 1`` -> a zero.

    Pre-fix this printed ``Spawned: 0`` and said nothing else. Post-fix it must
    report the bucket, the cap that caused it, and that the row is deferred to
    the dispatcher's next tick — never leave the operator guessing.
    """
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})
    monkeypatch.setattr(kbd, "derive_default_max_in_progress", lambda sample=None: None)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda sample=None: "unknown")

    _fresh_board(kb)
    _ready_card(kb, "already-running")
    with kbc.connect_closing() as conn:
        first = kbd.dispatch_once(conn, spawn_fn=_fake_spawn)
    assert len(first.spawned) == 1, first

    waiting = _ready_card(kb, "waiting-behind-the-cap")
    # The pass below must not spawn anything — that is the point of the test.
    monkeypatch.setattr(
        kbd, "_default_spawn",
        lambda *a, **k: pytest.fail("dispatch spawned despite max_spawn being reached"),
    )

    kb_cli._cmd_dispatch(_dispatch_args(max=1))
    out = capsys.readouterr().out

    assert "Spawned:      0" in out, out
    assert "No capacity:  1" in out, out
    assert "max_spawn 1 reached" in out, out
    assert "1 worker(s) already running" in out, out
    assert f"Deferred to the next dispatcher tick: {waiting}" in out, out
    assert "Nothing started this pass:" in out, out
    assert "next dispatcher tick" in out.split("Nothing started this pass:")[1], out


def test_a_pass_that_creates_a_run_prints_a_positive_count(isolated_kanban_home, monkeypatch, capsys):
    """DONE-MEANS 3: ready card + capacity -> count > 0 on THAT invocation,
    and the claimed (run, pid) can be read back from the DB."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})
    monkeypatch.setattr(kbd, "derive_default_max_in_progress", lambda sample=None: None)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda sample=None: "unknown")
    live_pid = os.getpid()
    monkeypatch.setattr(kbd, "_default_spawn", lambda *a, **k: live_pid)

    _fresh_board(kb)
    task_id = _ready_card(kb, "spawn-me")

    kb_cli._cmd_dispatch(_dispatch_args(max=1))
    out = capsys.readouterr().out

    assert "Spawned:      1" in out, out
    assert re.search(rf"{task_id}.*run=\d+ pid={live_pid}", out), out

    with kbc.connect_closing() as conn:
        task = conn.execute(
            "SELECT status, worker_pid, current_run_id FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        run = conn.execute(
            "SELECT id, status, worker_pid FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1",
            (task_id,),
        ).fetchone()
    assert task["status"] == "running" and task["worker_pid"] == live_pid
    assert task["current_run_id"] == run["id"], (dict(task), dict(run))
    assert run["worker_pid"] == live_pid, dict(run)


# ----------------------------------------------------------- bucket separation


def test_claim_lost_is_its_own_bucket(isolated_kanban_home, monkeypatch, capsys):
    """A row another dispatcher claimed first is neither stuck nor spawned."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})

    _fresh_board(kb)
    task_id = _ready_card(kb, "raced")
    # Lose the claim CAS exactly as a gateway tick would.
    monkeypatch.setattr(kbd._kb, "claim_task", lambda *a, **k: None)

    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn)

    assert res.spawned == []
    assert res.claim_lost == [task_id]
    buckets = res.bucket_counts()
    # The four original buckets keep their exact meaning; the three added for a
    # failed/released spawn stay zero on a pure claim race (#SHA-5726 AR).
    assert {k: buckets[k] for k in ("spawned", "already_claimed", "no_capacity", "not_ready")} == {
        "spawned": 0,
        "already_claimed": 1,
        "no_capacity": 0,
        "not_ready": 0,
    }
    assert not any(buckets[k] for k in ("spawn_failed", "spawn_failed_blocked", "rate_limited"))

    # And the CLI surfaces it in words, not as a bare zero.
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: res)
    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out
    assert "Already claimed: 1" in out, out
    assert "claimed by another dispatcher first" in out, out


# ------------------------------------------- a spawn that fails is not "empty"


class _PythonOnlyFailure(Exception):
    """Ordinary spawn failure: the card is released and waits for a retry."""


def test_a_raising_spawn_is_named_not_reported_as_an_empty_board(
    isolated_kanban_home, monkeypatch, capsys
):
    """AR finding 1, the exact lie: spawn raises, card goes back to ready, and
    the CLI said "no ready or review rows on this board" while it sat there."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})
    monkeypatch.setattr(kbd, "derive_default_max_in_progress", lambda sample=None: None)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda sample=None: "unknown")

    _fresh_board(kb)
    task_id = _ready_card(kb, "spawn-raises")

    def _boom(*args, **kwargs):
        raise _PythonOnlyFailure("wake path exploded")

    monkeypatch.setattr(kbd, "_default_spawn", _boom)
    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out

    # The bucket is printed and the card is named.
    assert "Spawned:      0" in out, out
    assert "Spawn failed: 1" in out, out
    assert f"Spawn failed (claim released, card waits): {task_id}" in out, out
    # ...and the reason is the failure, never an empty board.
    reason = out.split("Nothing started this pass:")[1]
    assert "spawn raised" in reason, out
    assert "no ready or review rows" not in out, out
    # The claim was released, so the card really is waitable again.
    with kbc.connect_closing() as conn:
        task = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    assert task["status"] == "ready", dict(task)


def test_infrastructure_spawn_refusal_is_its_own_line(isolated_kanban_home, monkeypatch, capsys):
    """A host that cannot place a worker must say so: no retry was spent."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    from hermes_cli.kanban_worker_preflight import ProfileConfigUnavailable

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})
    monkeypatch.setattr(kbd, "derive_default_max_in_progress", lambda sample=None: None)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda sample=None: "unknown")

    _fresh_board(kb)
    task_id = _ready_card(kb, "host-cannot-place")

    def _refuse(*args, **kwargs):
        raise ProfileConfigUnavailable("config backend down")

    monkeypatch.setattr(kbd, "_default_spawn", _refuse)
    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out

    assert "Spawn failed: 1" in out, out
    assert f"host refused the worker (no retry spent): {task_id}" in out, out
    assert "no ready or review rows" not in out, out


def test_rate_limited_is_not_reported_as_an_empty_board(isolated_kanban_home, monkeypatch, capsys):
    """AR finding 1b: a quota release printed the empty-board sentence."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})

    _fresh_board(kb)
    _ready_card(kb, "quota-wall")
    res = kbd.DispatchResult(rate_limited=["t_rate"])
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: res)

    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out

    assert res.bucket_counts()["rate_limited"] == 1
    assert "Rate-limited (released to ready, no failure counted): t_rate" in out, out
    reason = out.split("Nothing started this pass:")[1]
    assert "provider rate limit" in reason, out
    assert "no ready or review rows" not in out, out


def test_an_unexplained_zero_on_a_board_with_ready_work_says_so(
    isolated_kanban_home, monkeypatch, capsys
):
    """Belt and braces: if a future path drops a failure again, the CLI must not
    invent an empty board while a ready card is sitting on it."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})

    _fresh_board(kb)
    _ready_card(kb, "ready-but-nobody-bucketed")
    # Every bucket zero, exactly the shape a swallowed failure leaves behind.
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: kbd.DispatchResult())

    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out

    assert "no ready or review rows" not in out, out
    assert "still has ready/review rows" in out, out
    assert "do not re-dispatch" in out, out


# ------------------------------------------------ one cause must not swallow others


def test_claim_lost_says_every_candidate_only_when_that_is_true(
    isolated_kanban_home, monkeypatch, capsys
):
    """AR finding 2: 'every candidate was claimed' fired with not_ready=2."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})
    _fresh_board(kb)
    res = kbd.DispatchResult(
        claim_lost=["t_a"], skipped_unassigned=["t_b"], skipped_nonspawnable=["t_c"]
    )
    assert res.bucket_counts() == {
        "spawned": 0,
        "already_claimed": 1,
        "no_capacity": 0,
        "not_ready": 2,
        "spawn_failed": 0,
        "spawn_failed_blocked": 0,
        "rate_limited": 0,
    }
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: res)

    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out

    assert "every candidate was claimed" not in out, out
    reason = out.split("Nothing started this pass:")[1]
    # Both causes are named, each with its own count.
    assert "claimed=1" in reason, out
    assert "not ready=2" in reason, out


# ------------------------------------- AR round 3: circuit breaker must not relabel


def test_a_blocked_card_never_relabels_the_other_buckets(
    isolated_kanban_home, monkeypatch, capsys
):
    """AR finding 1 (High): a non-empty blocked list used to replace the label
    for every bucket, printing ``blocked=1, blocked=1`` for spawn_failed=1 and
    already_claimed=1. Each count must keep its own name."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})
    _fresh_board(kb)
    res = kbd.DispatchResult(
        spawn_failed=["t_fail"],
        spawn_failed_blocked=["t_fail"],
        spawn_failed_stuck=["t_fail"],
        claim_lost=["t_claimed"],
    )
    assert res.bucket_counts()["spawn_failed"] == 1
    assert res.bucket_counts()["already_claimed"] == 1
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: res)

    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out
    reason = out.split("Nothing started this pass:")[1]

    assert "raised=1" in reason, out
    assert "claimed=1" in reason, out
    assert "blocked=1" in reason, out
    assert "blocked=1, blocked=" not in reason, out

    # The same probe shape AR measured: spawn_failed=1 with not_ready=2.
    res2 = kbd.DispatchResult(
        spawn_failed=["t_fail"],
        spawn_failed_blocked=["t_fail"],
        spawn_failed_stuck=["t_fail"],
        skipped_unassigned=["t_b", "t_c"],
    )
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: res2)
    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out
    reason = out.split("Nothing started this pass:")[1]
    assert "not ready=2" in reason, out
    assert "raised=1" in reason, out
    assert "blocked=1, blocked=" not in reason, out


def test_a_blocked_card_is_never_told_to_wait_for_the_next_tick(
    isolated_kanban_home, monkeypatch, capsys
):
    """AR finding 2 (Medium): a circuit-breaker block skips the next tick, so
    the sentence must name the operator action instead of 'wait for the next
    tick'. A plain raised spawn keeps the wait-it-out sentence."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})
    _fresh_board(kb)

    blocked = kbd.DispatchResult(
        spawn_failed=["t_fail"],
        spawn_failed_blocked=["t_fail"],
        spawn_failed_stuck=["t_fail"],
    )
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: blocked)
    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out
    reason = out.split("Nothing started this pass:")[1]
    assert "wait for the next dispatcher tick" not in reason, out
    assert "operator must raise the retry budget" in reason, out
    assert "will not respawn on the next tick" in out, out

    # A counter-tripped block that is NOT sticky still needs an operator, but
    # must not claim the block is permanent.
    counter = kbd.DispatchResult(spawn_failed=["t_fail"], spawn_failed_blocked=["t_fail"])
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: counter)
    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out
    reason = out.split("Nothing started this pass:")[1]
    assert "wait for the next dispatcher tick" not in reason, out
    assert "operator must raise the retry budget" in reason, out
    assert "sticky" not in reason, out

    # Nothing blocked: the released claim really does wait for the next tick.
    raised = kbd.DispatchResult(spawn_failed=["t_fail"])
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: raised)
    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out
    reason = out.split("Nothing started this pass:")[1]
    assert "wait for the next dispatcher tick" in reason, out
    assert "operator must raise the retry budget" not in reason, out


def test_no_capacity_is_named_beside_a_failed_spawn(
    isolated_kanban_home, monkeypatch, capsys
):
    """AR finding 3 (Low): with a failed spawn plus waiting rows the summary
    sentence omitted capacity entirely."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})
    _fresh_board(kb)
    res = kbd.DispatchResult(
        spawn_failed=["t_fail"], capacity_deferred=["t_wait1", "t_wait2"]
    )
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: res)

    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out
    reason = out.split("Nothing started this pass:")[1]
    assert "out of capacity=2" in reason, out
    assert "raised=1" in reason, out
    # The bucket line above still carries the same number.
    assert "No capacity:  2" in out, out


def test_a_real_spawn_failure_at_the_limit_names_the_operator(
    isolated_kanban_home, monkeypatch, capsys
):
    """End-to-end on the real dispatch path (not a hand-built result): a spawn
    that keeps raising past max_retries blocks the card, and the CLI must not
    tell the operator to wait for the next tick."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"kanban": {}})
    monkeypatch.setattr(kbd, "derive_default_max_in_progress", lambda sample=None: None)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda sample=None: "unknown")

    _fresh_board(kb)
    task_id = _ready_card(kb, "always-raises")

    def _boom(*args, **kwargs):
        raise _PythonOnlyFailure("wake path exploded")

    monkeypatch.setattr(kbd, "_default_spawn", _boom)

    # failure_limit=1: the first failed spawn trips the breaker.
    kb_cli._cmd_dispatch(_dispatch_args(failure_limit=1))
    out = capsys.readouterr().out
    assert "Spawn failed: 1" in out, out
    reason = out.split("Nothing started this pass:")[1]
    assert "operator must raise the retry budget" in reason, out
    assert "wait for the next dispatcher tick" not in reason, out

    from hermes_cli import kanban_db_connect as kbc

    with kbc.connect_closing() as conn:
        row = conn.execute(
            "SELECT status, consecutive_failures FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
    assert row["status"] == "blocked", dict(row)
    assert int(row["consecutive_failures"]) >= 1, dict(row)
