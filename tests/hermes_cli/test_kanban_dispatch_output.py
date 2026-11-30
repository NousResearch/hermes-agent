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
    assert res.bucket_counts() == {
        "spawned": 0,
        "already_claimed": 1,
        "no_capacity": 0,
        "not_ready": 0,
    }

    # And the CLI surfaces it in words, not as a bare zero.
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: res)
    kb_cli._cmd_dispatch(_dispatch_args())
    out = capsys.readouterr().out
    assert "Already claimed: 1" in out, out
    assert "claimed by another dispatcher first" in out, out
