"""A concurrency cap that is full must say so — not return a silent no-op.

``_tick_spawn_budget`` returned ``(False, None)`` with zero metadata when
``max_spawn`` / ``max_in_progress`` was full, so the tick looked identical to
a dispatcher with a broken profile: health telemetry fired "dispatcher stuck"
with no reason attached. These tests pin the reason onto the result.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_spawn(*args, **kwargs):
    return 12345


def _make_running(conn, count: int) -> None:
    """Put *count* tasks into 'running' state, deterministically.

    Direct SQL, not ``claim_task``: the only thing the cap counts is the ROW
    STATE ``status='running'``; a claimed row's extra bookkeeping varies and
    the reclaim phase could requeue it before the cap is evaluated. The
    dispatch calls below pass ``reconcile_orphans=False`` and
    ``stale_timeout_seconds=0`` so nothing requeues these rows first.
    """
    for i in range(count):
        tid = kb.create_task(conn, title=f"busy-{i}", assignee="alice")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='running', claim_lock='probe-worker' "
                "WHERE id = ?",
                (tid,),
            )


def _running_count(conn) -> int:
    return int(
        conn.execute("SELECT COUNT(*) FROM tasks WHERE status='running'").fetchone()[0]
    )


def test_max_spawn_full_reports_slot_wait(kanban_home, all_assignees_spawnable):
    """max_spawn (per-board) full -> slot_wait names the cap and the count."""
    with kbc.connect_closing() as conn:
        _make_running(conn, 2)
        kb.create_task(conn, title="wants-in", assignee="alice")
        assert _running_count(conn) == 2
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=True, max_spawn=2,
            reconcile_orphans=False, stale_timeout_seconds=0,
        )
    assert res.spawned == []
    assert res.slot_wait == "max_spawn:2/running:2"


def test_max_in_progress_full_reports_slot_wait(kanban_home, all_assignees_spawnable):
    """max_in_progress (host-wide) full -> slot_wait names the cap."""
    with kbc.connect_closing() as conn:
        _make_running(conn, 3)
        kb.create_task(conn, title="wants-in", assignee="alice")
        assert _running_count(conn) == 3
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=True, max_in_progress=3,
            reconcile_orphans=False, stale_timeout_seconds=0,
        )
    assert res.spawned == []
    assert res.slot_wait == "max_in_progress:3/running:3"


def test_cap_not_full_leaves_slot_wait_none(kanban_home, all_assignees_spawnable):
    """Headroom under the cap -> slot_wait stays None (no false signal)."""
    with kbc.connect_closing() as conn:
        _make_running(conn, 1)
        kb.create_task(conn, title="wants-in", assignee="alice")
        assert _running_count(conn) == 1
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=True, max_spawn=2,
            reconcile_orphans=False, stale_timeout_seconds=0,
        )
    assert len(res.spawned) == 1
    assert res.slot_wait is None


# ---------------------------------------------------------------------------
# describe_suppression() renders the wait; is_slot_wait_only() classifies it
# ---------------------------------------------------------------------------


def test_describe_suppression_names_waiting_for_slot():
    """The stuck-warning suffix must name the cap, not stay empty."""
    res = kbd.DispatchResult(slot_wait="max_in_progress:3/running:3")
    assert kbd.describe_suppression([res]) == "waiting_for_slot=max_in_progress:3/running:3"


def test_describe_suppression_dedupes_and_sorts_slot_waits():
    """Several boards waiting -> one waiting_for_slot= entry, deduped."""
    results = [
        kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"),
        kbd.DispatchResult(slot_wait="max_spawn:2/running:2"),
        kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"),
    ]
    out = kbd.describe_suppression(results)
    assert out == "waiting_for_slot=max_in_progress:3/running:3,max_spawn:2/running:2"


def test_describe_suppression_keeps_other_reasons():
    """Slot waiting does not swallow the other suppression reasons."""
    res = kbd.DispatchResult(
        respawn_guarded=[("t1", "active_pr")],
        rate_limited=["t2"],
        slot_wait="max_in_progress:3/running:3",
    )
    out = kbd.describe_suppression([res])
    assert "active_pr=1" in out
    assert "rate_limited=1" in out
    assert "waiting_for_slot=max_in_progress:3/running:3" in out


def test_is_slot_wait_only_true_for_capped_tick():
    assert kbd.is_slot_wait_only([kbd.DispatchResult(slot_wait="max_in_progress:3/running:3")]) is True


def test_is_slot_wait_only_false_when_something_spawned():
    res = kbd.DispatchResult(
        slot_wait="max_in_progress:3/running:3",
        spawned=[("t1", "alice", "/tmp/ws")],
    )
    assert kbd.is_slot_wait_only([res]) is False


def test_is_slot_wait_only_false_for_other_holds():
    """A respawn-guarded board is a real problem, not a slot wait."""
    assert kbd.is_slot_wait_only([kbd.DispatchResult(respawn_guarded=[("t1", "blocker_auth")])]) is False


def test_is_slot_wait_only_false_for_empty_results():
    """No results at all must not claim 'waiting for a slot'."""
    assert kbd.is_slot_wait_only([]) is False
    assert kbd.is_slot_wait_only([None]) is False


def test_is_slot_wait_only_ignores_idle_boards():
    """A board with nothing to do does NOT break the slot-wait verdict."""
    results = [
        kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"),
        kbd.DispatchResult(),  # idle board: no slot_wait, nothing held
    ]
    assert kbd.is_slot_wait_only(results) is True


def test_is_slot_wait_only_mixed_boards():
    """One board waiting for a slot does NOT excuse another board's fault."""
    results = [
        kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"),
        kbd.DispatchResult(respawn_guarded=[("t2", "blocker_auth")]),
    ]
    assert kbd.is_slot_wait_only(results) is False


# ---------------------------------------------------------------------------
# Same result carries BOTH slot_wait and a real fault flag: the reclaim phase
# runs before the cap is evaluated, so one DispatchResult can hold both.
# A real fault must never be downgraded to "waiting for a slot".
# ---------------------------------------------------------------------------

_FAULT_CASES = [
    ("respawn_guarded", {"respawn_guarded": [("t1", "active_pr")]}),
    ("rate_limited", {"rate_limited": ["t1"]}),
    ("skipped_locked", {"skipped_locked": True}),
    ("skipped_unassigned", {"skipped_unassigned": ["t1"]}),
    ("crashed", {"crashed": ["t1"]}),
    ("auto_blocked", {"auto_blocked": ["t1"]}),
    ("stale", {"stale": ["t1"]}),
    ("timed_out", {"timed_out": ["t1"]}),
    ("reconciled_orphans", {"reconciled_orphans": ["t1"]}),
]


def test_fault_cases_match_the_module_flag_tuple():
    """The cases above and ``kbd._REAL_FAULT_FLAGS`` must name the same flags."""
    assert {name for name, _ in _FAULT_CASES} == set(kbd._REAL_FAULT_FLAGS)


@pytest.mark.parametrize("flag,_kwargs", _FAULT_CASES)
def test_is_slot_wait_only_false_for_fault_on_same_result(flag, _kwargs):
    """slot_wait + a real fault flag on ONE result => still a fault (False)."""
    res = kbd.DispatchResult(slot_wait="max_in_progress:3/running:3", **_kwargs)
    assert kbd.is_slot_wait_only([res]) is False


def test_is_slot_wait_only_ignores_nonspawnable_on_same_result():
    """skipped_nonspawnable is the control-plane steady state, not a fault."""
    res = kbd.DispatchResult(
        slot_wait="max_in_progress:3/running:3",
        skipped_nonspawnable=["t1"],
    )
    assert kbd.is_slot_wait_only([res]) is True


def test_is_slot_wait_only_false_for_reconciled_orphans():
    """A requeued orphan is a real bookkeeping fault, not a pure slot wait.

    Without this, a board whose orphans keep requeuing itself could report a
    slot wait indefinitely and never be flagged by the health window.
    """
    res = kbd.DispatchResult(
        slot_wait="max_in_progress:3/running:3",
        reconciled_orphans=["t1"],
    )
    assert kbd.is_slot_wait_only([res]) is False


def test_describe_suppression_counts_reconciled_orphans():
    """The warning must name the orphan reason, not just say nothing spawned."""
    res = kbd.DispatchResult(slot_wait="max_in_progress:3/running:3", reconciled_orphans=["t1", "t2"])
    line = kbd.describe_suppression([res])
    assert "reconciled_orphans=2" in line
    assert "waiting_for_slot=max_in_progress:3/running:3" in line


def test_reaped_ghost_on_a_full_cap_tick_is_never_slot_wait_only():
    """The production interleaving: a ghost is reaped on the tick the cap is full.

    ``reconcile_orphaned_running`` runs before the spawn budget is evaluated, so
    one ``DispatchResult`` can carry both ``reconciled_orphans`` and
    ``slot_wait``. Such a tick must stay on the fault path — the fault flag
    wins, and the board is never reported as merely waiting. The warning fires
    (rather than being suppressed) and the reason names both conditions.
    """
    res = kbd.DispatchResult(
        slot_wait="max_in_progress:3/running:3",
        reconciled_orphans=["ghost-1"],
    )
    assert kbd.is_slot_wait_only([res]) is False
    line = kbd.describe_suppression([res])
    assert "reconciled_orphans=1" in line
    assert "waiting_for_slot=" in line


def test_real_fault_flags_all_exist_on_dispatch_result():
    """``_REAL_FAULT_FLAGS`` is data, so nothing type-checks it.

    A typo (or a renamed field) would silently stop disqualifying the tick and
    absorb a real fault into the wait bucket. Pin the contract.
    """
    res = kbd.DispatchResult()
    missing = [f for f in kbd._REAL_FAULT_FLAGS if not hasattr(res, f)]
    assert not missing, f"_REAL_FAULT_FLAGS names fields DispatchResult lacks: {missing}"


# Fields that legitimately do NOT disqualify a slot wait. Anything on
# ``DispatchResult`` must appear either here or in
# ``kbd._REAL_FAULT_FLAGS`` — see the partition test below.
#
# Why these do not disqualify:
#   * ``skipped_nonspawnable`` / ``skipped_per_profile_capped``,
#     ``reclaimed`` / ``promoted`` / ``reaped_terminal_workers`` are filled
#     before the cap checks, so they really can share a result with
#     ``slot_wait``. None of them is a failure: the first is the documented
#     control-plane steady state, the second a per-profile cap ("busy, not
#     broken" — see kanban.max_in_progress_per_profile), and the rest are
#     normal maintenance and progress.
#   * ``memory_pressure`` is evaluated after both cap branches, each of which
#     returns immediately, so it cannot share a result with ``slot_wait``.
#   * ``spawned`` is only non-empty when the tick did spawn, in which case
#     ``is_slot_wait_only`` already returned False before looking at
#     ``slot_wait``.
_NOT_A_FAULT = {
    "reclaimed",
    "promoted",
    "reaped_terminal_workers",
    "spawned",
    "auto_assigned_default",
    "skipped_nonspawnable",
    "skipped_per_profile_capped",
    "memory_pressure",
    "slot_wait",
}


def test_every_dispatch_result_field_is_classified():
    """A new ``DispatchResult`` field must be classified, not silently absorbed.

    ``is_slot_wait_only`` classifies by absence-of-fault, so a fault field that
    is added to ``DispatchResult`` but forgotten in ``_REAL_FAULT_FLAGS`` would
    be quietly treated as a pure slot wait. This partition makes that omission
    a test failure instead of a production blind spot.
    """
    all_fields = {f.name for f in dataclasses.fields(kbd.DispatchResult)}
    unclassified = all_fields - set(kbd._REAL_FAULT_FLAGS) - _NOT_A_FAULT
    assert not unclassified, (
        "DispatchResult fields not classified as fault or non-fault: "
        f"{sorted(unclassified)}. Add each to kbd._REAL_FAULT_FLAGS (if it must "
        "disqualify a slot wait) or to _NOT_A_FAULT in this test."
    )
    # The whitelist must not rot either: a renamed or removed field would
    # otherwise sit here forever looking meaningful.
    stale = _NOT_A_FAULT - all_fields
    assert not stale, f"_NOT_A_FAULT names fields DispatchResult lacks: {sorted(stale)}"


# ---------------------------------------------------------------------------
# CLI surface: --dry-run --json must show the reason
# ---------------------------------------------------------------------------


def test_cli_json_exposes_slot_wait(monkeypatch, capsys):
    """`hermes kanban dispatch --json` must surface the cap reason."""
    import argparse
    import contextlib
    import json as _json

    from hermes_cli import kanban_ops

    res = kbd.DispatchResult(slot_wait="max_in_progress:3/running:3")
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kwargs: res)
    monkeypatch.setattr(
        kbc, "connect_closing", lambda *a, **k: contextlib.nullcontext(None)
    )
    args = argparse.Namespace(dry_run=True, json=True, max=None, failure_limit=None)
    assert kanban_ops._cmd_dispatch(args) == 0
    payload = _json.loads(capsys.readouterr().out)
    assert payload["slot_wait"] == "max_in_progress:3/running:3"


def test_cli_text_output_mentions_slot_wait(monkeypatch, capsys):
    """The human-readable output must say the tick waited for a slot."""
    import argparse
    import contextlib

    from hermes_cli import kanban_ops

    res = kbd.DispatchResult(slot_wait="max_in_progress:3/running:3")
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kwargs: res)
    monkeypatch.setattr(
        kbc, "connect_closing", lambda *a, **k: contextlib.nullcontext(None)
    )
    args = argparse.Namespace(dry_run=True, json=False, max=None, failure_limit=None)
    assert kanban_ops._cmd_dispatch(args) == 0
    out = capsys.readouterr().out
    assert "Waiting for a concurrency slot" in out
    assert "max_in_progress:3/running:3" in out


def test_daemon_logs_waiting_for_a_slot(monkeypatch, capsys):
    """The standalone daemon must say it is waiting for a slot, not stay silent."""
    import argparse
    import contextlib

    from hermes_cli import kanban_ops

    res = kbd.DispatchResult(slot_wait="max_in_progress:3/running:3")
    monkeypatch.setattr(kb, "init_db", lambda *a, **k: None)
    monkeypatch.setattr(
        kbc, "connect_closing", lambda *a, **k: contextlib.nullcontext(None)
    )
    monkeypatch.setattr(kbd, "has_spawnable_ready", lambda conn: True)

    def _run_daemon(*, interval, max_spawn, failure_limit, on_tick):
        on_tick(res)

    monkeypatch.setattr(kbd, "run_daemon", _run_daemon)
    args = argparse.Namespace(
        force=True, interval=5.0, pidfile=None, max=None, failure_limit=None, verbose=False,
    )

    assert kanban_ops._cmd_daemon(args) == 0
    err = capsys.readouterr().err
    assert "waiting for a free slot" in err
    assert "max_in_progress:3/running:3" in err
