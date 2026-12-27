"""Cross-board global-priority dispatch (``kanban.dispatch_strategy``).

Covers the design's acceptance matrix (§5): card-level selection beats board
enumeration order, the shared budget is spent on the top cards only, and
every per-board tick guarantee (reclaim, promotion, caps, review reservation,
hooks, locks) survives the aggregation. ``spawn_fn`` is mocked throughout —
no model calls.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sqlite3
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_global_dispatch as kgd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


def _spawn(spawns):
    def fake_spawn(task, workspace, board=None):
        spawns.append((task.id, board))
        return 424242
    return fake_spawn


def _ready(conn, title, assignee="alice", priority=0, created_at=None):
    tid = kb.create_task(conn, title=title, assignee=assignee, priority=priority)
    if created_at is not None:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET created_at = ? WHERE id = ?", (created_at, tid))
    return tid


def _review(conn, title, assignee="reviewer"):
    tid = _ready(conn, title, assignee)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (tid,))
    return tid


def _status(conn, task_id):
    return conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()["status"]


# ---------------------------------------------------------------------------
# Matrix 1-3: global selection order (the core requirement)
# ---------------------------------------------------------------------------


def test_high_priority_on_second_board_beats_lower_on_first(kanban_home, all_assignees_spawnable):
    """P10 on board B spawns over P4 on board A (budget 1) even though A
    enumerates first — board order no longer decides the shared budget."""
    kb.create_board("second")
    with kbc.connect() as conn:
        _ready(conn, "p4-low", priority=4)
    with kbc.connect(board="second") as conn:
        high = _ready(conn, "p10-high", priority=10)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    assert spawns == [(high, "second")]
    assert [s[0] for s in res.spawned] == [high]


def test_equal_priority_oldest_first_across_boards(kanban_home, all_assignees_spawnable):
    """Equal priorities: created_at ASC decides (oldest first)."""
    kb.create_board("second")
    with kbc.connect() as conn:
        older = _ready(conn, "older", priority=5, created_at=1000)
    with kbc.connect(board="second") as conn:
        _ready(conn, "newer", priority=5, created_at=2000)
    spawns: list = []
    kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    assert spawns == [(older, "default")]


def test_tie_break_slug_asc_then_id_asc(kanban_home, all_assignees_spawnable):
    """Equal priority AND created_at: deterministic (slug ASC, then id ASC)."""
    kb.create_board("aaa-board")
    with kbc.connect(board="aaa-board") as conn:
        aaa = _ready(conn, "aaa-card", priority=5, created_at=1000)
    with kbc.connect() as conn:
        default = _ready(conn, "default-card", priority=5, created_at=1000)
    spawns: list = []
    kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    # 'aaa-board' < 'default' → the aaa-board card wins the single slot.
    assert spawns == [(aaa, "aaa-board")]
    assert default != aaa


def test_same_board_budget_two_takes_top_two(kanban_home, all_assignees_spawnable):
    """One board, budget 2, three ready cards: the top two spawn, in order."""
    with kbc.connect() as conn:
        p5 = _ready(conn, "p5", priority=5, created_at=100)
        p3 = _ready(conn, "p3", priority=3, created_at=200)
        _ready(conn, "p1", priority=1, created_at=300)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert [s[0] for s in res.spawned] == [p5, p3]


# ---------------------------------------------------------------------------
# Matrix 4-5, 20: budget, reclaim/promotion, freed slot
# ---------------------------------------------------------------------------


def test_saturated_budget_zero_spawns_but_reclaim_runs(kanban_home, all_assignees_spawnable):
    """Running == max_in_progress: no spawns, yet the reclaim phase still
    promotes dependency-ready cards (promotion precedes collection)."""
    with kbc.connect() as conn:
        busy = _ready(conn, "busy", priority=9)
        assert kb.claim_task(conn, busy) is not None  # running, fresh heartbeat
        parent = _ready(conn, "parent")
        child = kb.create_task(conn, title="child", parents=[parent], assignee="alice")
        conn.execute("UPDATE tasks SET status='done' WHERE id=?", (parent,))
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    assert spawns == []
    assert res.promoted == 1
    with kbc.connect() as conn:
        assert _status(conn, child) == "ready"  # promoted, not spawned


def test_freed_slot_fills_on_next_sweep(kanban_home, all_assignees_spawnable):
    """A saturated sweep spawns nothing; completing the worker frees the slot
    and the next sweep spends it on the global top candidate."""
    with kbc.connect() as conn:
        busy = _ready(conn, "busy")
        assert kb.claim_task(conn, busy) is not None
        queued = _ready(conn, "queued", priority=7)
    spawns: list = []
    first = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    assert first.spawned == []
    assert kb.complete_task(conn, busy, summary="done")
    second = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    assert [s[0] for s in second.spawned] == [queued]


def test_stale_reclaim_releases_and_refills(kanban_home, all_assignees_spawnable):
    """Stale detection is unchanged: the heart-beat-stale running card is
    detected in the reclaim phase and immediately competes for the budget."""
    with kbc.connect() as conn:
        stuck = _ready(conn, "stuck", priority=5)
        assert kb.claim_task(conn, stuck) is not None
        with kb.write_txn(conn):
            # Age BOTH clocks: the run's started_at (elapsed gate) and the
            # heartbeat (gap gate). A just-claimed card is never stale.
            conn.execute(
                "UPDATE tasks SET last_heartbeat_at = 1, started_at = 1 WHERE id = ?", (stuck,),
            )
            conn.execute("UPDATE task_runs SET started_at = 1 WHERE task_id = ?", (stuck,))
    spawns: list = []
    res = kgd.dispatch_all_once(
        spawn_fn=_spawn(spawns), max_in_progress=1, stale_timeout_seconds=1,
    )
    assert stuck in res.stale
    assert stuck in [s[0] for s in res.spawned]


def test_promoted_card_eligible_in_the_same_sweep(kanban_home, all_assignees_spawnable):
    """todo→ready dependency promotion (reclaim phase) makes the promoted card
    eligible for the SAME sweep's global selection."""
    with kbc.connect() as conn:
        parent = _ready(conn, "parent")
        assert kb.claim_task(conn, parent) is not None
        child = kb.create_task(conn, title="child", parents=[parent], assignee="alice", priority=6)
        kb.complete_task(conn, parent, summary="done")
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert [s[0] for s in res.spawned] == [child]


# ---------------------------------------------------------------------------
# Matrix 6: ineligible high-priority cards are skipped, slot not wasted
# ---------------------------------------------------------------------------


def test_unassigned_high_priority_skipped_without_default(kanban_home, all_assignees_spawnable):
    with kbc.connect() as conn:
        unassigned = _ready(conn, "needs-routing", priority=10, assignee=None)
        assigned = _ready(conn, "assigned", assignee="alice", priority=4)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    assert [s[0] for s in res.spawned] == [assigned]
    assert res.skipped_unassigned == [unassigned]


def test_missing_profile_high_priority_skipped(kanban_home, monkeypatch):
    """Only 'alice' is a real profile; a higher-priority card assigned to a
    terminal lane is non-spawnable and the next eligible card spawns."""
    import hermes_cli.profiles as profmod
    monkeypatch.setattr(profmod, "profile_exists", lambda name: name == "alice")
    with kbc.connect() as conn:
        foreign = _ready(conn, "foreign-lane", assignee="orion-cc", priority=10)
        local = _ready(conn, "local", assignee="alice", priority=4)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    assert [s[0] for s in res.spawned] == [local]
    assert res.skipped_nonspawnable == [foreign]


def test_claimed_card_not_double_spawned(kanban_home, all_assignees_spawnable):
    """A card claimed outside the sweep (claim_lock set) is filtered out; the
    atomic claim in ``_dispatch_lane_task`` guards the race."""
    with kbc.connect() as conn:
        claimed = _ready(conn, "claimed", priority=10)
        assert kb.claim_task(conn, claimed) is not None
        rival = _ready(conn, "rival", priority=9)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert [s[0] for s in res.spawned] == [rival]


# ---------------------------------------------------------------------------
# Matrix 7-8: review reservation (global starvation guard)
# ---------------------------------------------------------------------------


def test_global_review_reservation_caps_ready_lane(monkeypatch, kanban_home, all_assignees_spawnable):
    """Spawnable review exists → exactly one global reservation slot: the
    ready lane fills to budget-1 in priority order, review takes the rest."""
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )
    kb.create_board("second")
    with kbc.connect() as conn:
        r1 = _ready(conn, "ready-1", priority=9)
        r2 = _ready(conn, "ready-2", priority=8)
    with kbc.connect(board="second") as conn:
        rv = _review(conn, "review-card", assignee="reviewer")
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    spawned = [s[0] for s in res.spawned]
    assert r2 not in spawned  # ready lane capped at budget-1
    assert r1 in spawned and rv in spawned
    assert len(spawned) == 2


def test_shared_budget_caps_ready_plus_review_spawns(monkeypatch, kanban_home, all_assignees_spawnable):
    """B1 regression: the review lane spends the SAME host budget as the
    ready lane — never a second full budget on top of it.

    Regression repro: 3 ready (p9/p8/p7) + 2 spawnable review at
    ``max_in_progress=2``. Legacy semantics: total <= 2 (ready <= B-1 = 1,
    review <= B - ready_used = 1). The pre-fix ``_run_sweep`` passed the FULL
    budget to the review ``_consume`` with its own counter, running 3 workers
    per sweep — the single-review test above cannot see that.
    """
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )
    kb.create_board("second")
    with kbc.connect() as conn:
        r1 = _ready(conn, "ready-1", priority=9)
        r2 = _ready(conn, "ready-2", priority=8)
        _ready(conn, "ready-3", priority=7)
    with kbc.connect(board="second") as conn:
        v1 = _review(conn, "review-1", assignee="reviewer")
        v2 = _review(conn, "review-2", assignee="reviewer")
        # Distinct created_at pins the review tie-break (random ids would
        # otherwise coin-flip which review card leads the lane).
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET created_at = 1000 WHERE id = ?", (v1,))
            conn.execute("UPDATE tasks SET created_at = 2000 WHERE id = ?", (v2,))
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    spawned = [s[0] for s in res.spawned]
    assert len(spawned) <= 2  # one shared budget, not ready_budget + budget
    assert r1 in spawned and v1 in spawned  # top of each lane in priority order
    assert r2 not in spawned and v2 not in spawned


def test_review_dispatch_disabled_skips_review_lane(monkeypatch, kanban_home, all_assignees_spawnable):
    """``review_dispatch: false``: review rows are not collected, so the ready
    lane keeps the FULL budget (no reservation)."""
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda *a, **k: {"kanban": {"review_dispatch": False}},
    )
    with kbc.connect() as conn:
        r1 = _ready(conn, "ready-1", priority=9)
        r2 = _ready(conn, "ready-2", priority=8)
        _review(conn, "review-card", assignee="reviewer")
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert [s[0] for s in res.spawned] == [r1, r2]


# ---------------------------------------------------------------------------
# Matrix 9-10: archived and empty boards
# ---------------------------------------------------------------------------


def test_archived_board_excluded(kanban_home, all_assignees_spawnable):
    kb.create_board("ghost")
    with kbc.connect(board="ghost") as conn:
        _ready(conn, "ghost-card", priority=10)
    kb.remove_board("ghost", archive=True)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    assert res.spawned == []


def test_empty_board_no_crash(kanban_home, all_assignees_spawnable):
    kb.create_board("empty")
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert res.spawned == []


# ---------------------------------------------------------------------------
# Matrix 12-14: non-preemption, per-profile cap aggregation, max_spawn
# ---------------------------------------------------------------------------


def test_running_tasks_not_preempted(kanban_home, all_assignees_spawnable):
    with kbc.connect() as conn:
        busy = _ready(conn, "busy", priority=1)
        assert kb.claim_task(conn, busy) is not None
        fresh = _ready(conn, "fresh", priority=10)
    spawns: list = []
    kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert [s[0] for s in spawns] == [fresh]
    with kbc.connect() as conn:
        assert _status(conn, busy) == "running"


def test_per_profile_cap_aggregated_across_boards(kanban_home, all_assignees_spawnable):
    """The per-profile cap counts running workers on EVERY board: a reviewer
    already busy on board A caps that profile's cards on board B too."""
    kb.create_board("second")
    with kbc.connect() as conn:
        busy = _ready(conn, "busy", assignee="reviewer")
        assert kb.claim_task(conn, busy) is not None
        capped = _review(conn, "review-capped", assignee="reviewer")
    with kbc.connect(board="second") as conn:
        other = _ready(conn, "other-board-card", assignee="reviewer", priority=9)
    spawns: list = []
    res = kgd.dispatch_all_once(
        spawn_fn=_spawn(spawns), max_in_progress=3, max_in_progress_per_profile=1,
    )
    capped_ids = {t for t, _a, _n in res.skipped_per_profile_capped}
    # BOTH the same-board review card and the other-board card are capped:
    # the profile's running worker on board A aggregates across boards.
    assert capped in capped_ids
    assert other in capped_ids
    assert len(capped_ids) == 2
    assert spawns == []


def test_max_spawn_per_board_within_global_budget(kanban_home, all_assignees_spawnable):
    """Per-board ``max_spawn`` keeps its semantics inside the global budget:
    a saturated board contributes no headroom; the other board still spawns."""
    kb.create_board("second")
    with kbc.connect() as conn:
        busy = _ready(conn, "busy", priority=10)
        assert kb.claim_task(conn, busy) is not None  # default board at max_spawn
        a_card = _ready(conn, "a-card", priority=9)
    with kbc.connect(board="second") as conn:
        b_card = _ready(conn, "b-card", priority=8)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_spawn=1, max_in_progress=5)
    spawned = [s[0] for s in res.spawned]
    assert spawned == [b_card]
    assert a_card not in spawned  # board at max_spawn headroom


# ---------------------------------------------------------------------------
# Matrix 15-16: memory pressure, dry run
# ---------------------------------------------------------------------------


def test_memory_pressure_restricts_globally(kanban_home, all_assignees_spawnable, monkeypatch):
    with kbc.connect() as conn:
        _ready(conn, "a", priority=9)
        _ready(conn, "b", priority=8)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda sample=None: "critical")
    res = kgd.dispatch_all_once(spawn_fn=_spawn([]), max_in_progress=5)
    assert res.spawned == []
    assert res.memory_pressure == "critical"
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda sample=None: "elevated")
    res2 = kgd.dispatch_all_once(spawn_fn=_spawn([]), max_in_progress=5)
    assert len(res2.spawned) == 1
    assert res2.memory_pressure == "elevated"


def test_dry_run_reports_global_order_without_writes(kanban_home, all_assignees_spawnable):
    kb.create_board("second")
    with kbc.connect() as conn:
        _ready(conn, "lo", priority=4)
    with kbc.connect(board="second") as conn:
        hi = _ready(conn, "hi", priority=10)
    res = kgd.dispatch_all_once(dry_run=True, max_in_progress=1)
    assert [s[0] for s in res.spawned] == [hi]
    for slug in ("default", "second"):
        with kbc.connect(board=slug) as conn:
            rows = conn.execute("SELECT id, status FROM tasks").fetchall()
        assert all(r["status"] == "ready" for r in rows)


# ---------------------------------------------------------------------------
# Matrix 17: contended board lock
# ---------------------------------------------------------------------------


def test_contended_board_lock_skips_that_board(kanban_home, all_assignees_spawnable):
    """A manual dispatcher holding board A's lock: the sweep skips A
    (``skipped_locked``) and still sweeps board B."""
    kb.create_board("second")
    with kbc.connect() as conn:
        _ready(conn, "locked-card", priority=10)
    with kbc.connect(board="second") as conn:
        free_card = _ready(conn, "free-card", priority=1)
    db_default = kb.kanban_db_path(board="default")
    spawns: list = []
    with kbc._dispatch_tick_lock(db_default) as held:
        assert held
        res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert res.skipped_locked is True
    assert [s[0] for s in res.spawned] == [free_card]


# ---------------------------------------------------------------------------
# Matrix 19, 23, 24: strategy resolution, env pinning, default_assignee
# ---------------------------------------------------------------------------


def test_strategy_resolution_defaults_and_invalid(kanban_home, caplog):
    assert kgd.resolve_dispatch_strategy({}) == "board"
    assert kgd.resolve_dispatch_strategy({"dispatch_strategy": None}) == "board"
    assert kgd.resolve_dispatch_strategy({"dispatch_strategy": "global_priority"}) == "global_priority"
    assert kgd.resolve_dispatch_strategy({"dispatch_strategy": 42}) == "board"
    with caplog.at_level("WARNING"):
        assert kgd.resolve_dispatch_strategy({"dispatch_strategy": "nope"}) == "board"
    assert any("dispatch_strategy" in r.getMessage() for r in caplog.records)


def test_env_pin_dedupes_boards_to_one_sweep(kanban_home, all_assignees_spawnable, monkeypatch, tmp_path):
    """HERMES_KANBAN_DB pins every board to one file: the sweep must dedup by
    resolved path (one tick, not one per slug) and select globally. Tasks are
    created under the pin context, exactly as the machine flows write them."""
    pinned = tmp_path / "pinned.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(pinned))
    with kb.pin_first_board_resolution():
        kb.create_board("second")
        with kbc.connect() as conn:
            _ready(conn, "lo", priority=4)
        with kbc.connect(board="second") as conn:
            hi = _ready(conn, "hi", priority=10)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    assert [s[0] for s in res.spawned] == [hi]
    assert len(spawns) == 1


def test_default_assignee_participates_with_priority(kanban_home, all_assignees_spawnable):
    """``default_assignee`` is applied to the unassigned card, which then
    competes (and wins) on its own priority."""
    with kbc.connect() as conn:
        unassigned_hi = _ready(conn, "hi-unassigned", priority=10, assignee=None)
        _ready(conn, "lo-assigned", assignee="alice", priority=4)
    spawns: list = []
    res = kgd.dispatch_all_once(
        spawn_fn=_spawn(spawns), max_in_progress=1, default_assignee="alice",
    )
    assert [s[0] for s in res.spawned] == [unassigned_hi]
    assert res.auto_assigned_default == [unassigned_hi]


# ---------------------------------------------------------------------------
# Matrix 21: lifecycle hooks fire once for the aggregated result
# ---------------------------------------------------------------------------


def test_hooks_fire_once_for_aggregated_result(kanban_home, all_assignees_spawnable, monkeypatch):
    tick_calls: list = []
    spawned_calls: list = []
    monkeypatch.setattr(
        kb, "_fire_dispatch_tick_hook",
        lambda res, *, board=None, dry_run=False: tick_calls.append((res, board, dry_run)),
    )
    monkeypatch.setattr(
        kb, "_fire_worker_spawned_hook",
        lambda conn, task, ws, pid, *, board=None: spawned_calls.append(task.id),
    )
    kb.create_board("second")
    with kbc.connect() as conn:
        a = _ready(conn, "a", priority=9)
    with kbc.connect(board="second") as conn:
        b = _ready(conn, "b", priority=8)
    res = kgd.dispatch_all_once(spawn_fn=_spawn([]), max_in_progress=2)
    assert len(res.spawned) == 2
    assert tick_calls == [(res, None, False)]  # once, board=None, after locks
    assert sorted(spawned_calls) == sorted([a, b])


def test_sweep_is_sql_only_no_extra_model_calls(kanban_home, all_assignees_spawnable):
    """Matrix 22 guard: the only external effect is ``spawn_fn`` — one call per
    consumed budget slot, nothing else (no lifecycle/model surface touched)."""
    kb.create_board("second")
    with kbc.connect() as conn:
        _ready(conn, "a", priority=9)
    with kbc.connect(board="second") as conn:
        _ready(conn, "b", priority=8)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert len(spawns) == len(res.spawned) == 2


# ---------------------------------------------------------------------------
# Hardening findings F1-F4 (independent review of the published candidate).
# Each is RED on the pre-fix source and GREEN after; the shared ready/review
# budget (B1) and the legacy default stay untouched.
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_quarantine():
    """Isolate the module-level corrupt-board quarantine between tests."""
    reset = getattr(kgd, "reset_board_quarantine", None)
    if reset is not None:
        reset()
    yield
    if reset is not None:
        reset()


# --- F1: lock/cap admission — a contended board's occupancy still counts ----


def test_contended_board_running_counts_against_host_budget(
    kanban_home, all_assignees_spawnable, clean_quarantine,
):
    """F1 probe 1: a running worker on a lock-contended board counts against
    ``max_in_progress``. The sweep holds the budget the contended board's owner
    already spent, so the free board's card does NOT overrun the host cap."""
    kb.create_board("second")
    with kbc.connect() as conn:
        busy = _ready(conn, "busy", priority=9)
        assert kb.claim_task(conn, busy) is not None  # running on default
    with kbc.connect(board="second") as conn:
        _ready(conn, "second-ready", priority=5)  # eligible ready on second
    db_default = kb.kanban_db_path(board="default")
    spawns: list = []
    with kbc._dispatch_tick_lock(db_default) as held:
        assert held
        res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    assert res.skipped_locked is True
    # budget = max(1 - running(default)=1 - running(second)=0, 0) = 0 → none.
    assert spawns == []


def test_contended_board_profile_cap_counts_globally(
    kanban_home, all_assignees_spawnable, clean_quarantine,
):
    """F1 probe 2: the per-profile cap aggregates running workers across
    CONTENDED boards too — a reviewer already running on the locked board caps
    that profile's card on the free board."""
    kb.create_board("second")
    with kbc.connect() as conn:
        busy = _ready(conn, "busy", assignee="reviewer", priority=9)
        assert kb.claim_task(conn, busy) is not None  # reviewer running on default
    with kbc.connect(board="second") as conn:
        other = _ready(conn, "other", assignee="reviewer", priority=5)
    db_default = kb.kanban_db_path(board="default")
    spawns: list = []
    with kbc._dispatch_tick_lock(db_default) as held:
        assert held
        res = kgd.dispatch_all_once(
            spawn_fn=_spawn(spawns), max_in_progress=5, max_in_progress_per_profile=1,
        )
    assert res.skipped_locked is True
    assert spawns == []
    assert any(t == other for t, _a, _n in res.skipped_per_profile_capped)


def test_contended_board_without_running_still_spawns_free_board(
    kanban_home, all_assignees_spawnable, clean_quarantine,
):
    """F1 interop guard: counting a contended board's occupancy must NOT stall a
    free board when the contended board has nothing running (legacy behaviour
    of ``test_contended_board_lock_skips_that_board`` is preserved)."""
    kb.create_board("second")
    with kbc.connect() as conn:
        _ready(conn, "locked-card", priority=10)  # ready, NOT running
    with kbc.connect(board="second") as conn:
        free_card = _ready(conn, "free-card", priority=1)
    db_default = kb.kanban_db_path(board="default")
    spawns: list = []
    with kbc._dispatch_tick_lock(db_default) as held:
        assert held
        res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert res.skipped_locked is True
    assert [s[0] for s in res.spawned] == [free_card]


# --- F2: review reservation only when a review can actually consume it ------


def test_review_reservation_skipped_when_review_board_saturated(
    monkeypatch, kanban_home, all_assignees_spawnable, clean_quarantine,
):
    """F2: the reservation holds a slot ONLY when a review card can consume one.
    Review on a ``max_spawn``-saturated board cannot; the other board's ready
    card spends the shared budget instead (work-conserving)."""
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )
    kb.create_board("second")
    with kbc.connect() as conn:
        busy = _ready(conn, "busy", priority=9)
        assert kb.claim_task(conn, busy) is not None  # default running=1 → headroom 0
        _review(conn, "review-card", assignee="reviewer")  # review on saturated board
    with kbc.connect(board="second") as conn:
        rd = _ready(conn, "ready-card", priority=5)  # eligible ready on second
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_spawn=1, max_in_progress=2)
    # budget = 2 - 1 = 1; review not spendable → no reservation → ready spends it.
    assert [s[0] for s in res.spawned] == [rd]


def test_reserved_slot_returns_to_ready_when_review_spawn_fails(
    monkeypatch, kanban_home, all_assignees_spawnable, clean_quarantine,
):
    """F2 work conservation: review IS spendable (reservation held) but its
    spawn fails; the unused reserved slot returns to the ready lane."""
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )
    with kbc.connect() as conn:
        r1 = _ready(conn, "ready-1", priority=9)
        r2 = _ready(conn, "ready-2", priority=8)
        rv = _review(conn, "review-card", assignee="reviewer")

    def flaky_spawn(task, workspace, board=None):
        if task.id == rv:
            raise RuntimeError("spawn refused")
        return 424242

    res = kgd.dispatch_all_once(spawn_fn=flaky_spawn, max_in_progress=2)
    spawned = [s[0] for s in res.spawned]
    assert r1 in spawned  # ready lane spent its (budget-1) slot
    assert rv not in spawned  # review spawn failed
    assert r2 in spawned  # top-up returned the reserved slot to ready


def test_review_reservation_still_caps_ready_lane(monkeypatch, kanban_home, all_assignees_spawnable, clean_quarantine):
    """F2 non-regression: a SPENDABLE review still reserves exactly one slot —
    the B1 shared-budget behaviour is unchanged."""
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )
    with kbc.connect() as conn:
        r1 = _ready(conn, "ready-1", priority=9)
        r2 = _ready(conn, "ready-2", priority=8)
        rv = _review(conn, "review-card", assignee="reviewer")
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    spawned = [s[0] for s in res.spawned]
    assert r1 in spawned and rv in spawned
    assert r2 not in spawned  # ready lane capped at budget-1 by the reservation
    assert len(spawned) == 2


# --- F3: per-board fault isolation, safe close, quarantine/recovery ---------


def test_unreadable_board_isolated_sweep_continues(
    kanban_home, all_assignees_spawnable, monkeypatch, clean_quarantine,
):
    """F3 probe: ``connect(second)`` raising must not abort the sweep — the
    healthy board's ready card still spawns, the fault is recorded, and the
    opened connection is closed (no fd leak on the failed path)."""
    kb.create_board("second")
    with kbc.connect() as conn:
        card = _ready(conn, "healthy-card", priority=5)
    real_connect = kbc.connect
    opened: list = []

    def flaky_connect(db_path=None, *, board=None):
        if board == "second":
            raise sqlite3.DatabaseError("file is not a database")
        conn = real_connect(db_path, board=board)
        opened.append(conn)
        return conn

    monkeypatch.setattr(kbc, "connect", flaky_connect)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert [s[0] for s in res.spawned] == [card]
    assert any(slug == "second" for slug, _reason in res.failed_boards)
    # Every opened connection was closed (a closed DB raises on use).
    assert opened
    for conn in opened:
        with pytest.raises(Exception):
            conn.execute("SELECT 1")


def test_reclaim_failure_isolated_per_board(
    kanban_home, all_assignees_spawnable, monkeypatch, clean_quarantine,
):
    """F3: a board whose reclaim phase raises is recorded and skipped; the
    healthy board's reclaim + spawn still run."""
    kb.create_board("second")
    with kbc.connect() as conn:
        card = _ready(conn, "healthy-card", priority=5)
    real_reclaim = kbd._run_reclaim_phase

    def flaky_reclaim(conn, result, **kw):
        if kw.get("board") == "second":
            raise RuntimeError("reclaim exploded")
        return real_reclaim(conn, result, **kw)

    monkeypatch.setattr(kbd, "_run_reclaim_phase", flaky_reclaim)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert [s[0] for s in res.spawned] == [card]
    assert any(slug == "second" for slug, _reason in res.failed_boards)


def test_corrupt_board_quarantined_and_recovered_on_fingerprint_change(
    kanban_home, all_assignees_spawnable, clean_quarantine,
):
    """F3: a corrupt board is quarantined per fingerprint (skipped, not retried
    every tick); once the file changes the board is retried and recovers."""
    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        _ready(conn, "ghost-card", priority=9)
    with kbc.connect() as conn:
        healthy = _ready(conn, "healthy-card", priority=1)
    second_db = kb.kanban_db_path(board="second")
    second_db.unlink()
    second_db.write_bytes(b"not-a-sqlite-db" * 16)  # corrupt the file
    spawns: list = []
    first = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=3)
    assert healthy in [s[0] for s in first.spawned]  # healthy board proceeds
    assert any(slug == "second" for slug, _r in first.failed_boards)
    # Repair: a fresh valid DB at the same path changes the fingerprint.
    second_db.unlink()
    with kbc.connect(board="second") as conn:
        recovered = _ready(conn, "recovered-card", priority=9)
    second = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=3)
    assert not any(slug == "second" for slug, _r in second.failed_boards)
    assert recovered in [t for t, _a, _w in second.spawned]


# --- F4: secret scope + pin-first cover the whole machine flow --------------


def test_scope_and_pin_cover_spawn_and_hook(
    kanban_home, all_assignees_spawnable, monkeypatch, clean_quarantine,
):
    """F4: the secret scope and pin-first resolution stay installed for the
    WHOLE flow — ``spawn_fn`` and the aggregate tick hook both run inside them
    and are released after the sweep (legacy ``tick_once_for_board`` parity)."""
    state = {"secret": 0, "pin": 0}

    @contextlib.contextmanager
    def rec_secret():
        state["secret"] += 1
        try:
            yield
        finally:
            state["secret"] -= 1

    @contextlib.contextmanager
    def rec_pin():
        state["pin"] += 1
        try:
            yield
        finally:
            state["pin"] -= 1

    monkeypatch.setattr(kgd, "_secret_scope", rec_secret)
    monkeypatch.setattr(kb, "pin_first_board_resolution", rec_pin)
    seen: dict = {}

    def spy_spawn(task, workspace, board=None):
        seen["spawn"] = dict(state)
        return 424242

    def spy_hook(res, *, board=None, dry_run=False):
        seen["hook"] = dict(state)

    monkeypatch.setattr(kb, "_fire_dispatch_tick_hook", spy_hook)
    with kbc.connect() as conn:
        _ready(conn, "scoped", priority=5)
    kgd.dispatch_all_once(spawn_fn=spy_spawn, max_in_progress=1)
    assert seen["spawn"]["secret"] > 0 and seen["spawn"]["pin"] > 0
    assert seen["hook"]["secret"] > 0 and seen["hook"]["pin"] > 0
    assert state == {"secret": 0, "pin": 0}


def test_secret_scope_delegates_to_gateway_scope(monkeypatch):
    """F4: ``_secret_scope`` installs the gateway launch-profile secret scope
    when the gateway is importable (no real secrets needed)."""
    calls: list = []

    @contextlib.contextmanager
    def rec():
        calls.append(True)
        yield

    import gateway.kanban_watchers_dispatcher as kwd
    monkeypatch.setattr(kwd, "_default_profile_secret_scope", rec)
    with kgd._secret_scope():
        pass
    assert calls == [True]


# --- CLI / daemon parity ----------------------------------------------------


def test_run_daemon_tick_routes_strategy(kanban_home, monkeypatch):
    """Daemon parity: the global strategy swaps in the one cross-board sweep;
    the legacy strategy keeps the per-connection tick and closes its conn."""
    captured: dict = {}
    sentinel = object()
    monkeypatch.setattr(
        kgd, "dispatch_all_once", lambda **kw: captured.update(kw) or sentinel,
    )
    monkeypatch.setattr(kgd, "resolve_dispatch_strategy", lambda cfg=None: "global_priority")
    res = kgd.run_daemon_tick({"max_spawn": 2}, 3, lambda conn, **kw: "legacy", lambda: None)
    assert res is sentinel
    assert captured["max_spawn"] == 2 and captured["failure_limit"] == 3

    monkeypatch.setattr(kgd, "resolve_dispatch_strategy", lambda cfg=None: "board")

    class FakeConn:
        closed = False

        def close(self):
            self.closed = True

    fake = FakeConn()
    seen: list = []
    res = kgd.run_daemon_tick(
        {"max_spawn": 2}, 3,
        lambda conn, **kw: seen.append((conn, kw)) or "legacy",
        lambda: fake,
    )
    assert res == "legacy"
    assert seen[0][1]["max_spawn"] == 2 and seen[0][1]["failure_limit"] == 3
    assert fake.closed  # contextlib.closing released the legacy connection


def test_cli_dispatch_routes_global_strategy(kanban_home, monkeypatch):
    """CLI parity: ``hermes kanban dispatch`` honors the configured strategy —
    the global branch calls ``dispatch_all_once``, never the per-board tick."""
    from hermes_cli import kanban_ops

    cfg = {"kanban": {"dispatch_strategy": "global_priority", "max_spawn": 2}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)
    called = {"global": 0, "legacy": 0}
    monkeypatch.setattr(
        kgd, "dispatch_all_once",
        lambda **kw: called.__setitem__("global", called["global"] + 1) or kbd.DispatchResult(),
    )
    monkeypatch.setattr(
        kbd, "dispatch_once",
        lambda conn, **kw: called.__setitem__("legacy", called["legacy"] + 1) or kbd.DispatchResult(),
    )
    args = argparse.Namespace(dry_run=True, max=None, failure_limit=2, json=False)
    kanban_ops._cmd_dispatch(args)
    assert called == {"global": 1, "legacy": 0}


# ---------------------------------------------------------------------------
# Residual findings R1-R5 (independent follow-up review of the published
# candidate). Each probes the reported defect; RED on the base source, GREEN
# after the fix. No prior-fix duplication: F1-F4 above stay untouched.
# ---------------------------------------------------------------------------


def _corrupt(db_path: Path) -> None:
    """Replace a board DB with garbage; drop the init cache so init re-runs."""
    db_path.unlink()
    db_path.write_bytes(b"not-a-sqlite-db" * 16)
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))


# --- R1: failed-board exclusion + mid-tick fault isolation ------------------


def test_reclaim_failed_board_excluded_from_candidates(
    kanban_home, all_assignees_spawnable, monkeypatch, clean_quarantine,
):
    """R1a: a board whose reclaim raises is excluded from candidate collection
    for the tick even when it holds the top-priority ready card, while its
    readable running occupancy still counts against the host budget."""
    kb.create_board("second")
    with kbc.connect() as conn:
        healthy = _ready(conn, "healthy-card", assignee="alice", priority=1)
        busy = _ready(conn, "busy", assignee="alice", priority=2)
        assert kb.claim_task(conn, busy) is not None  # default running=1
    with kbc.connect(board="second") as conn:
        ghost = _ready(conn, "ghost-card", assignee="bob", priority=10)
    real_reclaim = kbd._run_reclaim_phase

    def flaky_reclaim(conn, result, **kw):
        if kw.get("board") == "second":
            raise RuntimeError("reclaim exploded")
        return real_reclaim(conn, result, **kw)

    monkeypatch.setattr(kbd, "_run_reclaim_phase", flaky_reclaim)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=3)
    # budget = 3 - running(default)=1 = 2; ghost excluded from candidates.
    assert [s[0] for s in res.spawned] == [healthy]
    assert any(slug == "second" for slug, _r in res.failed_boards)
    with kbc.connect(board="second") as conn:
        assert _status(conn, ghost) == "ready"  # not dispatched despite P10


def test_reclaim_failed_board_occupancy_still_caps_budget(
    kanban_home, all_assignees_spawnable, monkeypatch, clean_quarantine,
):
    """R1b: the failed board's readable running occupancy counts against
    max_in_progress even though its cards are excluded from candidates."""
    kb.create_board("second")
    with kbc.connect() as conn:
        _ready(conn, "healthy-card", assignee="alice", priority=5)
    with kbc.connect(board="second") as conn:
        busy = _ready(conn, "busy-second", assignee="bob")
        assert kb.claim_task(conn, busy) is not None  # second running=1
    real_reclaim = kbd._run_reclaim_phase

    def flaky_reclaim(conn, result, **kw):
        if kw.get("board") == "second":
            raise RuntimeError("reclaim exploded")
        return real_reclaim(conn, result, **kw)

    monkeypatch.setattr(kbd, "_run_reclaim_phase", flaky_reclaim)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=1)
    assert spawns == []  # budget = 1 - running(1) = 0: occupancy counted
    assert any(slug == "second" for slug, _r in res.failed_boards)


def test_collection_guard_fault_isolated_per_row(
    kanban_home, all_assignees_spawnable, monkeypatch, clean_quarantine,
):
    """R1c: a fault inside one row's respawn guard is recorded and skipped;
    the rest of that board's rows and the healthy board still proceed."""
    kb.create_board("second")
    with kbc.connect() as conn:
        ok = _ready(conn, "healthy-card", assignee="alice", priority=5)
    with kbc.connect(board="second") as conn:
        bad = _ready(conn, "guard-fault", assignee="bob", priority=9)
        other = _ready(conn, "second-ok", assignee="carol", priority=4)
    real_guard = kbd.check_respawn_guard

    def flaky_guard(conn, task_id, **kw):
        if task_id == bad:
            raise RuntimeError("guard exploded")
        return real_guard(conn, task_id, **kw)

    monkeypatch.setattr(kbd, "check_respawn_guard", flaky_guard)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=5)
    spawned = [s[0] for s in res.spawned]
    assert ok in spawned and other in spawned
    assert bad not in spawned
    assert any(slug == "second" for slug, _r in res.failed_boards)


def test_consume_fault_isolated_no_budget_overspend(
    kanban_home, all_assignees_spawnable, monkeypatch, clean_quarantine,
):
    """R1d: a fault inside one candidate's dispatch is recorded and the loop
    continues; consumed slots stay accounted so recovery cannot overspend."""
    kb.create_board("second")
    with kbc.connect() as conn:
        a = _ready(conn, "a", assignee="alice", priority=9)
        c = _ready(conn, "c", assignee="carol", priority=7)
    with kbc.connect(board="second") as conn:
        b = _ready(conn, "b", assignee="bob", priority=8)
    real_lane = kbd._dispatch_lane_task

    def flaky_lane(conn, row, assignee, result, **kw):
        if row["id"] == b:
            raise RuntimeError("lane exploded")
        return real_lane(conn, row, assignee, result, **kw)

    monkeypatch.setattr(kbd, "_dispatch_lane_task", flaky_lane)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert [s[0] for s in res.spawned] == [a, c]  # b faults; no overspend
    assert len(spawns) == 2
    assert any(slug == "second" for slug, _r in res.failed_boards)


def test_corrupt_fault_mid_tick_quarantines_board(
    kanban_home, all_assignees_spawnable, monkeypatch, clean_quarantine,
):
    """R1e: a corruption-shaped fault mid-tick quarantines the board (skipped
    on later ticks until the file changes), mirroring the connect policy."""
    kb.create_board("second")
    with kbc.connect() as conn:
        healthy = _ready(conn, "healthy-card", assignee="alice", priority=5)
    with kbc.connect(board="second") as conn:
        _ready(conn, "second-card", assignee="bob", priority=9)
    # Enforce the test's control (B1): the sweep's periodic WAL checkpoint
    # merges WAL frames left pending by the seeding writes AFTER the mid-tick
    # quarantine fingerprint is recorded, so the file WOULD change between
    # ticks and legitimately lift the quarantine ("database changed; retrying
    # dispatch"). Disable the checkpoint so the control holds deterministically.
    monkeypatch.setattr(kgd, "_checkpoint_wals", lambda conns, included: None)
    real_lane = kbd._dispatch_lane_task

    def corrupt_lane(conn, row, assignee, result, **kw):
        if kw.get("board") == "second":
            raise sqlite3.DatabaseError("database disk image is malformed")
        return real_lane(conn, row, assignee, result, **kw)

    monkeypatch.setattr(kbd, "_dispatch_lane_task", corrupt_lane)
    spawns: list = []
    first = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert [s[0] for s in first.spawned] == [healthy]
    assert any(slug == "second" for slug, _r in first.failed_boards)
    # Quarantined: the next tick skips second entirely (no fault recorded).
    # The board file is NOT mutated between ticks: a fingerprint change would
    # legitimately lift the quarantine (the F3 recovery path).
    second: list = []
    again = kgd.dispatch_all_once(spawn_fn=_spawn(second), max_in_progress=2)
    assert not any(slug == "second" for slug, _r in again.failed_boards)


# --- R2: review reservation starvation --------------------------------------


def test_review_reservation_survives_ready_board_contention(
    monkeypatch, kanban_home, all_assignees_spawnable, clean_quarantine,
):
    """R2a: max_spawn=1, max_in_progress=2; board A holds ready+review, board B
    ready. The review reservation must be genuinely spendable: A's ready card
    may not consume A's sole board slot before review runs (legacy per-board
    reservation parity), and a persistent ready backlog must not starve review
    across successive ticks."""
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )
    kb.create_board("second")
    with kbc.connect() as conn:
        ra = _ready(conn, "ready-a", assignee="alice", priority=9)
        rv = _review(conn, "review-a", assignee="reviewer")
    with kbc.connect(board="second") as conn:
        rb = _ready(conn, "ready-b", assignee="bob", priority=8)
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_spawn=1, max_in_progress=2)
    spawned = [s[0] for s in res.spawned]
    assert rv in spawned       # the reserved review is NOT starved
    assert rb in spawned       # work conservation: B's ready spends the slot
    assert ra not in spawned   # A's ready yields to the reservation (parity)
    assert len(spawned) <= 2   # no total overrun

    # Persistent backlog: free the review slot, add fresh ready+review on A.
    with kbc.connect() as conn:
        assert kb.complete_task(conn, rv, summary="done")
        ra2 = _ready(conn, "ready-a2", assignee="alice", priority=10)
        rv2 = _review(conn, "review-a2", assignee="reviewer")
    with kbc.connect(board="second") as conn:
        _ready(conn, "ready-b2", assignee="bob", priority=8)
    spawns2: list = []
    res2 = kgd.dispatch_all_once(spawn_fn=_spawn(spawns2), max_spawn=1, max_in_progress=2)
    spawned2 = [s[0] for s in res2.spawned]
    assert rv2 in spawned2     # review picked up again, never starved
    assert ra2 not in spawned2
    assert len(spawned2) <= 2


def test_review_reservation_survives_profile_cap_contention(
    monkeypatch, kanban_home, all_assignees_spawnable, clean_quarantine,
):
    """R2b: per-profile cap=1 with ready and review for the SAME profile across
    boards and an unbounded host budget: the reservation protects the review's
    profile capacity, so the ready card for that profile defers instead of
    starving review."""
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )
    kb.create_board("second")
    with kbc.connect() as conn:
        q = _ready(conn, "ready-same-profile", assignee="reviewer", priority=9)
    with kbc.connect(board="second") as conn:
        rv = _review(conn, "review-same-profile", assignee="reviewer")
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress_per_profile=1)
    spawned = [s[0] for s in res.spawned]
    assert rv in spawned       # the capped-profile review is protected
    assert q not in spawned    # the ready card for that profile defers
    assert len(spawned) == 1


# --- R3: respawn-guard board context ----------------------------------------


def test_respawn_guard_receives_board_slug(
    kanban_home, all_assignees_spawnable, monkeypatch, clean_quarantine,
):
    """R3a: _collect_candidates must pass board=slug to check_respawn_guard
    (legacy _dispatch_lane_task / _any_spawnable_review parity). The FIRST
    guard call for the task is the collection prefilter; it must carry the
    task's own board, not the current one."""
    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        card = _ready(conn, "second-card", assignee="alice", priority=5)
    seen: list = []
    real_guard = kbd.check_respawn_guard

    def spy_guard(conn, task_id, **kw):
        seen.append((task_id, kw.get("board")))
        return real_guard(conn, task_id, **kw)

    monkeypatch.setattr(kbd, "check_respawn_guard", spy_guard)
    kgd.dispatch_all_once(spawn_fn=_spawn([]), max_in_progress=2)
    assert seen and seen[0] == (card, "second")


def test_rate_limit_preffilter_uses_scoped_board_log(
    kanban_home, all_assignees_spawnable, clean_quarantine,
):
    """R3b: the collection-time respawn prefilter must read the TASK'S board's
    worker log: a reset instant recorded on the CURRENT (default) board's log
    must not wrongly suppress an eligible task living on board 'second' whose
    own board carries no cooldown evidence."""
    kb.create_board("second")
    now = int(time.time())
    with kbc.connect(board="second") as conn:
        tid = kb.create_task(conn, title="quota-card", assignee="alice")
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome, "
                "started_at, ended_at, metadata) VALUES (?, 'alice', 'done', "
                "'rate_limited', ?, ?, NULL)",
                (tid, now - 1000, now - 1000),
            )
    # The WRONG board's log (current board) carries the future reset instant.
    default_log = kb.worker_log_path(tid, board=None)
    default_log.parent.mkdir(parents=True, exist_ok=True)
    default_log.write_text(
        "429 quota: rate limit hit; window resets 9pm (in 2 hours)\n",
        encoding="utf-8",
    )
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert [s[0] for s in spawns] == [tid]  # eligible on its own board
    assert not any(t == tid for t, _r in res.respawn_guarded)


def test_rate_limit_evidence_honored_for_scoped_board(
    kanban_home, all_assignees_spawnable, clean_quarantine,
):
    """R3c: real rate-limit fallback — a task on non-current board 'second'
    whose run ended past the base cooldown is held when second's own worker
    log carries the provider's reset instant (no cross-board evidence loss)."""
    kb.create_board("second")
    now = int(time.time())
    with kbc.connect(board="second") as conn:
        tid = kb.create_task(conn, title="quota-card", assignee="alice")
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome, "
                "started_at, ended_at, metadata) VALUES (?, 'alice', 'done', "
                "'rate_limited', ?, ?, NULL)",
                (tid, now - 1000, now - 1000),
            )
    log_path = kb.worker_log_path(tid, board="second")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "429 quota: rate limit hit; window resets 9pm (in 2 hours)\n",
        encoding="utf-8",
    )
    spawns: list = []
    res = kgd.dispatch_all_once(spawn_fn=_spawn(spawns), max_in_progress=2)
    assert spawns == []  # held by the reset instant from second's log
    assert any(t == tid for t, _r in res.respawn_guarded)


# --- R4: top-up cursor -------------------------------------------------------


def test_topup_does_not_retry_failed_candidate(
    kanban_home, all_assignees_spawnable, clean_quarantine,
):
    """R4: the ready-lane top-up after a failed review reservation must resume
    at the last ATTEMPTED candidate, not at ``ordered_ready[ready_used:]`` —
    skipped/failed rows preceding a success are not re-attempted in the tick."""
    with kbc.connect() as conn:
        a = _ready(conn, "a", assignee="alice", priority=10)
        b = _ready(conn, "b", assignee="bob", priority=9)
        rv = _review(conn, "rv", assignee="reviewer")
    calls: list = []

    def flaky_spawn(task, workspace, board=None):
        calls.append(task.id)
        raise RuntimeError("spawn refused")

    kgd.dispatch_all_once(spawn_fn=flaky_spawn, max_in_progress=2)
    assert calls.count(a) == 1  # no re-attempt of the failed row
    assert calls.count(b) == 1
    assert calls.count(rv) == 1


# --- R5: CLI scope + diagnostics --------------------------------------------


def test_cli_explicit_board_limits_global_sweep(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """R5a: `hermes kanban --board B dispatch` under the global strategy sweeps
    only board B (legacy board-scoped parity), not every active board."""
    from hermes_cli import kanban as kc

    kb.create_board("second")
    with kbc.connect() as conn:
        default_card = _ready(conn, "default-card", assignee="alice", priority=9)
    with kbc.connect(board="second") as conn:
        second_card = _ready(conn, "second-card", assignee="bob", priority=1)
    cfg = {"kanban": {"dispatch_strategy": "global_priority"}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)
    spawned: list = []
    monkeypatch.setattr(
        kbd, "_default_spawn",
        lambda task, ws, board=None: spawned.append((task.id, board)) or 424242,
    )
    parser = argparse.ArgumentParser(prog="hermes", add_help=False)
    sub = parser.add_subparsers(dest="command")
    kc.build_parser(sub)
    # Drive through the real kanban entry point, not a direct _cmd_dispatch mock.
    parsed = parser.parse_args(["kanban", "--board", "second", "dispatch", "--max", "5"])
    rc = kc.kanban_command(parsed)
    assert rc == 0
    assert spawned == [(second_card, "second")]
    with kbc.connect() as conn:
        assert _status(conn, default_card) == "ready"


def test_cli_corrupt_current_board_does_not_abort_global_sweep(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """R5b: the entry point pre-inits the selected board's DB and must not
    abort before the global sweep when it is corrupt; a healthy board is
    still swept (the sweep quarantines the corrupt one)."""
    from hermes_cli import kanban as kc

    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        card = _ready(conn, "second-card", assignee="bob", priority=5)
    _corrupt(kb.kanban_db_path(board="default"))
    cfg = {"kanban": {"dispatch_strategy": "global_priority"}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)
    spawned: list = []
    monkeypatch.setattr(
        kbd, "_default_spawn",
        lambda task, ws, board=None: spawned.append((task.id, board)) or 424242,
    )
    parser = argparse.ArgumentParser(prog="hermes", add_help=False)
    sub = parser.add_subparsers(dest="command")
    kc.build_parser(sub)
    parsed = parser.parse_args(["kanban", "dispatch", "--max", "5"])
    rc = kc.kanban_command(parsed)
    assert rc == 0
    assert spawned == [(card, "second")]


def test_cli_scoped_dispatch_counts_other_board_occupancy(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """R5e: an explicitly board-scoped global dispatch keeps legacy host-cap
    semantics: running workers on OTHER boards count against max_in_progress
    even though no candidates are collected from them."""
    from hermes_cli import kanban as kc

    kb.create_board("second")
    with kbc.connect() as conn:  # default board: one running worker
        busy = _ready(conn, "busy-default", assignee="alice", priority=9)
        assert kb.claim_task(conn, busy) is not None
    with kbc.connect(board="second") as conn:
        _ready(conn, "second-card", assignee="bob", priority=1)
    cfg = {"kanban": {"dispatch_strategy": "global_priority", "max_in_progress": 1}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)
    spawned: list = []
    monkeypatch.setattr(
        kbd, "_default_spawn",
        lambda task, ws, board=None: spawned.append(task.id) or 424242,
    )
    parser = argparse.ArgumentParser(prog="hermes", add_help=False)
    sub = parser.add_subparsers(dest="command")
    kc.build_parser(sub)
    parsed = parser.parse_args(["kanban", "--board", "second", "dispatch", "--max", "5"])
    rc = kc.kanban_command(parsed)
    assert rc == 0
    # budget = 1 - running(scoped)=0 - running(other)=1 = 0 → nothing spawns.
    assert spawned == []


def test_dispatch_json_reports_failed_boards(
    kanban_home, all_assignees_spawnable, monkeypatch, capsys,
):
    """R5c: the CLI's aggregate JSON must expose per-board faults."""
    from hermes_cli import kanban_ops

    kb.create_board("second")
    with kbc.connect() as conn:
        _ready(conn, "healthy-card", assignee="alice", priority=5)
    _corrupt(kb.kanban_db_path(board="second"))
    cfg = {"kanban": {"dispatch_strategy": "global_priority"}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)
    spawned: list = []
    monkeypatch.setattr(
        kbd, "_default_spawn",
        lambda task, ws, board=None: spawned.append(task.id) or 424242,
    )
    args = argparse.Namespace(dry_run=False, max=None, failure_limit=2, json=True, board=None)
    rc = kanban_ops._cmd_dispatch(args)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(entry["board"] == "second" for entry in payload["failed_boards"])
    assert spawned  # the healthy board still swept


def test_dispatch_human_output_reports_faults_and_partial_lock(
    kanban_home, all_assignees_spawnable, monkeypatch, capsys,
):
    """R5d: human output names board faults, and the lock-skip line must not
    claim the whole tick wrote nothing when other boards were swept."""
    from hermes_cli import kanban_ops

    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        _ready(conn, "second-card", assignee="bob", priority=5)
    _corrupt(kb.kanban_db_path(board="second"))
    cfg = {"kanban": {"dispatch_strategy": "global_priority"}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)
    monkeypatch.setattr(kbd, "_default_spawn", lambda task, ws, board=None: 424242)
    args = argparse.Namespace(dry_run=False, max=None, failure_limit=2, json=False, board=None)
    db_default = kb.kanban_db_path(board="default")
    with kbc._dispatch_tick_lock(db_default) as held:
        assert held
        rc = kanban_ops._cmd_dispatch(args)
    assert rc == 0
    out = capsys.readouterr().out
    assert "second" in out  # the board fault is surfaced
    assert "that board saw no writes this tick" in out  # accurate partial-lock wording