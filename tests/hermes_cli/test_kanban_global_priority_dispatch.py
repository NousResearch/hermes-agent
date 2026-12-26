"""Cross-board global-priority dispatch (``kanban.dispatch_strategy``).

Covers the design's acceptance matrix (research card t_0bc79c9c, comment
#186 §5): card-level selection beats board enumeration order, the shared
budget is spent on the top cards only, and every per-board tick guarantee
(reclaim, promotion, caps, review reservation, hooks, locks) survives the
aggregation. ``spawn_fn`` is mocked throughout — no model calls.
"""

from __future__ import annotations

import contextlib
import sqlite3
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

    Quinn's repro: 3 ready (p9/p8/p7) + 2 spawnable review at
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