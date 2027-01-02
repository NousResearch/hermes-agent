"""Host-level concurrency accounting + review-lane fairness (OOF-30 review).

Three gaps found in review of the original memory-guard PR:

1. The standalone daemon path (``hermes kanban daemon --force`` /
   :func:`hermes_cli.kanban_db_dispatch.run_daemon`) never resolved
   ``kanban.max_in_progress`` at all — the one shipped entry point that
   could still fan out an entire backlog in a single tick.
2. ``max_in_progress`` was enforced per-board while the gateway dispatcher
   ticks every active board — N boards multiplied the host budget by N.
3. The ready loop consumed the entire shared spawn budget before the
   review loop ran, so a sustained ready backlog starved autonomous
   reviews indefinitely.
"""

from __future__ import annotations

import signal
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _set_task_status(conn: sqlite3.Connection, task_id: str, status: str) -> None:
    conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, task_id))


def _fake_spawn_factory(spawns: list):
    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42
    return fake_spawn


# ---------------------------------------------------------------------------
# 1. Standalone daemon resolves max_in_progress (P1a)
# ---------------------------------------------------------------------------


def test_run_daemon_resolves_and_passes_max_in_progress(
    kanban_home, monkeypatch,
):
    """The daemon tick must pass a resolved cap into dispatch_once.

    Regression guard for the OOF-30 review finding: ``run_daemon`` only
    forwarded ``max_spawn`` — with no explicit ``--max`` (the shipped
    systemd shape) nothing capped the tick even though the gateway and
    ``hermes kanban dispatch`` paths both resolved the memory-derived
    default.
    """
    captured: dict = {}
    stop = threading.Event()

    def fake_dispatch_once(conn, **kwargs):
        captured.update(kwargs)
        return kb.DispatchResult()

    monkeypatch.setattr(kbd, "dispatch_once", fake_dispatch_once)
    # No explicit config → the derived default must flow through.
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    monkeypatch.setattr(kbd, "derive_default_max_in_progress", lambda sample=None: 3)

    def on_tick(res):
        stop.set()

    # The daemon takes over Ctrl-C for the rest of its process; later test files share this one.
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        kbd.run_daemon(interval=0.01, stop_event=stop, on_tick=on_tick)
    finally:
        for sig, handler in before.items():
            signal.signal(sig, handler)

    assert captured.get("max_in_progress") == 3




def test_configured_max_in_progress_parsing(monkeypatch):
    import hermes_cli.config as cfgmod

    # Isolate the config parse from the memory-derived fallback.
    monkeypatch.setattr(kbd, "derive_default_max_in_progress", lambda sample=None: None)

    cases = [
        ({"kanban": {"max_in_progress": 4}}, 4),
        ({"kanban": {"max_in_progress": "5"}}, 5),
        ({"kanban": {"max_in_progress": 0}}, None),
        ({"kanban": {"max_in_progress": -2}}, None),
        ({"kanban": {"max_in_progress": "lots"}}, None),
        ({"kanban": {}}, None),
        ({}, None),
    ]
    for config, expected in cases:
        monkeypatch.setattr(
            cfgmod, "load_config_readonly", lambda c=config: c
        )
        assert kbd.resolve_dispatch_caps()["max_in_progress"] == expected, config


# ---------------------------------------------------------------------------
# 2. max_in_progress counts running work on ALL boards (P1b)
# ---------------------------------------------------------------------------


def test_max_in_progress_counts_other_boards(
    kanban_home, all_assignees_spawnable,
):
    """Workers running on another board consume the same host budget."""
    kb.create_board("second")

    # Two workers already running on the second board.
    with kbc.connect(board="second") as conn:
        for title in ("busy-1", "busy-2"):
            tid = kb.create_task(conn, title=title, assignee="alice")
            assert kb.claim_task(conn, tid) is not None

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=2,
        )

    # Host budget (2) already consumed by the second board → nothing spawns.
    assert not spawns
    assert not res.spawned


def test_max_in_progress_partial_budget_across_boards(
    kanban_home, all_assignees_spawnable,
):
    kb.create_board("second")

    with kbc.connect(board="second") as conn:
        tid = kb.create_task(conn, title="busy", assignee="alice")
        assert kb.claim_task(conn, tid) is not None

    spawns: list = []
    with kbc.connect() as conn:
        for title in ("a", "b", "c"):
            kb.create_task(conn, title=title, assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=2,
        )

    # 1 running elsewhere + budget 2 → exactly one new spawn here.
    assert len(spawns) == 1
    assert len(res.spawned) == 1


def test_overlapping_boards_recheck_host_capacity(kanban_home, all_assignees_spawnable):
    """Another board can take the last slot while the first starts a worker."""
    kb.create_board("second")
    spawns = []
    with kbc.connect(board="default") as first, kbc.connect(board="second") as second:
        for title in ("one", "two"):
            kb.create_task(first, title=title, assignee="alice")
        other = kb.create_task(second, title="other", assignee="alice")

        def spawn(task, workspace, board=None):
            spawns.append(task.id)
            if len(spawns) == 1:
                kbd.dispatch_once(
                    second, board="second", max_in_progress=2,
                    spawn_fn=_fake_spawn_factory(spawns),
                )
            return 42

        kbd.dispatch_once(first, board="default", max_in_progress=2, spawn_fn=spawn)
        # The lock must not span workspace setup or spawn. Board two gets
        # the remaining slot; board one cannot reuse its stale budget.
        assert len(spawns) == 2
        assert spawns[1] == other
        assert kbd.count_running_tasks(first) == kbd.count_running_tasks(second) == 1


def test_overlapping_boards_cannot_claim_the_same_slot(kanban_home, all_assignees_spawnable):
    """Run another dispatcher after the count but before the claim commits."""
    kb.create_board("second")
    spawns = []
    with kbc.connect(board="default") as first, kbc.connect(board="second") as second:
        one = kb.create_task(first, title="one", assignee="alice")
        other = kb.create_task(second, title="other", assignee="alice")
        attempts = []

        def dispatch_other():
            attempts.append(kbd.dispatch_once(
                second, board="second", max_in_progress=1, spawn_fn=_fake_spawn_factory(spawns),
            ))

        first.create_function("dispatch_other", 0, dispatch_other)
        first.execute("""
            CREATE TEMP TRIGGER concurrent_tick BEFORE UPDATE OF status ON tasks
            WHEN NEW.status = 'running' AND OLD.status = 'ready'
            BEGIN SELECT dispatch_other(); END
        """)
        kbd.dispatch_once(first, board="default", max_in_progress=1, spawn_fn=_fake_spawn_factory(spawns))
        assert len(attempts) == 1
        assert spawns == [one]
        assert kb.get_task(second, other).status == "ready"


def test_busy_workspace_does_not_rescan_boards(kanban_home, all_assignees_spawnable, monkeypatch):
    """Waiting cards need a refusal event, not another host-wide scan each."""
    kb.create_board("second")
    with kbc.connect_closing(board="default") as conn:
        def card(title):
            return kb.create_task(conn, title=title, assignee="alice", workspace_kind="dir",
                                  workspace_path=str(kanban_home / "shared"))

        holder = card("holder")
        assert kb.claim_task(conn, holder) is not None
        waiting = [card(str(i)) for i in range(4)]
        opens = []
        connect = kbc.connect

        def track(*args, **kwargs):
            if kwargs.get("board") == "second":
                opens.append("second")
            return connect(*args, **kwargs)

        monkeypatch.setattr(kbc, "connect", track)
        for _ in range(2):
            result = kbd.dispatch_once(conn, board="default", max_in_progress=2, spawn_fn=_fake_spawn_factory([]))
            assert not result.spawned
            assert set(result.respawn_guarded) == {(tid, "workspace_busy") for tid in waiting}
        for tid in waiting:
            assert [e.payload for e in kb.list_events(conn, tid) if e.kind == "claim_rejected"] == [
                {"reason": "workspace_busy", "holder": holder},
            ]
        assert len(opens) == 2  # one initial count per tick


@pytest.mark.parametrize("lane", ["ready", "review"])
def test_local_writer_does_not_reserve_host_slot(kanban_home, all_assignees_spawnable, monkeypatch, lane):
    """A second board can use the last slot while the first is trying to begin its claim."""
    kb.create_board("second")
    monkeypatch.setattr(kbd, "review_dispatch_enabled", lambda: True)
    spawns = []
    with (kbc.connect_closing(board="default") as first, kbc.connect_closing(board="default") as writer,
          kbc.connect_closing(board="second") as second):
        one = kb.create_task(first, title="one", assignee="alice")
        _set_task_status(first, one, lane)
        other = kb.create_task(second, title="other", assignee="alice")
        guard = kbd.check_respawn_guard
        attempts = []

        def before_begin(sql):
            if sql == "BEGIN IMMEDIATE" and not attempts:
                with kb.write_txn(writer):
                    attempts.append(kbd.dispatch_once(
                        second, board="second", max_in_progress=1, spawn_fn=_fake_spawn_factory(spawns),
                    ))

        def arm_after_precheck(conn, *args, **kwargs):
            reason = guard(conn, *args, **kwargs)
            if conn is first:
                first.set_trace_callback(before_begin)
            return reason

        monkeypatch.setattr(kbd, "check_respawn_guard", arm_after_precheck)
        kbd.dispatch_once(first, board="default", max_in_progress=1, spawn_fn=_fake_spawn_factory(spawns))
        assert len(attempts) == 1
        assert spawns == [other]
        assert kb.get_task(first, one).status == lane


def test_count_running_tasks_other_boards_fails_open(
    kanban_home, monkeypatch,
):
    """A broken board enumeration must not brick dispatch (returns 0)."""
    monkeypatch.setattr(
        kb, "list_boards",
        lambda **k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert kbd.count_running_tasks_other_boards() == 0


def test_max_spawn_stays_per_board(kanban_home, all_assignees_spawnable):
    """``max_spawn`` keeps its historical per-board semantics."""
    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        tid = kb.create_task(conn, title="busy", assignee="alice")
        assert kb.claim_task(conn, tid) is not None

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="a", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_spawn=1,
        )

    # The other board's worker does NOT count against max_spawn.
    assert len(spawns) == 1
    assert len(res.spawned) == 1


# ---------------------------------------------------------------------------
# 3. Review lane cannot be starved by a sustained ready backlog (P2)
# ---------------------------------------------------------------------------


def _park_in_review(conn: sqlite3.Connection, title: str, assignee: str) -> str:
    tid = kb.create_task(conn, title=title, assignee=assignee)
    _set_task_status(conn, tid, "review")
    return tid


def test_review_lane_gets_reserved_slot_under_ready_backlog(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    import hermes_cli.config as cfgmod
    monkeypatch.setattr(
        cfgmod, "load_config",
        lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )

    spawns: list = []
    with kbc.connect() as conn:
        for title in ("ready-1", "ready-2", "ready-3"):
            kb.create_task(conn, title=title, assignee="alice")
        review_id = _park_in_review(conn, "review-me", "reviewer")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=2,
        )

    spawned_ids = [s[0] for s in res.spawned]
    # Budget 2: one ready + the reserved review slot — never 2×ready.
    assert len(spawned_ids) == 2
    assert review_id in spawned_ids


def _guard_review_row(conn: sqlite3.Connection, review_id: str) -> dict:
    """Latest run ``rate_limited`` → ``check_respawn_guard`` returns a cooldown."""
    now = int(time.time())
    with kb.write_txn(conn):
        conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, outcome, "
            "started_at, ended_at) VALUES (?, 'reviewer', 'rate_limited', "
            "'rate_limited', ?, ?)",
            (review_id, now, now),
        )
    assert kbd.check_respawn_guard(conn, review_id, lane="review") == "rate_limit_cooldown"
    return {"max_in_progress": 1}


def _cap_review_row(conn: sqlite3.Connection, review_id: str) -> dict:
    """``reviewer`` already has one running worker → the review row is per-profile capped."""
    busy_id = kb.create_task(conn, title="busy", assignee="reviewer")
    assert kb.claim_task(conn, busy_id) is not None
    return {"max_in_progress": 2, "max_in_progress_per_profile": 1}


@pytest.mark.parametrize("make_unspawnable", [_guard_review_row, _cap_review_row])
def test_unspawnable_review_does_not_reserve_the_only_ready_slot(
    kanban_home, all_assignees_spawnable, monkeypatch, make_unspawnable,
):
    """A review card the review loop would refuse this tick (respawn guard,
    per-profile cap) must not consume the fairness reservation — otherwise the
    ready lane starves every tick while the reserved slot goes unused."""
    import hermes_cli.config as cfgmod

    monkeypatch.setattr(
        cfgmod, "load_config",
        lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )

    spawns: list = []
    with kbc.connect() as conn:
        ready_id = kb.create_task(conn, title="ready-now", assignee="alice")
        review_id = _park_in_review(conn, "review-unspawnable", "reviewer")
        caps = make_unspawnable(conn, review_id)
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn_factory(spawns), **caps)

    assert [task_id for task_id, *_ in res.spawned] == [ready_id]


def test_unguarded_review_reserves_the_only_ready_slot(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """A dispatchable review card still receives the single shared slot."""
    import hermes_cli.config as cfgmod

    monkeypatch.setattr(
        cfgmod, "load_config",
        lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="ready-now", assignee="alice")
        review_id = _park_in_review(conn, "review-now", "reviewer")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=1,
        )

    assert [task_id for task_id, *_ in res.spawned] == [review_id]


def test_review_reservation_released_when_no_review_work(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    import hermes_cli.config as cfgmod
    monkeypatch.setattr(
        cfgmod, "load_config",
        lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )

    spawns: list = []
    with kbc.connect() as conn:
        for title in ("ready-1", "ready-2", "ready-3"):
            kb.create_task(conn, title=title, assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=2,
        )

    # No review work → ready lane keeps the full budget.
    assert len(res.spawned) == 2


def test_nonspawnable_review_does_not_tax_ready_budget(
    kanban_home, monkeypatch,
):
    """Review tasks parked for humans (no real profile) release the slot."""
    import hermes_cli.config as cfgmod
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(
        cfgmod, "load_config",
        lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )
    # Only 'alice' is a real profile; the review assignee is a human lane.
    monkeypatch.setattr(
        profmod, "profile_exists", lambda name: name == "alice"
    )

    spawns: list = []
    with kbc.connect() as conn:
        for title in ("ready-1", "ready-2"):
            kb.create_task(conn, title=title, assignee="alice")
        _park_in_review(conn, "human-review", "some-human")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=2,
        )

    # Human-lane review is not spawnable → no reservation, ready gets both.
    assert len(res.spawned) == 2


def test_review_budget_still_bounded_by_shared_cap(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """The reservation caps the ready lane; it grants review no extra slots."""
    import hermes_cli.config as cfgmod
    monkeypatch.setattr(
        cfgmod, "load_config",
        lambda *a, **k: {"kanban": {"review_dispatch": True}},
    )
    guard_boards = []
    real_guard = kbd.check_respawn_guard

    def record_guard_board(*args, **kwargs):
        guard_boards.append(kwargs.get("board"))
        return real_guard(*args, **kwargs)

    monkeypatch.setattr(kbd, "check_respawn_guard", record_guard_board)
    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="ready-1", assignee="alice")
        for i in range(3):
            _park_in_review(conn, f"review-{i}", "reviewer")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=2,
            board="review-board",
        )

    # Budget 2 total across both lanes, reservation notwithstanding.
    assert len(res.spawned) == 2
    assert guard_boards and set(guard_boards) == {"review-board"}
