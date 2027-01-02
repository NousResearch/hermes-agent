"""Memory-aware kanban dispatch guard (OOF-30 / OOF-77).

Two production incidents shared the same failure shape: no
``kanban.max_in_progress`` configured, a busy board, and a small hosted VM —
the dispatcher fanned out 26-31 concurrent workers, the host swap-thrashed,
and the whole machine (dashboard included) became unreachable.

Covers the two safeguards added in response:

1. :func:`hermes_cli.kanban_db_dispatch.derive_default_max_in_progress` /
   :func:`hermes_cli.kanban_db_dispatch.resolve_max_in_progress` — memory-derived
   default global concurrency cap when the operator never set one.
2. The live memory-pressure guard inside ``dispatch_once`` — critical
   pressure spawns nothing; elevated pressure spawns at most one; unknown
   imposes no restriction (fail-open).
3. The headroom guard inside ``dispatch_once`` — a tick starts only as many
   workers as free memory holds, and one at a time while nothing is running.
"""

from __future__ import annotations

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


GIB = 1024 * 1024  # KiB per GiB


# ---------------------------------------------------------------------------
# derive_default_max_in_progress / resolve_max_in_progress
# ---------------------------------------------------------------------------


def test_derived_cap_small_vm_floors_at_two():
    # 1 GiB VM (the incident shape): 1024 // 512 = 2 workers.
    assert kbd.derive_default_max_in_progress({"mem_total_kib": 1 * GIB}) == 2
    # Even tiny VMs keep a floor of 2 so boards still make progress.
    assert kbd.derive_default_max_in_progress({"mem_total_kib": GIB // 4}) == 2




def test_derived_cap_fails_open_without_memtotal():
    assert kbd.derive_default_max_in_progress({}) is None
    assert kbd.derive_default_max_in_progress({"mem_total_kib": 0}) is None
    assert kbd.derive_default_max_in_progress({"mem_total_kib": -5}) is None
    assert kbd.derive_default_max_in_progress({"mem_total_kib": True}) is None
    assert kbd.derive_default_max_in_progress({"mem_total_kib": "1048576"}) is None


def test_resolve_max_in_progress_explicit_config_wins(monkeypatch):
    monkeypatch.setattr(
        kbd, "_system_memory_sample", lambda: {"mem_total_kib": 1 * GIB}
    )
    # Operator said 6 on a 1 GiB box — their call, even above the derived 2.
    assert kbd.resolve_max_in_progress(6) == 6
    assert kbd.resolve_max_in_progress(1) == 1


def test_resolve_max_in_progress_derives_when_unset(monkeypatch):
    monkeypatch.setattr(
        kbd, "_system_memory_sample", lambda: {"mem_total_kib": 1 * GIB}
    )
    assert kbd.resolve_max_in_progress(None) == 2


def test_resolve_max_in_progress_unset_and_unknown_memory_is_uncapped(monkeypatch):
    monkeypatch.setattr(kbd, "_system_memory_sample", dict)
    assert kbd.resolve_max_in_progress(None) is None


# ---------------------------------------------------------------------------
# _memory_pressure_level
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# dispatch_once under pressure
# ---------------------------------------------------------------------------


def _pressure_sample(level: str) -> dict:
    total = 1 * GIB
    if level == "critical":
        return {"mem_available_kib": 32 * 1024, "mem_total_kib": total}
    if level == "elevated":
        return {"mem_available_kib": 100 * 1024, "mem_total_kib": total}
    return {"mem_available_kib": total // 2, "mem_total_kib": total}


def test_dispatch_critical_pressure_defers_not_drops(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """Tasks skipped under pressure stay 'ready' and spawn once memory clears."""
    sample = {"value": _pressure_sample("critical")}
    monkeypatch.setattr(kbd, "_system_memory_sample", lambda: sample["value"])
    spawns = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42

    with kbc.connect() as conn:
        task = kb.create_task(conn, title="a", assignee="alice")
        kbd.dispatch_once(conn, spawn_fn=fake_spawn)
        assert not spawns
        row = kb.get_task(conn, task)
        assert row is not None and row.status == "ready"

        sample["value"] = _pressure_sample("ok")
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert spawns == [task]
    assert res.memory_pressure is None


def test_dispatch_elevated_pressure_spawns_at_most_one(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    monkeypatch.setattr(
        kbd, "_system_memory_sample", lambda: _pressure_sample("elevated")
    )
    spawns = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42

    with kbc.connect() as conn:
        for title in ("a", "b", "c"):
            kb.create_task(conn, title=title, assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert len(spawns) == 1
    assert res.memory_pressure == "elevated"


def test_dispatch_elevated_pressure_does_not_widen_tighter_budget(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """A caller cap already at 0 remaining must not be widened to 1."""
    monkeypatch.setattr(
        kbd, "_system_memory_sample", lambda: _pressure_sample("elevated")
    )
    spawns = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42

    with kbc.connect() as conn:
        running = kb.create_task(conn, title="running", assignee="alice")
        kb.claim_task(conn, running)
        kb.create_task(conn, title="ready", assignee="bob")
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn, max_in_progress=1)

    assert not spawns
    assert not res.spawned


def test_dispatch_unknown_pressure_imposes_no_restriction(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    monkeypatch.setattr(kbd, "_system_memory_sample", dict)
    spawns = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42

    with kbc.connect() as conn:
        for title in ("a", "b", "c"):
            kb.create_task(conn, title=title, assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)

    assert len(spawns) == 3
    assert res.memory_pressure is None


def test_dispatch_critical_pressure_still_runs_reclaim_bookkeeping(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """The guard must only stop NEW spawns — reclaim/promotion still run."""
    monkeypatch.setattr(
        kbd, "_system_memory_sample", lambda: _pressure_sample("critical")
    )
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="parent", assignee="alice")
        child = kb.create_task(
            conn, title="child", assignee="alice", parents=[parent],
        )
        conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (parent,))
        res = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 42)
        row = kb.get_task(conn, child)

    # Promotion (todo -> ready once parents are done) happened despite the
    # spawn freeze.
    assert res.memory_pressure == "critical"
    assert row is not None
    assert row.status == "ready"


# ---------------------------------------------------------------------------
# dispatch_once: room for the workers it starts
# ---------------------------------------------------------------------------
#
# The pressure levels compare free memory with fixed thresholds. Free memory above them is not
# room for every ready task: on a 2 GiB hosted VM the dispatcher started two workers in one tick
# with no pressure warning, the gateway stopped answering them, and it started both again the
# moment they gave up, 12 seconds before the gateway's last heartbeat recorded 59 MB free.


class _SmallVm:
    """A VM whose free memory falls by one worker's footprint for each live worker."""

    def __init__(self, idle_free_mb: int, total_mb: int = 2018):
        self.total_kib = total_mb * 1024
        self.idle_free_kib = idle_free_mb * 1024
        self.live: set[int] = set()
        self._last_pid = 70000

    def sample(self) -> dict:
        used = len(self.live) * kbd.MEMORY_GUARD_MB_PER_WORKER * 1024
        return {"mem_available_kib": max(self.idle_free_kib - used, 0), "mem_total_kib": self.total_kib}

    def room(self) -> int:
        """How many more workers fit in what is free right now."""
        return self.sample()["mem_available_kib"] // (kbd.MEMORY_GUARD_MB_PER_WORKER * 1024)

    def spawn(self, task, workspace, board=None) -> int:
        self._last_pid += 1
        self.live.add(self._last_pid)
        return self._last_pid


@pytest.fixture
def small_vm(monkeypatch):
    """Factory for a :class:`_SmallVm` the dispatcher samples and whose workers it can see die."""
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    kbd._recent_worker_exits.clear()

    def make(idle_free_mb: int) -> _SmallVm:
        vm = _SmallVm(idle_free_mb)
        monkeypatch.setattr(kbd, "_system_memory_sample", vm.sample)
        monkeypatch.setattr(kb, "_pid_alive", lambda pid: pid in vm.live)
        monkeypatch.setattr(kbd, "_process_fingerprint", lambda pid: f"boot|{pid}" if pid in vm.live else None)
        return vm

    return make


def _statuses(conn, task_ids) -> list[str]:
    return sorted(kb.get_task(conn, tid).status for tid in task_ids)


def test_dispatch_starts_no_more_workers_than_free_memory_holds(
    kanban_home, all_assignees_spawnable, small_vm,
):
    """Room for one worker starts one, and the other waits for room instead of being dropped."""
    vm = small_vm(idle_free_mb=kbd.MEMORY_GUARD_MB_PER_WORKER + 200)
    assert kbd._memory_pressure_level(vm.sample()) == "ok"  # above both thresholds, and still room for one only
    assert vm.room() == 1

    with kbc.connect() as conn:
        tasks = [kb.create_task(conn, title=title, assignee="alice") for title in ("a", "b")]

        first = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=3)
        assert len(first.spawned) == 1
        assert first.memory_pressure == "low_headroom"  # the hold is reported, not silent
        assert _statuses(conn, tasks) == ["ready", "running"]

        # The worker now holds its memory: what is left is less than one more worker needs.
        assert vm.room() == 0
        second = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=3)
        assert not second.spawned
        assert _statuses(conn, tasks) == ["ready", "running"]

        vm.idle_free_kib += kbd.MEMORY_GUARD_MB_PER_WORKER * 1024  # memory came back
        third = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=3)
        assert len(third.spawned) == 1
        assert third.memory_pressure is None  # nothing was kept waiting
        assert _statuses(conn, tasks) == ["running", "running"]


def test_dispatch_restarts_crashed_workers_only_into_free_memory(
    kanban_home, all_assignees_spawnable, small_vm,
):
    """Workers that died gave their memory back, which is not room to restart all of them at once."""
    vm = small_vm(idle_free_mb=3 * kbd.MEMORY_GUARD_MB_PER_WORKER)

    with kbc.connect() as conn:
        tasks = [kb.create_task(conn, title=title, assignee="alice") for title in ("a", "b")]
        started = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=3)
        assert len(started.spawned) == 2

        # Something else on the VM grew (a long chat turn), then both workers died.
        vm.idle_free_kib = (kbd.MEMORY_GUARD_MB_PER_WORKER + 200) * 1024
        vm.live.clear()
        assert kbd._memory_pressure_level(vm.sample()) == "ok"
        assert vm.room() == 1

        res = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=3)

        assert sorted(res.crashed) == sorted(tasks)
        assert len(res.spawned) == 1
        assert _statuses(conn, tasks) == ["ready", "running"]  # the other one waits: not blocked, not lost
        assert [kb.get_task(conn, tid).consecutive_failures for tid in tasks] == [1, 1]


def test_claim_without_a_worker_does_not_stop_the_last_resort_start(
    kanban_home, all_assignees_spawnable, small_vm,
):
    """A card claimed by hand is running but uses no memory here: waiting for it frees nothing."""
    vm = small_vm(idle_free_mb=400)
    assert vm.room() == 0

    with kbc.connect() as conn:
        held, ready = (kb.create_task(conn, title=title, assignee="alice") for title in ("held", "ready"))
        assert kb.claim_task(conn, held) is not None  # no worker process behind it
        assert kb.get_task(conn, held).status == "running"

        res = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=4)
        assert [spawned[0] for spawned in res.spawned] == [ready]

        # That worker is alive on this host, so the next card does wait for it.
        vm.idle_free_kib = (kbd.MEMORY_GUARD_MB_PER_WORKER + 400) * 1024  # 400 MB free beside the worker
        assert kbd._memory_pressure_level(vm.sample()) == "ok"
        waiting = kb.create_task(conn, title="next", assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=4)
        assert not res.spawned
        assert res.memory_pressure == "low_headroom"
        assert kb.get_task(conn, waiting).status == "ready"


def test_worker_that_closed_its_card_still_holds_the_next_start(
    kanban_home, all_assignees_spawnable, small_vm,
):
    """A worker that completed its card is off the card, and holds its memory until it exits."""
    vm = small_vm(idle_free_mb=kbd.MEMORY_GUARD_MB_PER_WORKER + 400)

    with kbc.connect() as conn:
        first, second = (kb.create_task(conn, title=title, assignee="alice") for title in ("a", "b"))
        res = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=3)
        assert [spawned[0] for spawned in res.spawned] == [first]

        run_id = kb.get_task(conn, first).current_run_id
        assert kb.complete_task(conn, first, summary="done", expected_run_id=run_id)  # the process is still finishing
        assert kb.get_task(conn, first).worker_pid is None and vm.live
        assert vm.room() == 0 and kbd._memory_pressure_level(vm.sample()) == "ok"

        res = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=3)
        assert not res.spawned
        assert res.memory_pressure == "low_headroom"
        assert kb.get_task(conn, second).status == "ready"

        # It exits. Something else holds the memory now, and nothing of ours is left to wait for.
        vm.live.clear()
        vm.idle_free_kib = 400 * 1024
        res = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=3)
        assert [spawned[0] for spawned in res.spawned] == [second]


@pytest.mark.parametrize("idle_free_mb", [700, 400])
def test_low_headroom_is_not_reported_for_a_card_memory_is_not_holding(
    kanban_home, all_assignees_spawnable, small_vm, idle_free_mb,
):
    """An unassigned card could not start with any amount of memory, so memory is not the reason."""
    vm = small_vm(idle_free_mb=idle_free_mb)

    with kbc.connect() as conn:
        runnable = kb.create_task(conn, title="runnable", assignee="alice")
        unassigned = kb.create_task(conn, title="nobody")
        assert kb.get_task(conn, unassigned).status == "ready"

        res = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=3)
        assert [spawned[0] for spawned in res.spawned] == [runnable]
        assert res.memory_pressure is None

        # A second card that could start is held by memory, and that is reported.
        vm.idle_free_kib = (kbd.MEMORY_GUARD_MB_PER_WORKER + 400) * 1024  # 400 MB free beside the worker
        assert kbd._memory_pressure_level(vm.sample()) == "ok"
        held = kb.create_task(conn, title="held", assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=3)
        assert not res.spawned
        assert res.memory_pressure == "low_headroom"
        assert kb.get_task(conn, held).status == "ready"


def test_dispatch_with_room_for_two_starts_both_in_one_tick(
    kanban_home, all_assignees_spawnable, small_vm,
):
    vm = small_vm(idle_free_mb=2 * kbd.MEMORY_GUARD_MB_PER_WORKER + 300)
    assert vm.room() == 2

    with kbc.connect() as conn:
        tasks = [kb.create_task(conn, title=title, assignee="alice") for title in ("a", "b", "c")]
        res = kbd.dispatch_once(conn, spawn_fn=vm.spawn, max_in_progress=3)

        assert len(res.spawned) == 2
        assert _statuses(conn, tasks) == ["ready", "running", "running"]
