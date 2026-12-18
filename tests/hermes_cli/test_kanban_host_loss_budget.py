"""A Kanban card turn lost to a planned gateway stop does not spend the card's failure budget.

A gateway restart or shutdown stops every card turn its owner runs. When the owner noted that
stop on the card's run (``owner_stop``, cause ``gateway_restart`` / ``gateway_shutdown``), the
dispatcher books the loss as a host loss: ``consecutive_failures`` does not move and the loss
never makes a wave of stopped cards "systemic". Anything the owner did not note (a crash, an
out-of-memory kill, a note for another claim) counts as before.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import psutil
import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_admission, seed_session

HOST = kb._claimer_id().split(":", 1)[0]
FINGERPRINT = "6a232414-2dbf-40ab-a534-d9b71db05658:116|4162240"
INTERRUPTED_EXIT = 130  # the exit code of a turn the owner interrupted (hermes_cli/turn_exit.py)


def _absent_pid(base: int) -> int:
    pid = base
    while psutil.pid_exists(pid):
        pid += 1
    return pid


@pytest.fixture
def board(tmp_path, monkeypatch):
    """An isolated HERMES_HOME board plus the owner ledger a receipt points at."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kbd, "_recent_worker_exits", {})  # reap-registry entries do not leak between cases
    kb.init_db()
    conn = kbc.connect()
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        seed_session(store, "sess-1", "cli")
        yield _Board(conn, tmp_path / "state.db", store)
    conn.close()


class _Board:
    def __init__(self, conn, ledger: Path, store):
        self.conn, self.ledger, self.store = conn, ledger, store
        self._next_pid = 3_800_000

    def _pid(self) -> int:
        self._next_pid = _absent_pid(self._next_pid + 1)
        return self._next_pid

    # --- seeding ----------------------------------------------------------------------
    def running(self, tid: str, **loss) -> int:
        """A ``running`` card whose first run was lost as ``loss`` describes."""
        self.conn.execute(
            "INSERT INTO tasks (id, title, assignee, status, created_at, priority) "
            "VALUES (?, ?, 'fan', 'ready', ?, 5)", (tid, tid, int(time.time()) - 86400))
        return self.rerun(tid, **loss)

    def rerun(self, tid: str, *, bound: bool = True, owner: bool = True, stop: str | None = None,
              stop_claim: str | None = None, lost: str | None = None, killed: bool = False,
              claim_expires_in: int = 900) -> int:
        """A new run of ``tid``, back to ``running`` under a new claim, then lost.

        ``bound``: the owner's interpreter bound the run and exited interrupted (exit 130).
        ``stop``: the owner's ``owner_stop`` note (under ``stop_claim``, default this claim).
        ``lost``: the owner's ``worker_lost`` reason. ``killed``: the dispatcher reaped its own
        worker on signal 9 (an out-of-memory kill). Every pid is dead.
        """
        now = int(time.time())
        started = now - 120
        worker_pid, lock = self._pid(), f"{HOST}:{self._pid()}"
        run_id = int(self.conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, claim_lock, claim_expires, worker_pid, started_at) "
            "VALUES (?, 'fan', 'running', ?, ?, ?, ?)", (tid, lock, now + claim_expires_in, worker_pid, started),
        ).lastrowid)
        self.conn.execute(
            "UPDATE tasks SET status='running', claim_lock=?, claim_expires=?, worker_pid=?, "
            "worker_started_at=?, current_run_id=?, started_at=? WHERE id=?",
            (lock, now + claim_expires_in, worker_pid, FINGERPRINT, run_id, started, tid))
        self.event(tid, run_id, "claimed", {"lock": lock, "expires": now + claim_expires_in}, started)
        self.event(tid, run_id, "spawned", {"pid": worker_pid, "started_at": FINGERPRINT}, started)
        if owner:
            request_id = f'kanban:["default","{tid}",{run_id}]'
            self.event(tid, run_id, "owner_admitted",
                       {"db": str(self.ledger), "session_id": "sess-1", "pid": self._pid(),
                        "request_id": request_id}, started + 3)
            seed_admission(self.store, "sess-1", request_id, "terminal", "interrupted")
        if bound:
            interpreter = self._pid()
            self.event(tid, run_id, "worker_bound",
                       {"pid": interpreter, "claim_lock": lock, "started_at": FINGERPRINT}, started + 4)
            self.event(tid, run_id, "worker_result",
                       {"pid": interpreter, "claim_lock": lock, "exit_code": INTERRUPTED_EXIT,
                        "last_output": ""}, started + 60)
        if stop:
            self.event(tid, run_id, "owner_stop",
                       {"cause": stop, "claim_lock": stop_claim or lock, "run_id": run_id}, started + 61)
        if lost:
            self.event(tid, run_id, "worker_lost",
                       {"reason": lost, "claim_lock": lock, "run_id": run_id, "pid": worker_pid,
                        "bound": False}, started + 24)
        if killed:
            kbd._record_worker_exit(worker_pid, 9)
        self.conn.commit()
        return run_id

    def event(self, tid: str, run: int, kind: str, payload: dict, ts: int) -> None:
        self.conn.execute(
            "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
            "VALUES (?, ?, ?, ?, ?)", (tid, run, kind, json.dumps(payload), ts))

    # --- reading ---------------------------------------------------------------------
    def state(self, tid: str) -> dict:
        return dict(self.conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone())

    def run(self, run_id: int) -> dict:
        row = dict(self.conn.execute("SELECT * FROM task_runs WHERE id = ?", (run_id,)).fetchone())
        row["metadata"] = json.loads(row["metadata"] or "{}")
        return row

    def tick(self) -> None:
        """One real dispatcher tick: reclaim phase + promotion, no spawn slot."""
        kbd.dispatch_once(self.conn, max_spawn=0, stale_timeout_seconds=0)


# --- cases -------------------------------------------------------------------------------

def _bound_restart(board, monkeypatch):
    run_id = board.running("t", stop="gateway_restart")
    board.tick()
    row, run = board.state("t"), board.run(run_id)
    assert row["consecutive_failures"] == 0
    assert row["status"] == "ready"
    assert run["outcome"] == "crashed"
    assert run["metadata"]["host_loss"] == "gateway_restart"


def _bound_no_note(board, monkeypatch):
    board.running("t")
    board.tick()
    assert board.state("t")["consecutive_failures"] == 1


def _unbound_ttl(board, monkeypatch):
    run_id = board.running("t", bound=False, claim_expires_in=-1800, stop="gateway_shutdown")
    board.tick()
    row, run = board.state("t"), board.run(run_id)
    assert run["outcome"] == "reclaimed"
    assert row["consecutive_failures"] == 0
    assert run["metadata"]["host_loss"] == "gateway_shutdown"


def _restart_wave(board, monkeypatch):
    cards = ["t1", "t2", "t3"]
    for tid in cards:
        board.running(tid, stop="gateway_restart")
    board.tick()
    states = {tid: (board.state(tid)["status"], board.state(tid)["consecutive_failures"]) for tid in cards}
    assert states == {tid: ("ready", 0) for tid in cards}


def _wrong_claim(board, monkeypatch):
    board.running("t", stop="gateway_restart", stop_claim=f"{HOST}:1")
    board.tick()
    assert board.state("t")["consecutive_failures"] == 1


def _spacing(board, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    run_id = board.running("t", stop="gateway_restart")
    board.tick()
    assert kbd.check_respawn_guard(board.conn, "t") == "infrastructure_cooldown"
    board.conn.execute("UPDATE task_runs SET ended_at = ended_at - 301 WHERE id = ?", (run_id,))
    board.conn.commit()
    assert kbd.check_respawn_guard(board.conn, "t") is None


def _lose(board, tid, n, *, last_trips=False):
    """``n`` more noted restart losses of ``tid``, one tick each. Each leaves the card ready,
    except the last one when ``last_trips``."""
    for i in range(n):
        if board.conn.execute("SELECT 1 FROM tasks WHERE id = ?", (tid,)).fetchone():
            board.rerun(tid, stop="gateway_restart")
        else:
            board.running(tid, stop="gateway_restart")
        board.tick()
        if not (last_trips and i == n - 1):
            assert board.state(tid)["status"] == "ready", f"loss {i + 1} of {n}"


def _closed_run(board, tid, outcome):
    now = int(time.time())
    board.conn.execute(
        "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at) "
        "VALUES (?, 'fan', ?, ?, ?, ?)", (tid, outcome, outcome, now - 60, now))
    board.conn.commit()


def _gave_up(board, tid) -> dict:
    (payload,) = [json.loads(r[0]) for r in board.conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'gave_up'", (tid,))]
    return payload


def _self_restart_cap(board, monkeypatch):
    """A card whose own work keeps restarting its gateway still parks, at the streak cap."""
    _lose(board, "t", 3, last_trips=True)
    assert board.state("t")["status"] == "blocked"
    gave_up = _gave_up(board, "t")
    assert (gave_up["host_losses"], gave_up["host_loss_limit"], gave_up["sticky"]) == (3, 3, True)


def _cap_rate_limited_neutral(board, monkeypatch):
    _lose(board, "t", 2)
    _closed_run(board, "t", "rate_limited")
    _lose(board, "t", 1, last_trips=True)
    assert board.state("t")["status"] == "blocked"


def _cap_completed_resets(board, monkeypatch):
    _lose(board, "t", 2)
    _closed_run(board, "t", "completed")
    _lose(board, "t", 1)
    assert board.state("t")["status"] != "blocked"


def _cap_unblock_resets(board, monkeypatch):
    _lose(board, "t", 3, last_trips=True)
    assert board.state("t")["status"] == "blocked"
    # Older losses and the unblock sit in earlier seconds, so only the bound separates them.
    board.conn.execute("UPDATE task_runs SET ended_at = ended_at - 20 WHERE task_id = 't'")
    board.conn.commit()
    assert kb.unblock_task(board.conn, "t")
    board.conn.execute("UPDATE task_events SET created_at = created_at - 10 WHERE task_id = 't' AND kind = 'unblocked'")
    board.conn.commit()
    _lose(board, "t", 3, last_trips=True)  # losses after the unblock still count: the 3rd trips again
    assert board.state("t")["status"] == "blocked"


def _owner_crash(board, monkeypatch):
    """The owner itself died (crash, SIGKILL): it noted nothing, so the loss is the card's."""
    for i in range(kbd.DEFAULT_FAILURE_LIMIT):
        (board.rerun if i else board.running)("t", bound=False, lost="managed_worker_failed")
        board.tick()
    row = board.state("t")
    assert (row["status"], row["consecutive_failures"]) == ("blocked", kbd.DEFAULT_FAILURE_LIMIT)


def _oom_kill(board, monkeypatch):
    """An out-of-memory kill (signal 9) of the card's own worker still counts."""
    for i in range(kbd.DEFAULT_FAILURE_LIMIT):
        (board.rerun if i else board.running)("t", bound=False, owner=False, killed=True)
        board.tick()
    row = board.state("t")
    assert (row["status"], row["consecutive_failures"]) == ("blocked", kbd.DEFAULT_FAILURE_LIMIT)


CASES = {
    "bound-restart": _bound_restart,
    "bound-no-note": _bound_no_note,
    "unbound-ttl": _unbound_ttl,
    "restart-wave": _restart_wave,
    "wrong-claim": _wrong_claim,
    "spacing": _spacing,
    "self-restart-cap": _self_restart_cap,
    "cap-rate-limited-neutral": _cap_rate_limited_neutral,
    "cap-completed-resets": _cap_completed_resets,
    "cap-unblock-resets": _cap_unblock_resets,
    "owner-crash": _owner_crash,
    "oom-kill": _oom_kill,
}


@pytest.mark.parametrize("case", list(CASES))
def test_host_loss_booking(board, monkeypatch, case):
    CASES[case](board, monkeypatch)
