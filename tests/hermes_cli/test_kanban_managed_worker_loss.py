"""A lost managed worker must be DISPOSED OF on the board, within one dispatcher tick.

Regression for a card left ``running`` after its managed worker died in the ``worker.adopt``
handshake (claim expired, every recorded pid dead, the owner gateway alive and its admission
settled ``terminal/interrupted``). These tests pin the disposition the dispatcher owes every
lost attempt:

  A1  a killed worker under a live claim is booked ``crashed`` within one tick;
  A2  an elapsed ``claim_expires`` never leaves the card ``running`` after one tick, even
      with no heartbeat and no pid (and even behind a settled owner receipt);
  A3  every such booking increments ``consecutive_failures``, so ``kanban.failure_limit``
      covers this outcome class and the card blocks at the limit.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_owner_recovery
from hermes_cli.process_identity import worker_birth
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_admission, seed_session

NOW = int(time.time())
HOST = kb._claimer_id().split(":", 1)[0]
FINGERPRINT = "6a232414-2dbf-40ab-a534-d9b71db05658:116|4162240"
CLAIM_LAPSED = -1800  # claim_expires_in for a claim that expired half an hour ago


def _absent_pid(base: int = 3_800_000) -> int:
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
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    conn = kbc.connect()
    assert Path(conn.execute("PRAGMA database_list").fetchone()[2]).resolve().is_relative_to(home.resolve())
    ledger = tmp_path / "state.db"
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        seed_session(store, "sess-1", "cli")
        yield _Board(conn, ledger, store)
    conn.close()


class _Board:
    def __init__(self, conn, ledger: Path, store):
        self.conn = conn
        self.ledger = ledger
        self.store = store

    # --- seeding ----------------------------------------------------------------------
    def running(
        self, tid: str = "t_lost", *, worker_pid=None, record_worker_pid: bool = True,
        claim_expires_in: int = 900, heartbeat_age=None, owner: bool = True,
        admission=("terminal", "interrupted"), worker_lost=None, dead_seconds: int = 120,
        owner_pid=None, owner_birth=None,
    ) -> int:
        """A ``running`` card whose managed worker was lost."""
        worker_pid = _absent_pid() if worker_pid is None else int(worker_pid)
        lock = f"{HOST}:{_absent_pid(base=3_900_000)}"
        started = NOW - dead_seconds
        run_id = int(self.conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, claim_lock, claim_expires, "
            "worker_pid, started_at) VALUES (?, 'fan', 'running', ?, ?, ?, ?)",
            (tid, lock, NOW + claim_expires_in, worker_pid if record_worker_pid else None, started),
        ).lastrowid)
        self.conn.execute(
            "INSERT INTO tasks (id, title, assignee, status, created_at, claim_lock, claim_expires, "
            "worker_pid, worker_started_at, last_heartbeat_at, current_run_id, started_at, priority) "
            "VALUES (?, ?, 'fan', 'running', ?, ?, ?, ?, ?, ?, ?, ?, 5)",
            (tid, tid, NOW - 86400, lock, NOW + claim_expires_in,
             worker_pid if record_worker_pid else None,
             FINGERPRINT if record_worker_pid else None,
             (NOW - heartbeat_age) if heartbeat_age is not None else None, run_id, started),
        )
        self.event(tid, run_id, "claimed", {"lock": lock, "expires": NOW + claim_expires_in}, started)
        self.event(tid, run_id, "spawned",
                   {"pid": worker_pid, "started_at": FINGERPRINT} if record_worker_pid else {}, started)
        if owner:
            request_id = f'kanban:["default","{tid}",{run_id}]'
            self.event(tid, run_id, "owner_admitted",
                       {"db": str(self.ledger), "session_id": "sess-1", "pid": owner_pid or _absent_pid(base=3_950_000),
                        "request_id": request_id, "birth": owner_birth}, started + 3)
            if admission:
                seed_admission(self.store, "sess-1", request_id, *admission)
        if worker_lost:
            self.event(tid, run_id, "worker_lost",
                       {"reason": worker_lost, "claim_lock": lock, "run_id": run_id,
                        "pid": worker_pid, "bound": False}, started + 24)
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
        return dict(self.conn.execute("SELECT * FROM task_runs WHERE id = ?", (run_id,)).fetchone())

    def tick(self, *, failure_limit: int | None = None) -> kbd.DispatchResult:
        """One real dispatcher tick: reclaim phase + promotion, no spawn slot."""
        return kbd.dispatch_once(self.conn, max_spawn=0, failure_limit=failure_limit,
                                 stale_timeout_seconds=0)


# --- A1: a killed worker under a LIVE claim is booked crashed within one tick --------------

def test_a_killed_managed_worker_is_disposed_of_within_one_tick(board):
    run_id = board.running("t_killed", claim_expires_in=900, heartbeat_age=30,
                           worker_lost="managed_worker_failed")
    board.tick(failure_limit=2)
    row, run = board.state("t_killed"), board.run(run_id)
    assert row["status"] == "ready"                      # left ``running``
    assert (row["claim_lock"], row["worker_pid"], row["current_run_id"]) == (None, None, None)
    assert run["outcome"] == "crashed"
    assert "managed worker lost: managed_worker_failed" in run["error"]
    assert json.loads(run["metadata"])["attempt_note"] == "managed worker lost: managed_worker_failed"
    assert row["consecutive_failures"] == 1               # A3: the breaker sees it
    assert row["last_failure_error"]


def test_a_killed_managed_worker_blocks_the_card_at_the_failure_limit(board):
    """The breaker covers this class: one loss short of the limit, the next loss blocks.

    ``_account_crashes`` books a plain crash against ``DEFAULT_FAILURE_LIMIT`` (the sweep
    resolves the threshold there rather than against the dispatcher's ``failure_limit``),
    so the card is seeded one failure short of that limit instead of pinning a threshold
    this path never reads.
    """
    board.running("t_killed", claim_expires_in=900, heartbeat_age=30,
                  worker_lost="managed_worker_failed")
    board.conn.execute("UPDATE tasks SET consecutive_failures = ? WHERE id = 't_killed'",
                       (kbd.DEFAULT_FAILURE_LIMIT - 1,))
    board.conn.commit()
    board.tick()
    row = board.state("t_killed")
    assert row["status"] == "blocked"
    assert row["consecutive_failures"] == kbd.DEFAULT_FAILURE_LIMIT
    kinds = [r["kind"] for r in board.conn.execute(
        "SELECT kind FROM task_events WHERE task_id = 't_killed' ORDER BY id")]
    assert "gave_up" in kinds


def test_a_lost_worker_that_exited_cleanly_still_charges_the_breaker(board):
    """rc=0 after a lost managed execution is not a protocol violation: the turn never ran."""
    run_id = board.running("t_clean", claim_expires_in=900, heartbeat_age=30,
                           worker_lost="managed_worker_failed")
    # The worker's own exit trailer says rc=0 (the CLI's epilogue after a lost turn).
    log = kb.worker_log_path("t_clean")
    log.parent.mkdir(parents=True, exist_ok=True)
    from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER
    log.write_text(f"I fixed the protocol violation from the last run.\n{KANBAN_WORKER_EXIT_TRAILER}0\n",
                   encoding="utf-8")
    board.tick(failure_limit=2)
    run = board.run(run_id)
    assert run["outcome"] == "crashed"
    assert "managed worker lost" in run["error"]
    assert run["error"].startswith("pid ") and "exited cleanly after its managed worker was lost." in run["error"]
    assert "I fixed the protocol violation" in run["error"]  # the worker's own output is kept
    assert run["error"].index("[managed worker lost") < run["error"].index("Worker's last output")
    assert "without kanban_complete" not in run["error"]
    assert board.state("t_clean")["consecutive_failures"] == 1
    # Not a protocol violation as well: one loss is charged to one budget.
    assert "protocol_violation" not in json.loads(run["metadata"] or "{}")
    kinds = [r[0] for r in board.conn.execute(
        "SELECT kind FROM task_events WHERE task_id='t_clean' AND run_id=?", (run_id,))]
    assert "protocol_violation" not in kinds and "crashed" in kinds
    assert kbd._protocol_violation_streak(board.conn, "t_clean") == 0


def test_a_crash_whose_output_quotes_protocol_violation_is_not_one(board):
    """The streak's text match reads our own error head, never the worker's quoted output."""
    run_id = board.running("t_quote", claim_expires_in=900, heartbeat_age=30, owner=False)
    log = kb.worker_log_path("t_quote")
    log.parent.mkdir(parents=True, exist_ok=True)
    from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER
    log.write_text(f"Retrying after the earlier protocol violation.\n{KANBAN_WORKER_EXIT_TRAILER}1\n",
                   encoding="utf-8")
    board.tick(failure_limit=5)
    run = board.run(run_id)
    assert run["outcome"] == "crashed" and "protocol violation" in run["error"]
    assert kbd._protocol_violation_streak(board.conn, "t_quote") == 0


def test_crash_charge_survives_dispatcher_interruption(board):
    tid = "t_interrupted_sweep"
    run_id = board.running(tid, owner=False)
    db_path = kb.kanban_db_path()
    child = subprocess.run(
        [sys.executable, "-c", """
import os
import sys
from pathlib import Path
from hermes_cli import kanban_db_connect as kbc, kanban_db_dispatch as kbd

kbd._account_crashes = lambda *_: os._exit(73)
with kbc.connect_closing(Path(sys.argv[1])) as conn:
    kbd.detect_crashed_workers(conn)
""", str(db_path)],
        check=False,
        timeout=30,
    )
    assert child.returncode == 73

    with kbc.connect_closing(db_path) as conn:
        reopened = _Board(conn, board.ledger, board.store)
        task, run = reopened.state(tid), reopened.run(run_id)
        # The interrupted transaction rolled back the release and run close too.
        assert (task["status"], task["consecutive_failures"], task["current_run_id"]) == (
            "running", 0, run_id,
        )
        assert (run["status"], run["ended_at"]) == ("running", None)

        for _ in range(2):
            reopened.tick(failure_limit=2)
            task, run = reopened.state(tid), reopened.run(run_id)
            assert (task["status"], task["consecutive_failures"]) == ("ready", 1)
            assert run["outcome"] == "crashed"
            assert conn.execute(
                "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'crashed'",
                (tid,),
            ).fetchone()[0] == 1


def test_crash_charge_blocks_before_another_dispatcher_can_claim(board, monkeypatch):
    tid = "t_competing_sweep"
    run_id = board.running(tid, owner=False)
    board.conn.execute(
        "UPDATE tasks SET consecutive_failures = 1, max_retries = 2 WHERE id = ?", (tid,),
    )
    board.conn.commit()
    account_crashes = kbd._account_crashes
    attempts = []

    def compete_before_accounting(conn, crash_details):
        with kbc.connect_closing(kb.kanban_db_path()) as other:
            other.execute("PRAGMA busy_timeout = 10")
            pid = os.getpid()
            try:
                task = kb.claim_task(other, tid, claimer=f"{HOST}:{pid}")
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
                task = None
            attempts.append(task)
            if task is not None:
                kbd._set_worker_pid(other, tid, pid, run_id=task.current_run_id,
                                    claim_lock=task.claim_lock)
        return account_crashes(conn, crash_details)

    monkeypatch.setattr(kbd, "_account_crashes", compete_before_accounting)
    assert kbd.detect_crashed_workers(board.conn) == [tid]
    task = board.state(tid)
    assert (task["status"], task["consecutive_failures"]) == ("blocked", 2)
    assert (task["current_run_id"], task["claim_lock"], task["worker_pid"]) == (None, None, None)
    assert board.run(run_id)["outcome"] == "crashed"
    assert board.conn.execute(
        "SELECT COUNT(*) FROM task_runs WHERE task_id = ? AND ended_at IS NULL", (tid,),
    ).fetchone()[0] == 0
    assert attempts == [None]


# --- A2: an elapsed claim lock is never "still running" after one tick ---------------------

@pytest.mark.parametrize("shape, error", [
    (dict(record_worker_pid=False, owner=False), "stale_lock="),
    (dict(record_worker_pid=False, owner=True), "owner admission settled interrupted"),
    (dict(owner=False), "stale_lock="),
    (dict(owner=True, worker_lost="managed_worker_failed"), "managed worker lost: managed_worker_failed"),
], ids=["no-pid", "no-pid-receipt", "dead-pid", "dead-pid-lost"])
def test_an_elapsed_claim_never_stays_running_after_one_tick(board, shape, error):
    run_id = board.running("t_lapsed", claim_expires_in=CLAIM_LAPSED, heartbeat_age=None, **shape)
    board.tick(failure_limit=2)
    row, run = board.state("t_lapsed"), board.run(run_id)
    assert row["status"] == "ready"
    assert run["outcome"] == "reclaimed"
    assert error in run["error"]
    assert row["consecutive_failures"] == 1


def test_a_settled_receipt_with_a_live_gateway_owner_no_longer_holds_the_claim(board):
    """The fence itself: a live owner PROCESS is not a live ATTEMPT."""
    import os
    board.running("t_gateway", claim_expires_in=CLAIM_LAPSED, owner=True, owner_pid=os.getpid(),
                  admission=("terminal", "interrupted"))
    assert kanban_owner_recovery.owner_reclaim_paused(board.conn, "t_gateway") is True
    assert kanban_owner_recovery.owner_attempt_provably_over(board.conn, "t_gateway") is True
    board.tick(failure_limit=2)
    assert board.state("t_gateway")["status"] == "ready"


# --- the reclaim's kill step: an absent pid is gone, not "survived" -----------------------

@pytest.mark.parametrize("live", [False, True], ids=["absent-pid", "live-pid"])
def test_a_refused_signal_reads_the_pid_not_the_error(board, live):
    """A bare OSError from the kill (Windows reports an absent pid as error 87) is a success only
    when the pid is really gone; a live worker that refuses the signal is not terminated."""
    import os
    pid = os.getpid() if live else _absent_pid(base=3_970_000)

    def refusing_kill(pid, sig):
        raise OSError(87, "The parameter is incorrect")

    info = kbd._terminate_reclaimed_worker(pid, f"{HOST}:{_absent_pid(base=3_980_000)}",
                                           started_at=kbd._process_fingerprint(pid) if live else None,
                                           signal_fn=refusing_kill)
    assert info["terminated"] is (not live)


# --- D1: the OWNER writes the loss where the dispatcher can read it -----------------------
# ``worker.adopt`` precedes ``bind_worker_context``, so a worker that dies in the handshake
# writes neither ``worker_bound`` nor ``worker_result``: without this event the run learns
# nothing about its own loss and the dispatcher can only guess from a dead pid.

def _owner_policy(board, tid, run_id):
    from types import SimpleNamespace
    row = board.state(tid)
    return SimpleNamespace(kanban_json=json.dumps({
        "task_id": tid, "db": str(kb.kanban_db_path()), "run_id": run_id,
        "claim_lock": row["claim_lock"], "board": None,
    }))


@pytest.mark.asyncio
async def test_the_owner_records_the_loss_on_the_board_and_one_tick_disposes_of_it(board):
    """Through the gateway's loss handler: a Stop, a superseded generation or a cancellation
    records nothing; a real loss leaves one worker_lost event that the next tick books."""
    import asyncio
    from types import SimpleNamespace
    from gateway.session_managed_worker import _record_lost_attempt
    run_id = board.running("t_owner", claim_expires_in=900, heartbeat_age=30)
    policy = _owner_policy(board, "t_owner", run_id)
    authority = SimpleNamespace()
    for exc, reason in [(RuntimeError(), "managed_worker_stopped"), (RuntimeError(), "stale_generation"),
                        (asyncio.CancelledError(), "CancelledError"),
                        (RuntimeError(), "managed_worker_failed")]:
        recording = _record_lost_attempt(authority, policy, exc, reason, None)
        if recording is not None:
            await recording
    events = [json.loads(r[0]) for r in board.conn.execute(
        "SELECT payload FROM task_events WHERE task_id='t_owner' AND kind='worker_lost'")]
    assert [e["reason"] for e in events] == ["managed_worker_failed"]

    board.tick(failure_limit=2)
    run = board.run(run_id)
    assert run["outcome"] == "crashed"
    assert "managed worker lost: managed_worker_failed" in run["error"]
    assert board.state("t_owner")["consecutive_failures"] == 1


def test_a_loss_recorded_against_a_superseded_run_is_dropped(board):
    """The owner's note is run-scoped: it may never be evidence about a LATER attempt."""
    from gateway.session_kanban import record_worker_loss
    run_id = board.running("t_stale", claim_expires_in=900, heartbeat_age=30)
    policy = _owner_policy(board, "t_stale", run_id)

    def count():
        return board.conn.execute(
            "SELECT count(*) FROM task_events WHERE task_id='t_stale' AND kind='worker_lost'").fetchone()[0]
    record_worker_loss(policy, "managed_worker_failed", pid=1234, bound=False)
    assert count() == 1
    board.conn.execute("UPDATE tasks SET status='ready', current_run_id=NULL WHERE id='t_stale'")
    board.conn.commit()
    record_worker_loss(policy, "managed_worker_failed", pid=1234, bound=False)
    assert count() == 1


# --- one owner restart is one cause, not N systemic card failures ---------------------------
# Managed workers are children of their owner (normally the gateway), so an owner stop/restart
# ends all of its bound runs in the same tick with the same error. ``_account_crashes`` read
# ">= 3 identical fingerprints" as a systemic card failure and blocked each card at its FIRST
# failure, sticky. Owner-gone runs still charge their own breaker (A3) but skip the fast-trip.

_CARDS = ("t_a", "t_b", "t_c")


def _gave_up(board, tid):
    return [json.loads(r[0]) for r in board.conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'gave_up'", (tid,))]


def test_an_owner_restart_ending_three_runs_does_not_sticky_block_them(board):
    for tid in _CARDS:
        board.running(tid)  # the receipt's owner pid is gone: the gateway went away
    board.tick(failure_limit=2)
    for tid in _CARDS:
        row = board.state(tid)
        assert row["status"] == "ready", (tid, row["status"], row["last_failure_error"])
        assert row["consecutive_failures"] == 1  # A3: still charged
        assert _gave_up(board, tid) == []
    crashed = board.conn.execute("SELECT payload FROM task_events WHERE task_id = 't_a' AND kind = 'crashed'").fetchone()
    payload = json.loads(crashed[0])
    assert payload["owner_gone"] is True
    assert payload["owner_exit_ended_run"] is True


def test_the_same_error_under_a_live_owner_still_trips_as_systemic(board):
    import os
    for tid in _CARDS:
        board.running(tid, owner_pid=os.getpid())  # owner alive: the cards themselves failed alike
    board.tick(failure_limit=2)
    for tid in _CARDS:
        assert board.state(tid)["status"] == "blocked"
        assert _gave_up(board, tid)[0]["sticky"] is True


def test_owner_gone_runs_still_block_at_the_failure_limit(board):
    for tid in _CARDS:
        board.running(tid)
        board.conn.execute("UPDATE tasks SET consecutive_failures = 1 WHERE id = ?", (tid,))
    board.conn.commit()
    board.tick(failure_limit=2)
    for tid in _CARDS:
        row = board.state(tid)
        assert row["status"] == "blocked" and row["consecutive_failures"] == 2
        assert "sticky" not in _gave_up(board, tid)[0]


def test_a_mixed_tick_trips_only_the_live_owner_cards(board):
    import os
    for tid in ("t_x", "t_y"):
        board.running(tid)  # owner gone
    for tid in _CARDS:
        board.running(tid, owner_pid=os.getpid())  # same error under a live owner
    board.tick(failure_limit=2)
    assert all(board.state(tid)["status"] == "blocked" for tid in _CARDS)
    for tid in ("t_x", "t_y"):
        assert board.state(tid)["status"] == "ready" and _gave_up(board, tid) == []


def test_a_recycled_owner_pid_reads_as_owner_gone(board):
    import os
    for tid in _CARDS:
        board.running(tid, owner_pid=os.getpid())  # the pid is live, but it is not the admitting owner
    board.conn.execute("UPDATE task_events SET payload = json_set(payload, '$.birth', 1.0) WHERE kind = 'owner_admitted'")
    board.conn.commit()
    board.tick(failure_limit=2)
    for tid in _CARDS:
        assert board.state(tid)["status"] == "ready" and _gave_up(board, tid) == []



def _loss_writer(pipe, stopping):
    from gateway.session_kanban import record_worker_loss

    with pipe:
        for context, pid in pipe.recv():
            record_worker_loss(SimpleNamespace(kanban_json=json.dumps(context)),
                               "managed_worker_failed", pid=pid, bound=False, owner_stopping=stopping)
        pipe.send("committed")
        assert pipe.recv() == "exit"


@contextmanager
def _writing_owner(*, stopping=False):
    ctx = multiprocessing.get_context("spawn")
    pipe, child = ctx.Pipe()
    with pipe, child:
        owner = ctx.Process(target=_loss_writer, args=(child, stopping))
        owner.start()
        child.close()
        try:
            yield owner, pipe
        finally:
            if owner.is_alive():
                owner.kill()
            owner.join(timeout=30)
            assert not owner.is_alive()
            owner.close()


def _record_three_losses(board, owner, pipe, *, prior_owner=False):
    birth = worker_birth(psutil.Process(owner.pid))
    if prior_owner:
        birth -= 1  # the current writer inherited a run admitted by a previous occupant of its PID
    db_path = board.conn.execute("PRAGMA database_list").fetchone()[2]
    pid = _absent_pid()
    losses = []
    for tid in _CARDS:
        run_id = board.running(tid, worker_pid=pid, owner_pid=owner.pid, owner_birth=birth)
        losses.append((dict(db=db_path, task_id=tid, run_id=run_id,
                            claim_lock=board.state(tid)["claim_lock"]), pid))
        pid = _absent_pid(pid + 1)
    pipe.send(losses)
    assert pipe.poll(30), "owner did not acknowledge the loss writes"
    assert pipe.recv() == "committed"
    assert board.conn.execute("SELECT COUNT(*) FROM task_events WHERE kind = 'worker_lost'").fetchone()[0] == len(_CARDS)
    assert owner.is_alive()


def _exit_owner(owner, pipe):
    pipe.send("exit")
    owner.join(timeout=30)
    assert owner.exitcode == 0


def _crashed_payload(board, tid):
    row = board.conn.execute(
        "SELECT run_id, payload FROM task_events WHERE task_id = ? AND kind = 'crashed'", (tid,),
    ).fetchone()
    payload = json.loads(row["payload"])
    metadata = json.loads(board.run(row["run_id"])["metadata"])
    assert metadata.get("owner_exit_ended_run") == payload.get("owner_exit_ended_run")
    return payload


@pytest.mark.parametrize("owner_exits", [False, True], ids=["alive", "exited"])
def test_independent_losses_trip_the_breaker_even_if_the_owner_later_exits(board, owner_exits):
    with _writing_owner() as (owner, pipe):
        _record_three_losses(board, owner, pipe)
        if owner_exits:
            _exit_owner(owner, pipe)
        board.tick(failure_limit=2)

    outcomes = []
    for tid in _CARDS:
        payload = _crashed_payload(board, tid)
        outcomes.append((board.state(tid)["status"], payload.get("owner_gone", False),
                         [event.get("sticky") for event in _gave_up(board, tid)]))
        assert "owner_exit_ended_run" not in payload
    assert outcomes == [("blocked", owner_exits, [True])] * len(_CARDS)


@pytest.mark.parametrize("loss", ["stopping", "successor", "legacy"])
def test_unproven_independent_losses_under_a_gone_owner_only_charge_each_card(board, loss):
    if loss == "legacy":
        for tid in _CARDS:
            board.running(tid, worker_lost="managed_worker_failed", owner_birth=1.0)
    else:
        with _writing_owner(stopping=loss == "stopping") as (owner, pipe):
            _record_three_losses(board, owner, pipe, prior_owner=loss == "successor")
            _exit_owner(owner, pipe)
    board.tick(failure_limit=2)
    for tid in _CARDS:
        row = board.state(tid)
        assert (row["status"], row["consecutive_failures"]) == ("ready", 1)
        assert _gave_up(board, tid) == []
        payload = _crashed_payload(board, tid)
        assert payload["owner_gone"] is True
        assert payload["owner_exit_ended_run"] is True


@pytest.mark.parametrize("retiring, draining", [(False, False), (True, False), (False, True)])
def test_record_lost_attempt_snapshots_owner_stopping_on_the_event_loop(monkeypatch, retiring, draining):
    from gateway import session_kanban, session_managed_worker, session_runtime_workers

    recorded = []
    monkeypatch.setattr(session_kanban, "record_worker_loss", lambda *a, **kw: recorded.append(kw))
    monkeypatch.setattr(session_runtime_workers, "persist_work_count", lambda _: None)
    authority = SimpleNamespace(retiring=retiring, runner=SimpleNamespace(_draining=draining))
    policy = SimpleNamespace(kanban_json="{}")

    async def record():
        write = session_managed_worker._record_lost_attempt(authority, policy, None, "managed_worker_failed", None)
        # Change both flags before the scheduled thread has a chance to start.
        authority.retiring = authority.runner._draining = not (retiring or draining)
        await asyncio.wait_for(write, timeout=30)

    asyncio.run(record())
    assert [kwargs["owner_stopping"] for kwargs in recorded] == [retiring or draining]


def test_worker_loss_is_recorded_without_birth_when_identity_lookup_fails(board, monkeypatch):
    from gateway import session_kanban
    from hermes_cli import process_identity

    def unreadable(_proc):
        raise psutil.AccessDenied()

    monkeypatch.setattr(process_identity, "worker_birth", unreadable)
    run_id = board.running()
    row = board.state("t_lost")
    context = dict(db=board.conn.execute("PRAGMA database_list").fetchone()[2], task_id=row["id"],
                   claim_lock=row["claim_lock"], run_id=run_id)
    session_kanban.record_worker_loss(SimpleNamespace(kanban_json=json.dumps(context)), "managed_worker_failed")
    event = board.conn.execute("SELECT payload FROM task_events WHERE kind = 'worker_lost'").fetchone()
    payload = json.loads(event[0])
    assert payload["reason"] == "managed_worker_failed"
    assert payload["owner"]["birth"] is None
    assert payload["owner_stopping"] is False
