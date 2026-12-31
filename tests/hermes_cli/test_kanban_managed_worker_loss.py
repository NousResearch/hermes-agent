"""A lost managed worker must be DISPOSED OF on the board, within one dispatcher tick.

Regression for a card left ``running`` after its managed worker died in the ``worker.adopt``
handshake (claim expired, every recorded pid dead, the owner gateway alive and its admission
settled ``terminal/interrupted``). These tests pin the disposition the dispatcher owes every
lost attempt:

  A1  a killed worker under a live claim is booked ``crashed`` within one tick;
  A2  an elapsed ``claim_expires`` never leaves the card ``running`` after one tick, even
      with no heartbeat and no pid (and even behind a settled owner receipt);
  A3  every such booking increments ``consecutive_failures``, so ``kanban.failure_limit``
      covers this outcome class and the card blocks at the limit;
  A4  except when the gateway's own stop or death ended the attempt (#171827).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from hermes_cli import gateway_client, kanban_owner_recovery, kanban_worker_client
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.gateway_client import GatewayClientError, GatewayRPCError
from persistence.core.errors import AuthorityRefusal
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
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    conn = kbc.connect()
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
        owner_pid=None,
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
                        "request_id": request_id}, started + 3)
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


# --- A2: an elapsed claim lock is never "still running" after one tick ---------------------

@pytest.mark.parametrize("shape, error, failures", [
    (dict(record_worker_pid=False, owner=False), "stale_lock=", 1),
    (dict(record_worker_pid=False, owner=True), "owner admission settled interrupted", 0),
    (dict(owner=False), "stale_lock=", 1),
    (dict(owner=True, worker_lost="managed_worker_failed"), "managed worker lost: managed_worker_failed", 1),
], ids=["no-pid", "no-pid-receipt", "dead-pid", "dead-pid-lost"])
def test_an_elapsed_claim_never_stays_running_after_one_tick(board, shape, error, failures):
    run_id = board.running("t_lapsed", claim_expires_in=CLAIM_LAPSED, heartbeat_age=None, **shape)
    board.tick(failure_limit=2)
    row, run = board.state("t_lapsed"), board.run(run_id)
    assert row["status"] == "ready"
    assert run["outcome"] == "reclaimed"
    assert error in run["error"]
    assert row["consecutive_failures"] == failures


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


# --- A4: a gateway stop or loss ends the attempt without spending a retry (#171827) ---------

STOP = "Gateway restarting"
GONE = _absent_pid(base=3_950_000)


def attempt(board, tid, *, gateway=GONE, admitted=True, bound=True, result=None, loss=None,
            settled="interrupted", cause=None, claimed_by=FINGERPRINT, expired=False) -> int:
    """Claim ``tid`` again and leave what its worker and ``gateway`` had recorded when both were gone."""
    if kb.get_task(board.conn, tid) is None:
        board.conn.execute("INSERT INTO tasks (id, title, assignee, status, created_at) "
                           "VALUES (?, ?, 'fan', 'ready', ?)", (tid, tid, NOW - 86400))
        board.conn.commit()
    claim = kb.claim_review_task if board.state(tid)["status"] == "review" else kb.claim_task
    run_id, lock = claim(board.conn, tid).current_run_id, f"{HOST}:{gateway}"
    board.conn.execute(
        "UPDATE tasks SET worker_pid=?, worker_started_at=?, claim_lock=?, claim_expires=? WHERE id=?",
        (_absent_pid(), FINGERPRINT, lock, NOW + (CLAIM_LAPSED if expired else 900), tid))
    if claimed_by:
        board.conn.execute("UPDATE task_events SET payload=json_set(payload, '$.gateway', ?) "
                           "WHERE run_id=? AND kind='claimed'", (claimed_by, run_id))
    session, request, worker = f"owner-{run_id}", f'kanban:["default","{tid}",{run_id}]', _absent_pid(3_700_000)
    if admitted:
        board.event(tid, run_id, "owner_admitted", {
            "db": str(board.ledger), "session_id": session, "request_id": request, "pid": gateway}, NOW)
        seed_session(board.store, session, "cli")
        if cause is None:
            seed_admission(board.store, session, request, *(("terminal", settled) if settled else ("started",)))
        else:
            admissions, epoch = board.store.admissions, board.store.runtime.begin_epoch(instance_id=session)
            admissions.admit(epoch=epoch, principal_id="seed", session_id=session, request_id=request,
                             payload={"text": "work"})
            turn = admissions.claim(epoch=epoch, session_id=session)
            admissions.settle(epoch=epoch, admission_id=turn.admission_id, generation=turn.generation,
                              outcome="interrupted", result={"result": {"interrupt_message": cause}, "usage": {}})
        if bound:
            board.event(tid, run_id, "worker_bound",
                        {"pid": worker, "claim_lock": lock, "started_at": FINGERPRINT}, NOW)
    if result is not None:
        board.event(tid, run_id, "worker_result", {"pid": worker, "claim_lock": lock, "exit_code": result}, NOW)
    if loss is not None:
        board.event(tid, run_id, "worker_lost", {"reason": "EOFError", "claim_lock": lock, **loss}, NOW)
    board.conn.commit()
    return run_id


@pytest.mark.parametrize("shape", [
    dict(cause=STOP, result=130),
    dict(cause=STOP, result=130, gateway=os.getpid()),
    dict(cause=STOP, result=130, expired=True),
    dict(),
    dict(settled=None),
    dict(bound=False),
    dict(bound=False, expired=True),
    dict(loss={"gateway_stopping": True}, settled=None, gateway=os.getpid()),
    dict(admitted=False),
    dict(admitted=False, expired=True),
], ids=["stopped", "stopped-gateway-still-exiting", "stopped-expired", "killed", "killed-not-settled-yet",
        "killed-before-the-worker-started", "same-expired", "worker-died-first", "killed-before-admission",
        "same-expired-claim"])
def test_a_gateway_restart_spends_no_retry(board, shape):
    """The report's example: a running card goes 0, 1, 2 failures and is blocked after two restarts."""
    for count in (1, 2):
        run_id = attempt(board, "t_mid", **shape)
        board.tick(failure_limit=2)
        row, run = board.state("t_mid"), board.run(run_id)
        assert (row["status"], row["consecutive_failures"]) == ("ready", 0)
        assert run["outcome"] == "reclaimed" and row["last_failure_error"] == run["error"]
        assert json.loads(run["metadata"])["gateway_interruptions"] == count


@pytest.mark.parametrize("shape, outcome, failures", [
    (dict(result=1), "crashed", 1),
    (dict(result=0), "crashed", 0),   # protocol violation: has its own budget
    (dict(result=75), "rate_limited", 0),
    (dict(loss={}), "crashed", 1),
    (dict(cause="Stop requested", result=130), "crashed", 1),
    (dict(result=130, gateway=os.getpid()), "crashed", 1),
    (dict(settled="failed"), "crashed", 1),
    (dict(admitted=False, claimed_by=None), "crashed", 1),
], ids=["worker-failed", "silent-exit", "quota", "worker-lost", "person-stopped-it", "gateway-alive",
        "turn-failed", "one-shot-dispatch"])
def test_a_worker_that_ended_by_itself_keeps_its_own_accounting(board, shape, outcome, failures):
    run_id = attempt(board, "t_own", **shape)
    board.tick(failure_limit=5)
    assert board.run(run_id)["outcome"] == outcome
    assert board.state("t_own")["consecutive_failures"] == failures
    assert "gateway_interruptions" not in json.loads(board.run(run_id)["metadata"])


def test_one_restart_does_not_block_every_running_card(board):
    """Three identical crashes in one tick read as systemic and block at once. One restart is not that."""
    cards = [f"t_{n}" for n in range(4)]
    for tid in cards:
        attempt(board, tid)
    assert not board.tick(failure_limit=2).auto_blocked
    assert {(board.state(t)["status"], board.state(t)["consecutive_failures"]) for t in cards} == {("ready", 0)}


@pytest.mark.parametrize("answer, outcome, failures", [
    (GatewayRPCError("permission_denied"), "crashed", 1),
    (GatewayClientError("Gateway connection failed; no local fallback"), "reclaimed", 0),
], ids=["refused", "never-answered"])
def test_a_refused_worker_is_charged_after_its_gateway_is_gone(board, monkeypatch, answer, outcome, failures):
    """The gateway can stop between a final refusal and the next sweep. The stop did not end that attempt."""
    run_id = attempt(board, "t_no", admitted=False)

    def connect():
        raise answer
    monkeypatch.setattr(gateway_client, "connect_gateway", connect)
    monkeypatch.setattr(kanban_worker_client, "OWNER_WAIT_S", 0)
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    for key, value in {"BOARD": "default", "TASK": "t_no", "RUN_ID": run_id, "DB": kb.kanban_db_path(),
                       "CLAIM_LOCK": board.state("t_no")["claim_lock"]}.items():
        monkeypatch.setenv(f"HERMES_KANBAN_{key}", str(value))
    assert kanban_worker_client.main() == 1

    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")  # the worker cleared its environment
    board.tick(failure_limit=5)
    assert (board.run(run_id)["outcome"], board.state("t_no")["consecutive_failures"]) == (outcome, failures)


@pytest.mark.parametrize("clock_set_back", [0, 3600], ids=["same-second", "clock-set-back"])
@pytest.mark.parametrize("shape", [dict(), dict(bound=False, expired=True)], ids=["crash-sweep", "expired-claim"])
def test_a_card_that_loses_its_gateway_every_time_still_blocks(board, shape, clock_set_back):
    """A card whose own work stops the gateway must not loop for ever. Its neighbours count alone too."""
    def failures():
        for tid in ("t_loop", "t_near", "t_next"):
            attempt(board, tid, **shape)
        board.tick(failure_limit=2)
        states = {(board.state(t)["status"], board.state(t)["consecutive_failures"])
                  for t in ("t_loop", "t_near", "t_next")}
        assert len(states) == 1
        return states.pop()

    until_blocked = [("ready", 0)] * 3 + [("ready", 1), ("blocked", 2)]
    assert [failures() for _ in range(5)] == until_blocked
    for tid in ("t_loop", "t_near", "t_next"):
        assert kb.unblock_task(board.conn, tid)
    board.conn.execute("UPDATE task_events SET created_at = created_at + ? WHERE kind = 'unblocked'", (clock_set_back,))
    assert [failures() for _ in range(5)] == until_blocked  # a new count, by the order of events


def test_an_interrupted_review_returns_to_its_reviewer(board):
    first = board.running("t_rev")
    assert kb.request_review(board.conn, "t_rev", summary="24 bolts", reviewer="audit", expected_run_id=first)
    attempt(board, "t_rev")
    board.tick(failure_limit=2)
    row = board.state("t_rev")
    assert (row["status"], row["assignee"], row["consecutive_failures"]) == ("review", "audit", 0)


def test_gateway_stop_causes_match_the_gateway():
    from gateway import run
    assert kanban_owner_recovery._GATEWAY_STOP_CAUSES == {
        run._INTERRUPT_REASON_GATEWAY_SHUTDOWN, run._INTERRUPT_REASON_GATEWAY_RESTART}


@pytest.mark.asyncio
@pytest.mark.parametrize("exc, signal_after, marked", [
    (EOFError(), None, False),
    (EOFError(), 0.0, True),
    (EOFError(), 0.2, True),
    (ValueError("managed_worker_frame_too_large"), 0.2, True),
    (AuthorityRefusal("managed_worker_failed"), 0.2, False),
], ids=["in-service", "stopping", "signal-just-after", "cut-off-mid-frame", "worker-failed-just-before"])
async def test_the_owner_marks_a_loss_its_own_stop_explains(board, monkeypatch, exc, signal_after, marked):
    from gateway import session_kanban
    from gateway.session_managed_worker import _record_lost_attempt
    # Only the in-service case waits this long. A signal ends the wait at once, however busy the host is.
    monkeypatch.setattr(session_kanban, "GATEWAY_STOP_WAIT_S", 0.5 if signal_after is None else 30)
    run_id = board.running("t_stop")
    runner = SimpleNamespace(_stop_task=None)
    if signal_after is not None:
        asyncio.get_running_loop().call_later(signal_after, setattr, runner, "_stop_requested_by_signal", True)
    authority = SimpleNamespace(runner=runner, mutations=set(), loop=asyncio.get_running_loop())
    reason = getattr(exc, "reason", type(exc).__name__)
    await _record_lost_attempt(authority, _owner_policy(board, "t_stop", run_id), exc, reason, None)
    lost, = [e.payload for e in kb.list_events(board.conn, "t_stop") if e.kind == "worker_lost"]
    assert lost.get("gateway_stopping", False) is marked


@pytest.mark.parametrize("shape", [dict(settled=None), dict(admitted=False, expired=True)], ids=["crash-sweep", "expired-claim"])
@pytest.mark.parametrize("stopping, state", [(True, ("running", 0)), (False, ("ready", 1))])
def test_a_stopping_gateway_leaves_its_dead_workers_to_the_next_one(board, stopping, state, shape):
    """A host shutdown stops workers and gateway together, and the gateway can see the workers dead first."""
    attempt(board, "t_down", gateway=os.getpid(), claimed_by=kbd._process_fingerprint(os.getpid()), **shape)
    with kanban_owner_recovery.dispatching_as_gateway(lambda: stopping):
        board.tick(failure_limit=2)
    assert (board.state("t_down")["status"], board.state("t_down")["consecutive_failures"]) == state
