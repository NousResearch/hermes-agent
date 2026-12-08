"""A running kanban worker outlives the dispatcher that lost it, and still stops for the claim.

The dispatcher (`hermes_cli.kanban_worker_client`) ends on a silent owner after ``OWNER_WAIT_S`` and
on an ``unknown`` receipt; both mean a gateway restart, not a verdict on the card. ``_watch_submitter``
used to treat the dispatcher's death as the end of the attempt — ``os._exit(1)`` in the interpreter
running the turn, no ``finally``, no ``worker_result``, so the sweep booked a crash and nothing was
left to resume. These tests pin the rule that replaced it: a dispatcher loss ends the attempt only
when the board no longer authorises it (released, reclaimed or expired claim) or the run's
``max_runtime_seconds`` has elapsed; otherwise the turn finishes and records its result. A caller
with no bound claim keeps the old behaviour.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import psutil
import pytest

from gateway import session_kanban as sk
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban_db_connect import connect_closing
from tests.waiting import wait_until

TICK = 0.02


def _dead_pid(start: int = 3_500_000) -> int:
    """A pid that does not exist on this host, so the watcher always sees its dispatcher gone."""
    pid = start
    while psutil.pid_exists(pid):
        pid += 1
    return pid


class _Board:
    """One running card whose run's ``worker_pid`` is a dispatcher that is already gone, and whose
    ``worker_bound`` event names this interpreter — the frame ``bind_worker_context`` writes."""

    def __init__(self, path: Path, task_id: str, run_id: int, claim_lock: str):
        self.path, self.task_id, self.run_id, self.claim_lock = path, task_id, run_id, claim_lock
        with connect_closing(path) as conn, kb.write_txn(conn):
            conn.execute('UPDATE tasks SET worker_pid=? WHERE id=?', (_dead_pid(), task_id))
            conn.execute('UPDATE task_runs SET worker_pid=?, started_at=? WHERE id=?',
                         (_dead_pid(), int(time.time()), run_id))
            kb._append_event(conn, task_id, 'worker_bound',
                             {'pid': os.getpid(), 'claim_lock': claim_lock, 'started_at': None},
                             run_id=run_id)

    def context(self, **overrides):
        return {'task_id': self.task_id, 'run_id': self.run_id, 'claim_lock': self.claim_lock,
                'db': str(self.path), 'max_runtime_seconds': None, **overrides}

    def update(self, sql, params):
        with connect_closing(self.path) as conn, kb.write_txn(conn):
            conn.execute(sql, params)

    def expire_claim(self):
        past = int(time.time()) - 60
        self.update('UPDATE tasks SET claim_expires=? WHERE id=?', (past, self.task_id))
        self.update('UPDATE task_runs SET claim_expires=? WHERE id=?', (past, self.run_id))

    def set_runtime(self, limit, started_ago):
        self.update('UPDATE tasks SET max_runtime_seconds=? WHERE id=?', (limit, self.task_id))
        self.update('UPDATE task_runs SET max_runtime_seconds=?, started_at=? WHERE id=?',
                    (limit, int(time.time()) - started_ago, self.run_id))

    def bind_to(self, pid):
        """Point the binding at another interpreter: this one holds no claim of its own to prove."""
        self.update('INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?,?,?,?,?)',
                    (self.task_id, self.run_id, 'worker_bound',
                     json.dumps({'pid': pid, 'claim_lock': self.claim_lock, 'started_at': None}),
                     int(time.time())))

    def events(self, kind):
        with connect_closing(self.path) as conn:
            return [json.loads(row[0]) for row in conn.execute(
                'SELECT payload FROM task_events WHERE task_id=? AND kind=? ORDER BY id',
                (self.task_id, kind))]


@pytest.fixture(scope='module')
def _schema(tmp_path_factory):
    """One real board, built once: ``init_db`` runs the schema, the migrations and its integrity
    probe (seconds), while copying the file does not."""
    with pytest.MonkeyPatch.context() as patch:
        root = tmp_path_factory.mktemp('schema')
        home = root / '.hermes'
        home.mkdir()
        patch.setenv('HERMES_HOME', str(home))
        patch.setattr(Path, 'home', lambda: root)
        return kb.init_db()


@pytest.fixture
def board(tmp_path, monkeypatch, _schema):
    home = tmp_path / '.hermes'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    path = tmp_path / 'kanban.db'
    shutil.copyfile(_schema, path)
    with connect_closing(path) as conn:
        task_id = kb.create_task(conn, title='finish the turn after the dispatcher is gone',
                                 assignee='watch-test')
        task = kb.claim_task(conn, task_id)
    assert task is not None, 'the fixture card could not be claimed'
    assert task.current_run_id is not None and task.claim_lock
    return _Board(path, task_id, task.current_run_id, task.claim_lock)


class _Exits:
    """``os._exit`` replaced by a recorder: the watcher returns after it, so the thread ends and the
    process (the test run) survives to read the code."""

    def __init__(self):
        self.codes = []

    def __call__(self, code):
        self.codes.append(code)


@pytest.fixture
def exits(monkeypatch):
    recorder = _Exits()
    monkeypatch.setattr(os, '_exit', recorder)
    return recorder


@pytest.fixture(autouse=True)
def _watcher_threads():
    sk._TURNS_DONE.clear()
    yield
    sk._TURNS_DONE.set()
    for thread in threading.enumerate():
        if thread.name == 'kanban-submitter-watch':
            thread.join(10)
    assert not [t for t in threading.enumerate() if t.name == 'kanban-submitter-watch']


@pytest.fixture
def proofs(monkeypatch):
    """Count the watcher's claim re-proofs: a deterministic "it has ticked" signal for the cases
    whose assertion is that nothing else happened."""
    calls = []
    real = sk._bound_claim_is_live
    monkeypatch.setattr(sk, '_bound_claim_is_live', lambda context: calls.append(1) or real(context))
    return calls


@pytest.mark.parametrize('claim_live, elapsed, limit, ends', [
    (True, 10, None, False),
    (False, 10, None, True),
    (True, 901, 900, True),
    (True, 899, 900, False),
    (True, 10 ** 6, None, False),
    (True, None, 60, False),   # a runtime no clock can read is no reason to end the attempt
    (True, 10 ** 6, 0, False),  # zero is "no cap", the dispatcher sweep's own rule
])
def test_only_a_dead_claim_or_the_runtime_cap_ends_the_attempt(claim_live, elapsed, limit, ends):
    assert sk._submitter_loss_ends_attempt(claim_live=claim_live, runtime_elapsed=elapsed,
                                           max_runtime_seconds=limit) is ends


def test_the_turn_finishes_and_records_its_result(board, exits, proofs):
    """The reported bug: the dispatcher is gone, the claim is live, and the turn must still land."""
    sk._watch_submitter(board.path, board.run_id, board.context(), tick=TICK)
    wait_until(lambda: len(proofs) >= 3, what='the watcher to re-prove the claim')

    assert exits.codes == [], 'the attempt ended although its claim was still live'
    sk._record_worker_result(board.context(), 0, 'finished the card')

    assert [(result['exit_code'], result['claim_lock'], result['pid'], result['last_output'])
            for result in board.events('worker_result')] == \
        [(0, board.claim_lock, os.getpid(), 'finished the card')]
    assert sk._TURNS_DONE.is_set()


def test_the_same_board_ends_the_attempt_under_the_old_rule(board, exits, monkeypatch):
    """Mutation control: the test above is not vacuous — with the pre-fix verdict (any loss ends the
    attempt) this very board records the hard exit and no ``worker_result``."""
    monkeypatch.setattr(sk, '_submitter_loss_ends_attempt', lambda **_: True)
    sk._watch_submitter(board.path, board.run_id, board.context(), tick=TICK)

    wait_until(lambda: exits.codes, what='the attempt to end')
    assert exits.codes == [1]
    assert board.events('worker_result') == []


def test_an_expired_lease_ends_the_attempt(board, exits):
    board.expire_claim()
    sk._watch_submitter(board.path, board.run_id, board.context(), tick=TICK)

    wait_until(lambda: exits.codes, what='the attempt to end with its lease')
    assert exits.codes == [1]
    assert board.events('worker_result') == []


def test_an_operator_reclaim_ends_the_attempt(board, exits, proofs):
    """The explicit stop: a reclaim releases the claim, which is the only authority the turn has."""
    sk._watch_submitter(board.path, board.run_id, board.context(), tick=TICK)
    wait_until(lambda: proofs, what='the watcher to see the live claim')
    with connect_closing(board.path) as conn:
        assert kb.reclaim_task(conn, board.task_id, reason='test') is True

    wait_until(lambda: exits.codes, what='the attempt to end after the reclaim')
    assert exits.codes == [1]


def test_a_claim_bound_to_another_interpreter_ends_the_attempt(board, exits):
    """A retry that rebound the claim leaves this interpreter no lease to finish under."""
    board.bind_to(_dead_pid(3_600_000))
    sk._watch_submitter(board.path, board.run_id, board.context(), tick=TICK)

    wait_until(lambda: exits.codes, what='the attempt to end under a foreign binding')
    assert exits.codes == [1]


def test_an_elapsed_max_runtime_ends_the_attempt(board, exits):
    board.set_runtime(limit=60, started_ago=120)
    sk._watch_submitter(board.path, board.run_id, board.context(max_runtime_seconds=60), tick=TICK)

    wait_until(lambda: exits.codes, what='the attempt to end at its runtime cap')
    assert exits.codes == [1]


def test_a_runtime_under_its_cap_keeps_the_attempt(board, exits, proofs):
    board.set_runtime(limit=600, started_ago=5)
    sk._watch_submitter(board.path, board.run_id, board.context(max_runtime_seconds=600), tick=TICK)

    wait_until(lambda: len(proofs) >= 3, what='the watcher to re-prove the claim')
    assert exits.codes == []


@pytest.mark.platforms('linux', 'macos')
def test_a_live_dispatcher_is_never_a_reason_to_exit(board, exits, monkeypatch):
    """A dispatcher that is still running leaves the watcher a no-op, as before."""
    dispatcher = subprocess.Popen([sys.executable, '-c', 'input()'], stdin=subprocess.PIPE)
    try:
        board.update('UPDATE tasks SET worker_pid=? WHERE id=?', (dispatcher.pid, board.task_id))
        board.update('UPDATE task_runs SET worker_pid=? WHERE id=?', (dispatcher.pid, board.run_id))
        seen = []
        alive = kbd._worker_alive
        monkeypatch.setattr(kbd, '_worker_alive',
                            lambda pid, started_at: seen.append(pid) or alive(pid, started_at))
        sk._watch_submitter(board.path, board.run_id, board.context(), tick=TICK)
        wait_until(lambda: len(seen) >= 3, what='the watcher to check the live dispatcher')
        assert exits.codes == []
    finally:
        dispatcher.kill()
        dispatcher.wait()


def test_an_unbound_caller_keeps_the_old_exit(board, exits):
    """``_watch_submitter`` without the bound frame has no claim to prove: it ends the attempt,
    exactly as every caller of the pre-fix function did."""
    sk._watch_submitter(board.path, board.run_id, tick=TICK)

    wait_until(lambda: exits.codes, what='the attempt to end without a bound claim')
    assert exits.codes == [1]
