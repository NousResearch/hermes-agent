"""Regression guard for the worker-liveness read of the resume decision.

``_previous_worker_alive`` reads the managed worker's own ``worker_bound`` event
to tell a still-running previous attempt from a dead one. Reaching that event
through a namespace that does not define it (``kanban_db._latest_run_event``
does not exist) raised inside the decision and ``decide_resume``'s fail-closed
swallowed it as a plain refusal (``previous_worker_alive_check_failed``), so
every eligible interrupted attempt — dead worker included — was refused. That
failure was invisible until the read came from the module that owns the
function (``kanban_owner_recovery``).

Both cases drive the REAL path: a previous attempt CLOSED with an
``owner_admitted`` marker and a ``worker_bound`` event on the decision's own
run. A dead bound pid must not refuse anything (the attempt is over), and a
live bound pid must refuse exactly (``previous_worker_alive``). With the broken
namespace both fail on ``previous_worker_alive_check_failed`` instead.
"""
import os
from contextlib import closing

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect
from hermes_cli.kanban_session_resume import decide_resume

CONFIG_ON = {'kanban': {'resume_session': True}}

# A pid no real process owns on this host: dead for every liveness check.
# (Windows hands out multiples of 4; 999999 is not one, so it is never live.)
DEAD_PID = 999999


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    kb.create_board('regression')  # explicit creation; connect() never creates a board (#43243)
    with closing(connect(board='regression')) as conn:
        task_id = kb.create_task(conn, title='Regression', assignee='default')
        kb.recompute_ready(conn)
    return 'regression', task_id


def _close_attempt(conn, task_id, *, outcome):
    """Close an attempt that WAS admitted to a session (``owner_admitted`` marker
    links a run to the session it ran), so the next run has a previous attempt
    to inspect. No worker pid is recorded: the spawned worker is gone, exactly
    like after the daemon that ran it died."""
    run = kb.claim_task(conn, task_id)
    assert run is not None
    run_id = run.current_run_id
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, 'owner_admitted',
                         {'db': 'state.db', 'session_id': f'local-attempt-{run_id}',
                          'request_id': f'kanban:["regression","{task_id}",{run_id}]'},
                         run_id=run_id)
    kb._end_run(conn, task_id, outcome=outcome, error='boom')
    conn.execute("UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL,"
                 " worker_pid=NULL, worker_started_at=NULL WHERE id=?", (task_id,))
    kb.recompute_ready(conn)
    return run_id


def _decision_with_bound_event(board, task_id, bound_pid):
    """Claim the next attempt, record a ``worker_bound`` event on ITS run (the
    one ``_latest_run_event`` reads, joint to the current run), take the resume
    decision, then close the claim again so the card stays claimable."""
    with closing(connect(board=board)) as conn:
        run = kb.claim_task(conn, task_id)
        assert run is not None
        with kb.write_txn(conn):
            kb._append_event(conn, task_id, 'worker_bound',
                             {'pid': bound_pid, 'claim_lock': run.claim_lock,
                              'started_at': 'fingerprint'},
                             run_id=run.current_run_id)
        task = kb.get_task(conn, task_id)
        decision = decide_resume(conn, task, run.current_run_id, config=CONFIG_ON)
        # Close the decision's own claim as a reclaim: a completed close would
        # park the card behind the dispatcher's recent-success guard.
        kb._end_run(conn, task_id, outcome='reclaimed', status='reclaimed')
        conn.execute("UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL"
                     " WHERE id=?", (task_id,))
        kb.recompute_ready(conn)
    return decision


def test_dead_worker_bound_event_does_not_refuse_the_resume(board):
    """The bound pid is dead: the previous attempt is over, so the decision
    reaches its conclusion WITHOUT a liveness refusal and resumes."""
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        first = _close_attempt(conn, task_id, outcome='crashed')
    decision = _decision_with_bound_event(board_name, task_id, DEAD_PID)
    # The event WAS read (this case used to be refused as a check failure):
    # the dead pid refuses nothing, and the masked-error reason never appears.
    assert 'previous_worker_alive' not in decision.reasons
    assert 'previous_worker_alive_check_failed' not in decision.reasons
    assert decision.resume
    assert decision.session_id == f'local-attempt-{first}'


def test_live_worker_bound_event_refuses_the_resume(board):
    """The bound pid is this process: the previous worker is provably alive and
    the resume is refused beside it — never beside a masked read failure."""
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome='crashed')
    decision = _decision_with_bound_event(board_name, task_id, os.getpid())
    assert not decision.resume
    assert 'previous_worker_alive' in decision.reasons
    assert 'previous_worker_alive_check_failed' not in decision.reasons