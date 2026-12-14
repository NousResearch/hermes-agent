"""The read-only resume gate: an interrupted attempt's session is continued only when
every R1 condition holds, and never after a human-facing stop (gave_up, blocked,
review, retries exhausted). The kill switch off means today's behaviour, bit for bit.
"""
import json
import os
import time
from contextlib import closing

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect
from hermes_cli.kanban_session_resume import (ELIGIBLE_OUTCOMES, ResumeDecision, decide_resume,
                                              previous_admitted_attempt, resume_session_enabled)

CONFIG_ON = {'kanban': {'resume_session': True}}


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    kb.create_board('resume')  # explicit creation; connect() never creates a board (#43243)
    with closing(connect(board='resume')) as conn:
        task_id = kb.create_task(conn, title='Resume gate', assignee='default')
        kb.recompute_ready(conn)
    return 'resume', task_id


def _close_attempt(conn, task_id, *, outcome, admitted=True, live_worker=False, age_seconds=0):
    """Close the current attempt like the dispatcher's failure paths do, then requeue.
    Returns the closed run id. ``admitted`` writes the owner_admitted marker that links
    a run to the session it ran; ``live_worker`` records this process as its worker;
    ``age_seconds`` backdates the run so a respawn cooldown has lapsed."""
    run = kb.claim_task(conn, task_id)
    run_id = run.current_run_id
    with kb.write_txn(conn):
        if admitted:
            kb._append_event(conn, task_id, 'owner_admitted',
                             {'db': 'state.db', 'session_id': f'local-attempt-{run_id}',
                              'request_id': f'kanban:["resume","{task_id}",{run_id}]'},
                             run_id=run_id)
    if live_worker:
        from hermes_cli import kanban_db_dispatch as dispatch
        dispatch._set_worker_pid(conn, task_id, os.getpid(), run_id=run_id,
                                 claim_lock=run.claim_lock)
    kb._end_run(conn, task_id, outcome=outcome, error='boom')
    if age_seconds:
        # Backdated AFTER the close: _end_run only closes an open run, and a real
        # cooldown is measured from when the interrupted attempt ended.
        conn.execute("UPDATE task_runs SET started_at=started_at-?, ended_at=ended_at-? WHERE id=?",
                     (age_seconds, age_seconds, run_id))
    conn.execute(
        "UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL,"
        " worker_pid=NULL, worker_started_at=NULL WHERE id=?", (task_id,))
    kb.recompute_ready(conn)
    return run_id


def _decision(board, task_id, config=CONFIG_ON):
    """The decision for a freshly claimed attempt; the claim is closed again so the
    card stays claimable for the next decision in the same test."""
    with closing(connect(board=board)) as conn:
        run = kb.claim_task(conn, task_id)
        task = kb.get_task(conn, task_id)
        decision = decide_resume(conn, task, run.current_run_id, config=config)
        # Close the decision's own claim as a reclaim: a completed close would park
        # the card behind the dispatcher's recent-success guard for the next decision.
        kb._end_run(conn, task_id, outcome='reclaimed', status='reclaimed')
        conn.execute("UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL"
                     " WHERE id=?", (task_id,))
        kb.recompute_ready(conn)
    return decision, run


def test_kill_switch_default_off_means_todays_behaviour():
    # R1 decision 1: the flag is opt-in, and the gateway's raw-config reader must
    # treat an absent key as OFF (a resume is never anyone's default).
    assert resume_session_enabled() is False
    assert resume_session_enabled({}) is False
    assert resume_session_enabled({'kanban': {}}) is False
    assert resume_session_enabled({'kanban': {'resume_session': False}}) is False
    assert resume_session_enabled({'kanban': {'resume_session': True}}) is True


def test_flag_off_keeps_todays_behaviour_on_a_real_interrupted_card(board):
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome='crashed')
    decision, _run = _decision(board_name, task_id, config={})
    assert decision == ResumeDecision(reasons=('kill_switch_off',))
    assert not decision.resume and not decision.journal


@pytest.mark.parametrize('outcome', sorted(ELIGIBLE_OUTCOMES))
def test_eligible_interruption_resumes_previous_session(board, outcome):
    board_name, task_id = board
    # The rate-limit cooldown is the dispatcher's own pacing: age the interrupted run
    # past it, exactly as a real respawn tick would find it.
    aged = 3600 if outcome == 'rate_limited' else 0
    with closing(connect(board=board_name)) as conn:
        first = _close_attempt(conn, task_id, outcome=outcome, age_seconds=aged)
    decision, _run = _decision(board_name, task_id)
    assert decision.resume
    assert decision.session_id == f'local-attempt-{first}'
    assert decision.previous_run_id == first and decision.previous_outcome == outcome
    assert decision.journal


def test_previous_worker_still_alive_refuses(board):
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome='crashed', live_worker=True)
    decision, _run = _decision(board_name, task_id)
    assert not decision.resume
    assert 'previous_worker_alive' in decision.reasons
    assert decision.journal  # an attempt existed and was refused: the card says why


@pytest.mark.parametrize('outcome', ['completed', 'blocked', 'gave_up', 'scheduled', 'review',
                                     'changes_requested', 'review_requested'])
def test_human_facing_or_terminal_outcomes_never_resume(board, outcome):
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome=outcome)
    decision, _run = _decision(board_name, task_id)
    assert not decision.resume
    assert f'outcome_not_eligible:{outcome}' in decision.reasons


def test_previous_attempt_without_admitted_session_is_a_fresh_run(board):
    # A spawn_failed attempt that never admitted a session leaves no marker: there is
    # nothing to continue and nothing to refuse (R1: automatic Option B).
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome='spawn_failed', admitted=False)
    decision, _run = _decision(board_name, task_id)
    assert decision == ResumeDecision()
    assert not decision.journal


def test_first_run_has_nothing_to_resume(board):
    board_name, task_id = board
    decision, _run = _decision(board_name, task_id)
    assert decision == ResumeDecision()


def test_retries_exhausted_refuses_and_budget_is_the_dispatchers(board):
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome='crashed')
        conn.execute('UPDATE tasks SET consecutive_failures=2 WHERE id=?', (task_id,))
    decision, _run = _decision(board_name, task_id)
    assert not decision.resume and 'retries_exhausted' in decision.reasons
    # A per-task override is the same budget the breaker trips on, not a new one.
    with closing(connect(board=board_name)) as conn:
        conn.execute('UPDATE tasks SET max_retries=5 WHERE id=?', (task_id,))
        conn.execute('UPDATE tasks SET consecutive_failures=2 WHERE id=?', (task_id,))
    decision, _run = _decision(board_name, task_id)
    assert decision.resume


def test_sticky_block_refuses(board):
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome='crashed')
        kb.block_task(conn, task_id, reason='operator hold', expected_run_id=None)
        kb.unblock_task(conn, task_id)
        with kb.write_txn(conn):
            kb._append_event(conn, task_id, 'blocked', {'sticky': True, 'reason': 'quota'})
    decision, _run = _decision(board_name, task_id)
    assert not decision.resume and 'sticky_block' in decision.reasons


def test_review_lane_is_never_resumed_for_implementation(board):
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        first = _close_attempt(conn, task_id, outcome='crashed')
        run = kb.claim_task(conn, task_id)
        conn.execute(
            "UPDATE task_events SET payload=? WHERE task_id=? AND run_id=? AND kind='claimed'",
            (json.dumps({'source_status': 'review'}), task_id, run.current_run_id))
        task = kb.get_task(conn, task_id)
        decision = decide_resume(conn, task, run.current_run_id, config=CONFIG_ON)
    assert not decision.resume and 'review_lane' in decision.reasons
    assert decision.previous_run_id == first


def test_profile_reassignment_forces_a_new_session(board):
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        first = _close_attempt(conn, task_id, outcome='reclaimed')
        conn.execute('UPDATE task_runs SET profile=? WHERE id=?', ('other-profile', first))
    decision, _run = _decision(board_name, task_id)
    assert not decision.resume and 'profile_changed' in decision.reasons


def test_owner_reclaim_pause_refuses(board, monkeypatch):
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome='reclaimed')
    monkeypatch.setattr('hermes_cli.kanban_owner_recovery.owner_reclaim_blocked',
                        lambda conn, task_id, **kw: True)
    decision, _run = _decision(board_name, task_id)
    assert not decision.resume and 'owner_reclaim_blocked' in decision.reasons


def test_unreadable_pause_state_refuses_never_crashes(board, monkeypatch):
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome='crashed')

    def boom(conn, task_id, **kw):
        raise RuntimeError('pause unreadable')

    monkeypatch.setattr('hermes_cli.kanban_owner_recovery.owner_reclaim_blocked', boom)
    decision, _run = _decision(board_name, task_id)
    assert not decision.resume and 'owner_reclaim_blocked' in decision.reasons


def test_previous_admitted_attempt_reads_the_latest_marker(board):
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        first = _close_attempt(conn, task_id, outcome='crashed')
        _close_attempt(conn, task_id, outcome='spawn_failed', admitted=False)
        run = kb.claim_task(conn, task_id)
        prev = previous_admitted_attempt(conn, task_id, run.current_run_id)
    assert prev is not None and prev.run_id == first and prev.session_id == f'local-attempt-{first}'