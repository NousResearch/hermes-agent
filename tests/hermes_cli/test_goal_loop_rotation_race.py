"""Goal and loop judgements racing a manual compress, driven through the classic CLI viewer's production entry
(``gateway.session_viewer_automation.invoke``) over a real SQLite store and real compression publications.

The viewer judges off the session's mutation lock, so manual compresses can rotate the conversation while the judge
runs (and between the lookup and the conditional write). Only the judge model is stubbed: it is where the
compressions land. A decision must land once on the row that moved; a row changed meanwhile wins, and the manager
reports the live row (never the archived parent's ``cleared`` copy).
"""
import time
from itertools import pairwise
from types import SimpleNamespace

import pytest

import hermes_cli.goals as goals_pkg
from gateway.session_viewer_automation import invoke
from hermes_cli import loops
from hermes_cli.goals import manager as goals
from hermes_cli.loops import LoopManager

CHAIN = ['s0', 's1', 's2']
CONTINUE = ('continue', 'progress', False, None, False)


@pytest.fixture
def store(tmp_path, monkeypatch):
    from hermes_state import SessionDB
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    db = SessionDB(tmp_path / 'state.db')
    db.create_session(CHAIN[0], source='cli')
    db.append_message(CHAIN[0], role='user', content='hello')
    return db


def _rotate(parent, child):
    """A manual compress's publication, committed as ``compress_in_transaction`` commits it."""
    from persistence.sqlite.workers._compression import publish_on_connection
    holder = goals._get_session_db()._store.holder()
    with holder._lock:
        conn = holder._conn
        if not conn.in_transaction:
            conn.execute('BEGIN IMMEDIATE')
        publish_on_connection(holder, conn, parent_session_id=parent, child_session_id=child, source='cli',
                              messages=[{'role': 'user', 'content': 'summary'}], require_compression_lease=False)
        conn.commit()


def _rotate_all():
    for parent, child in pairwise(CHAIN):
        _rotate(parent, child)


def _judge(monkeypatch, verdict, then=None):
    """The judge model: two compresses (and optionally another viewer's change) land while it runs."""
    def judge(*_a, **_k):
        _rotate_all()
        if then:
            then()
        return verdict
    monkeypatch.setattr(goals, 'judge_goal', judge)
    monkeypatch.setattr(goals_pkg, 'judge_goal', judge)


def _goal(call, *args, **kwargs):
    return invoke(SimpleNamespace(), 'goal', CHAIN[0], call, list(args), kwargs)


def _archived_parents_goal():
    assert [goals.load_goal(s).status for s in CHAIN[:-1]] == ['cleared', 'cleared']


@pytest.mark.parametrize('replaced', [False, True])
def test_a_reply_resolving_a_paused_goal_follows_the_compression(store, monkeypatch, replaced):
    """A held blocker check whose resolving reply is judged across two compresses resumes the same goal once;
    a goal replaced on the continuation meanwhile stays untouched (and is what the viewer is shown)."""
    goals.GoalManager(CHAIN[0]).set('ship the notes')
    monkeypatch.setattr(goals, 'judge_goal', lambda *_a, **_k: ('needs_user', 'which bucket?', False, None, False))
    assert _goal('evaluate_after_turn', 'asked', user_initiated=True)['value']['verdict'] == 'needs_user'
    _judge(monkeypatch, ('done', 'bucket named', False, None, False),
           then=(lambda: goals.GoalManager(CHAIN[-1]).set('a different objective')) if replaced else None)
    out = _goal('evaluate_after_turn', 'ok', user_initiated=True, user_message='use the eu bucket',
                submitted_at=time.time() + 1)
    _archived_parents_goal()
    live = goals.load_goal(CHAIN[-1])
    if replaced:
        assert out['value']['verdict'] == 'superseded' and not out['value']['should_continue'], out
        assert live.goal == 'a different objective' and live.status == 'active' and live.turns_used == 0
        assert '"a different objective"' in out['state']
        return
    assert out['value']['verdict'] == 'cleared' and out['value']['should_continue'], out
    assert live.goal == 'ship the notes' and live.status == 'active' and not live.paused_reason
    assert '"status": "active"' in out['state']


def test_a_stale_goal_verdict_reports_the_continuations_live_goal(store, monkeypatch):
    """A pause on the continuation beats the late verdict; the viewer is shown that paused goal, not the
    archived parent's cleared copy."""
    goals.GoalManager(CHAIN[0]).set('ship the notes')
    _judge(monkeypatch, CONTINUE, then=lambda: goals.GoalManager(CHAIN[-1]).pause())
    out = _goal('evaluate_after_turn', 'wrote the draft', user_initiated=True)
    assert out['value']['verdict'] == 'superseded', out
    _archived_parents_goal()
    assert goals.load_goal(CHAIN[-1]).status == 'paused' and goals.load_goal(CHAIN[-1]).turns_used == 0
    assert '"status": "paused"' in out['state'], out['state']


def test_a_text_edit_on_the_continuation_keeps_the_turns_accounting(store, monkeypatch):
    """An objective edited on the continuation mid-judge discards the verdict about the old text but still
    counts the turn there (``continue_after_edit``), with the edit intact."""
    goals.GoalManager(CHAIN[0]).set('ship the notes')

    def edit():
        goals.GoalManager(CHAIN[-1]).edit('ship the notes today', expected_title='ship the notes')
    _judge(monkeypatch, CONTINUE, then=edit)
    out = _goal('evaluate_after_turn', 'wrote the draft', user_initiated=True)
    assert out['value']['should_continue'], out
    live = goals.load_goal(CHAIN[-1])
    assert live.goal == 'ship the notes today' and live.turns_used == 1 and live.status == 'active'
    _archived_parents_goal()


def test_a_goal_verdict_survives_a_compression_between_lookup_and_write(store, monkeypatch):
    """The narrow window: the row is located, then a compress moves it before the conditional write. The
    write retries on the unchanged continuation and lands once."""
    goals.GoalManager(CHAIN[0]).set('ship the notes')
    monkeypatch.setattr(goals, 'judge_goal', lambda *_a, **_k: CONTINUE)
    real, pending = goals._write_goal, iter(pairwise(CHAIN))

    def write(*a, **k):
        step = next(pending, None)  # each attempt loses to one more compress, until the chain is done
        if step:
            _rotate(*step)
        return real(*a, **k)
    monkeypatch.setattr(goals, '_write_goal', write)
    out = _goal('evaluate_after_turn', 'wrote the draft', user_initiated=True)
    assert out['value']['verdict'] == 'continue' and out['value']['should_continue'], out
    _archived_parents_goal()
    assert goals.load_goal(CHAIN[-1]).turns_used == 1


def _claimed_loop():
    LoopManager(CHAIN[0]).set('check CI', interval_seconds=300, until='CI is green')
    loop = LoopManager(CHAIN[0])
    loop.state.next_due_at = 0
    assert loop.fire_tick()


def _tick():
    return invoke(SimpleNamespace(), 'loop', CHAIN[0], 'complete_tick', ['CI is green'], {})


def test_a_stale_loop_stop_reports_the_continuations_live_loop(store, monkeypatch):
    """A pause on the continuation beats the late stop decision; the viewer is shown the paused loop."""
    _claimed_loop()
    _judge(monkeypatch, ('done', 'green', False, None, False), then=lambda: LoopManager(CHAIN[-1]).pause())
    out = _tick()
    assert not out['value']['stopped'] and out['value']['reason'] == 'tick claim lost', out
    assert out['value']['status'] == 'paused' and '"status": "paused"' in out['state'], out
    live = LoopManager(CHAIN[-1]).state
    assert live.status == 'paused' and not live.awaiting_response


def test_a_loop_stop_survives_a_compression_between_lookup_and_write(store, monkeypatch):
    """The narrow window on the loop's compare-and-set: each attempt loses to one more compress; the stop
    lands once on the unchanged continuation and releases the claim."""
    _claimed_loop()
    monkeypatch.setattr(goals_pkg, 'judge_goal', lambda *_a, **_k: ('done', 'green', False, None, False))
    real, pending = loops._db_op, iter(pairwise(CHAIN))

    def db_op(label, fn, default=None):
        step = next(pending, None) if label == 'replace_meta' else None
        if step:
            _rotate(*step)
        return real(label, fn, default)
    monkeypatch.setattr(loops, '_db_op', db_op)
    out = _tick()
    assert out['value']['stopped'] and out['value']['status'] == 'done', out
    live = LoopManager(CHAIN[-1]).state
    assert live.status == 'done' and not live.awaiting_response and not live.queued_turn
    assert [LoopManager(s).state.status for s in CHAIN[:-1]] == ['cleared', 'cleared']
