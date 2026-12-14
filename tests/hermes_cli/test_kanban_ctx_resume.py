"""R1 Option B: the explicit resume brief a fresh session reads (``_ctx_resume``).

A new run always starts a fresh session. The brief makes the interruption explicit:
which attempt this run follows, its outcome and error extract, and the one-line reason
its transcript is NOT continued — read from the same read-only Option A gate the restore
uses, so the two never disagree. A first attempt renders nothing (today's behaviour),
and no section ever carries a session id or transcript content.
"""
from contextlib import closing

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect

CONFIG_ON = 'kanban:\n  resume_session: true\n'


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    kb.create_board('brief')  # explicit creation; connect() never creates a board (#43243)
    with closing(connect(board='brief')) as conn:
        task_id = kb.create_task(conn, title='Brief card', assignee='default')
        kb.recompute_ready(conn)
    return 'brief', task_id


def _close_attempt(conn, task_id, *, outcome, error='boom', age_seconds=0):
    """Close the current attempt like the dispatcher's reclaim does, then requeue."""
    run = kb.claim_task(conn, task_id)
    run_id = run.current_run_id
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, 'owner_admitted',
                         {'db': 'state.db', 'session_id': f'local-attempt-{run_id}',
                          'request_id': f'kanban:["brief","{task_id}",{run_id}]'},
                         run_id=run_id)
    kb._end_run(conn, task_id, outcome=outcome, error=error)
    if age_seconds:
        conn.execute("UPDATE task_runs SET started_at=started_at-?, ended_at=ended_at-? WHERE id=?",
                     (age_seconds, age_seconds, run_id))
    conn.execute("UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL,"
                 " worker_pid=NULL, worker_started_at=NULL WHERE id=?", (task_id,))
    kb.recompute_ready(conn)
    return run_id


def _claimed_context(board, task_id):
    """Claim the next attempt and render the worker context it will read, as the
    worker's own first turn would (``build_worker_context`` is the real render path:
    the admission brief in ``gateway.session_kanban`` and the ``kanban context`` CLI)."""
    with closing(connect(board=board)) as conn:
        kb.claim_task(conn, task_id)
    with closing(connect(board=board)) as conn:
        return kb.build_worker_context(conn, task_id)


def _section(context):
    """The '## Session resume' section alone, or '' when the brief carries none."""
    _, _, tail = context.partition('## Session resume')
    if not tail:
        return ''
    return tail.split('\n## ', 1)[0]


def test_first_attempt_renders_no_brief(board):
    """Nothing was interrupted: the brief renders nothing, today's behaviour."""
    board_name, task_id = board
    context = _claimed_context(board_name, task_id)
    assert '## Session resume' not in context


def test_interrupted_attempt_gets_an_explicit_brief_with_the_flag_off(board, tmp_path):
    """The default path (kill switch off): the fresh session reads which attempt it
    follows, its outcome and error extract, and that its session is not continued."""
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        first = _close_attempt(conn, task_id, outcome='crashed', error='worker died mid-turn')
    section = _section(_claimed_context(board_name, task_id))
    assert 'NEW session' in section
    assert f'attempt {first} ended `crashed`' in section
    assert 'worker died mid-turn' in section
    assert 'resume_session` is off' in section
    # The brief never carries the previous session's id or any transcript content.
    assert f'local-attempt-{first}' not in section


@pytest.mark.parametrize('outcome', ['gave_up', 'blocked', 'completed'])
def test_human_facing_outcome_is_named_as_never_resumable(board, outcome):
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome=outcome)
    section = _section(_claimed_context(board_name, task_id))
    assert f'`{outcome}` is never resumable' in section
    assert 'NEW session' in section


def test_eligible_attempt_with_the_flag_on_states_the_continuation(board, tmp_path):
    """Flag on (a temp-home config only): the brief agrees with the gate — an eligible
    interruption continues the previous attempt's session."""
    (tmp_path / 'config.yaml').write_text(CONFIG_ON, encoding='utf-8')
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        first = _close_attempt(conn, task_id, outcome='crashed')
    section = _section(_claimed_context(board_name, task_id))
    assert f'attempt {first} ended `crashed`' in section
    assert 'continues the previous' in section


def test_error_extract_is_capped(board):
    """A pathological error line stays bounded: the dispatcher caps the error it
    records (here 4096 of 9000 chars), and the brief renders exactly that, marker
    included — ``_ctx_cap`` bounds anything a raw row could still carry."""
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome='crashed', error='x' * 9000)
    section = _section(_claimed_context(board_name, task_id))
    assert '… [truncated, 4904 chars omitted]' in section
    assert len(section) < 16 * 1024


def test_a_broken_gate_never_breaks_the_brief(board, monkeypatch):
    """Fail-safe: an unreadable gate drops the section, never the render."""
    from hermes_cli import kanban_session_resume
    monkeypatch.setattr(kanban_session_resume, 'decide_resume',
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('board gone')))
    board_name, task_id = board
    with closing(connect(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome='crashed')
    context = _claimed_context(board_name, task_id)
    assert '## Session resume' not in context
    assert '# Kanban task' in context  # the rest of the brief still renders