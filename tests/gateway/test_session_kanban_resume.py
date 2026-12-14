"""Conditional session resume after an interrupted Kanban attempt (R1 Option A).

The gateway side: the run_task wiring (eligible reclaim → the previous session;
gave_up / drift / kill-switch-off → a new session), the store-side boundary checks
(restorable receipt, safe and settled transcript, no pending approval, no unsettled
admission) and the identity check that refuses a drifted card before any restore.
"""
import asyncio
import json
import os
import sys
from contextlib import closing
from types import SimpleNamespace

import pytest

from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

from persistence.core.errors import AuthorityRefusal

CONFIG = {'model': {'default': 'loop-model', 'provider': 'custom'},
          'platform_toolsets': {'cli': ['terminal', 'file']},
          'agent': {'coding_context': 'focus'},
          'kanban': {'resume_session': True}}


@pytest.fixture(autouse=True)
def _no_real_bootstrap_dependency_activation(monkeypatch):
    """Neutralise this checkout's install layout, not the product.

    A default install checks the repo out INSIDE the real Hermes home
    (``INSTALL_DIR=$HERMES_HOME/hermes-agent``), so ``import hermes_bootstrap`` — which
    ``gateway.run`` performs at module level — probes ``<real home>/manifest.json`` and the
    home_io_guard refuses it before any turn can run. CI's checkout sits beside the home,
    so it never sees this; the pre-existing ``test_session_kanban.py`` fails identically
    here (same guard, same manifest path), which makes it an environment artifact, not a
    wiring defect. Stub the one PM call that reads outside the checkout, exactly as
    ``tests/cron/test_restart_safe_worker.py`` does; the rest of the bootstrap is a no-op
    for an in-process test. Applied only while ``hermes_bootstrap`` is un-imported, so a
    process whose gateway is already loaded keeps its real activation.
    """
    if 'hermes_bootstrap' in sys.modules:
        yield
        return
    import pm.environments
    monkeypatch.setattr(pm.environments, 'activate_dependencies', lambda root: None)
    yield


@pytest.fixture
def board(tmp_path, monkeypatch):
    """A board with one ready card, on the isolated homes the kanban surfaces read."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env',
                        lambda name: str(tmp_path) if name == 'default' else str(tmp_path / name))
    kb.create_board('resumed')  # explicit creation; connect() never creates a board (#43243)
    with closing(connect(board='resumed')) as conn:
        task_id = kb.create_task(conn, title='Resumed card', assignee='default',
                                 workspace_kind='dir', workspace_path=str(tmp_path / 'ws'))
        kb.recompute_ready(conn)
    (tmp_path / 'ws').mkdir()
    return 'resumed', task_id


def _connect():
    from hermes_cli.kanban_db_connect import connect
    return connect


def _close_attempt(conn, task_id, *, outcome):
    """Claim, admit to a session, close like the dispatcher's reclaim, requeue."""
    from hermes_cli import kanban_db as kb
    run = kb.claim_task(conn, task_id)
    run_id = run.current_run_id
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, 'owner_admitted',
                         {'db': 'state.db', 'session_id': f'local-attempt-{run_id}',
                          'request_id': f'kanban:["resumed","{task_id}",{run_id}]'},
                         run_id=run_id)
    kb._end_run(conn, task_id, outcome=outcome, error='interrupted')
    conn.execute("UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL,"
                 " worker_pid=NULL, worker_started_at=NULL WHERE id=?", (task_id,))
    kb.recompute_ready(conn)
    return run_id


def _events(board, task_id, kind=None):
    from hermes_cli.kanban_db_connect import connect
    sql = "SELECT kind, payload FROM task_events WHERE task_id=?"
    params = [task_id]
    if kind:
        sql += " AND kind=?"
        params.append(kind)
    with closing(connect(board=board)) as conn:
        rows = conn.execute(sql + " ORDER BY id", params).fetchall()
    return [(row[0], json.loads(row[1]) if row[1] else {}) for row in rows]


@pytest.fixture
def create_recorder(monkeypatch):
    """The new-session path, recorded: every fallback lands here."""
    calls = []

    def create_local_session(authority, actor, params, *, trusted_policy=None, trusted_secrets=None):
        calls.append({'params': params, 'policy': trusted_policy})
        return SimpleNamespace(session_id='owner-session', profile_id=str(authority.profile_id))

    monkeypatch.setattr('gateway.session_local.create_local_session', create_local_session)
    return calls


def _run_task(tmp_path, monkeypatch, board, task_id, *, config=CONFIG):
    """Claim the card and run the owner's ``run_task`` admission end to end."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from gateway.session_contract import SessionActor
    from gateway.session_kanban import run_task
    monkeypatch.setattr('gateway.run._load_gateway_config', lambda: config)
    from gateway.session_contract import AdmissionReceipt
    calls = []
    actor = SessionActor('owner', str(tmp_path), frozenset({'session:create'}), 'transport')

    async def submit(actor, submission, **kwargs):
        calls.append(('submit', submission))
        receipt = AdmissionReceipt('admission', submission.ref, 1, 'queued', None, 1, None)
        return receipt

    async def resume(ref, params):
        calls.append(('resume', ref))

    authority = SimpleNamespace(profile_id=str(tmp_path), persistence=storage_handle(tmp_path),
                                submit=submit)
    connection = SimpleNamespace(authority=authority, actor=actor, native_owner=True, resume=resume)
    with closing(connect(board=board)) as conn:
        run = kb.claim_task(conn, task_id)
        params = dict(board=board, task_id=task_id, run_id=run.current_run_id,
                      claim_lock=run.claim_lock)
    result = asyncio.run(run_task(connection, params))
    return result, calls


def test_reclaim_runs_the_previous_session(tmp_path, monkeypatch, board, create_recorder):
    """A reclaimed crashed attempt is continued: the new run resumes the previous
    session, journals the resumption on the card, and mints no new session."""
    board_name, task_id = board
    with closing(_connect()(board=board_name)) as conn:
        first = _close_attempt(conn, task_id, outcome='crashed')
    seen = []
    monkeypatch.setattr('gateway.session_kanban.resume_previous_session',
                        lambda authority, sid, policy: (seen.append(sid),
                                                        SimpleNamespace(session_id=sid))[1])
    result, calls = _run_task(tmp_path, monkeypatch, board_name, task_id)
    assert result['session_id'] == f'local-attempt-{first}'
    assert seen == [f'local-attempt-{first}'] and create_recorder == []
    admitted = _events(board_name, task_id, 'owner_admitted')
    assert admitted and admitted[-1][1]['session_id'] == f'local-attempt-{first}'
    resumed = _events(board_name, task_id, 'resume_session')
    assert len(resumed) == 1
    payload = resumed[0][1]
    assert payload['previous_run_id'] == first and payload['previous_outcome'] == 'crashed'
    assert payload['session_id'] == f'local-attempt-{first}'
    assert 'prompt' not in payload and 'text' not in payload  # no session content
    assert [kind for kind, _call in calls] == ['resume', 'submit']


def test_gave_up_starts_a_new_session_and_says_why(tmp_path, monkeypatch, board, create_recorder):
    board_name, task_id = board
    with closing(_connect()(board=board_name)) as conn:
        first = _close_attempt(conn, task_id, outcome='gave_up')
    result, _calls = _run_task(tmp_path, monkeypatch, board_name, task_id)
    assert result['session_id'] == 'owner-session'
    refused = _events(board_name, task_id, 'resume_session_refused')
    assert len(refused) == 1
    payload = refused[0][1]
    assert 'outcome_not_eligible:gave_up' in payload['reasons']
    assert payload['previous_run_id'] == first
    assert not _events(board_name, task_id, 'resume_session')


def test_kill_switch_off_keeps_todays_behaviour(tmp_path, monkeypatch, board, create_recorder):
    """Flag off: the eligible crashed attempt still gets a new session, and the card's
    event kinds are exactly what they were before this feature."""
    board_name, task_id = board
    with closing(_connect()(board=board_name)) as conn:
        _close_attempt(conn, task_id, outcome='crashed')
    config = {name: value for name, value in CONFIG.items() if name != 'kanban'}
    result, _calls = _run_task(tmp_path, monkeypatch, board_name, task_id, config=config)
    assert result['session_id'] == 'owner-session'
    # The card's own lifecycle kinds (created/claimed/owner_admitted) are today's
    # behaviour; neither of the feature's event kinds may appear with the switch off.
    kinds = {kind for kind, _payload in _events(board_name, task_id)}
    assert not kinds & {'resume_session', 'resume_session_refused'}


def test_refused_resume_application_falls_back_to_a_new_session(tmp_path, monkeypatch, board,
                                                                create_recorder):
    """The decision says resume, the restore refuses (authority): a new session, and the
    card records the refusal instead of failing the dispatch."""
    board_name, task_id = board
    with closing(_connect()(board=board_name)) as conn:
        first = _close_attempt(conn, task_id, outcome='crashed')

    def refuse(authority, sid, policy):
        raise AuthorityRefusal('admission_conflict')

    monkeypatch.setattr('gateway.session_kanban.resume_previous_session', refuse)
    result, _calls = _run_task(tmp_path, monkeypatch, board_name, task_id)
    assert result['session_id'] == 'owner-session'
    refused = _events(board_name, task_id, 'resume_session_refused')
    assert len(refused) == 1 and 'resume_application_failed' in refused[0][1]['reasons']
    assert refused[0][1]['previous_run_id'] == first


def test_new_session_brief_carries_the_resume_section(tmp_path, monkeypatch, board,
                                                      create_recorder):
    """Option B end to end on a temporary board: with the kill switch off the interrupted
    attempt is not restored, and the fresh session's own brief — frozen at admission
    inside the new policy's ``kanban_json`` — names the interruption and says why the
    transcript is not continued. The repli sûr and the brief are the same new session."""
    board_name, task_id = board
    with closing(_connect()(board=board_name)) as conn:
        first = _close_attempt(conn, task_id, outcome='crashed')
    config = {name: value for name, value in CONFIG.items() if name != 'kanban'}
    result, _calls = _run_task(tmp_path, monkeypatch, board_name, task_id, config=config)
    assert result['session_id'] == 'owner-session'
    context = json.loads(create_recorder[0]['policy'].kanban_json)['context']
    assert '## Session resume' in context
    assert f'attempt {first} ended `crashed`' in context
    assert 'interrupted' in context
    assert 'resume_session` is off' in context
    assert f'local-attempt-{first}' not in context  # never the previous session's id


def test_unsettled_tool_call_tip_is_not_a_safe_boundary():
    from gateway.session_kanban import _transcript_unsettled
    settled = [{'role': 'user', 'content': 'work'},
               {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1'}]},
               {'role': 'tool', 'tool_call_id': 'c1', 'content': 'ok'},
               {'role': 'assistant', 'content': 'done'}]
    assert not _transcript_unsettled(settled)
    mid_call = [{'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1'}, {'id': 'c2'}]},
                {'role': 'tool', 'tool_call_id': 'c1', 'content': 'ok'}]
    assert _transcript_unsettled(mid_call)  # c2 unanswered: not a safe boundary
    assert not _transcript_unsettled([{'role': 'assistant', 'content': 'plain'}])


def test_identity_drift_refuses_before_any_restore(claimed_policy):
    from dataclasses import replace
    from gateway.session_kanban import _require_resume_identity
    policy, _as_dict = claimed_policy
    _require_resume_identity(policy, policy)  # the unchanged identity passes
    with pytest.raises(AuthorityRefusal, match='resume_identity_changed'):
        _require_resume_identity(policy, replace(policy, model='some-other-model'))
    request = json.loads(policy.request_json)
    # The route pick (provider) and the reasoning effort are carried by the request
    # JSON, not by a policy attribute: a drift in either refuses there.
    for field, value in (('provider', 'other'), ('reasoning', 'high')):
        drifted_request = replace(policy,
                                  request_json=json.dumps({**request, field: value}))
        with pytest.raises(AuthorityRefusal, match='resume_identity_changed'):
            _require_resume_identity(policy, drifted_request)
    context = json.loads(policy.kanban_json)
    drifted = replace(policy, kanban_json=json.dumps({**context, 'workspace': '/moved'}))
    with pytest.raises(AuthorityRefusal, match='resume_identity_changed'):
        _require_resume_identity(policy, drifted)
    # A new run id and claim lock are the attempt identity, never the session's.
    rerun = replace(policy, kanban_json=json.dumps({**context, 'run_id': context['run_id'] + 7,
                                                    'claim_lock': 'new-lock'}))
    _require_resume_identity(policy, rerun)


class _FakeMessages:
    def __init__(self, rows):
        self._rows = rows

    def assert_resume_safe(self, target, *, max_messages, tip_only=False):
        return len(self._rows)

    def read_conversation(self, target, request=None):
        return self._rows


class _FakeAdmissions:
    def __init__(self, rows):
        self._rows = rows

    def list(self, session_id):
        return self._rows

    def find(self, **kwargs):
        return None


def _fake_authority(*, rows=(), admission_rows=()):
    calls = []
    store = SimpleNamespace(
        sessions=SimpleNamespace(get=lambda sid: None),
        bindings=SimpleNamespace(receipt=lambda sid: {}),
        admissions=_FakeAdmissions(admission_rows),
        messages=_FakeMessages(rows))
    adapter = SimpleNamespace(policies={})
    authority = SimpleNamespace(
        profile_id='profile-home', persistence=store,
        sessions={'local-prev': SimpleNamespace(source=SimpleNamespace(chat_id='chat-1'),
                                                route='route-1')},
        runner=SimpleNamespace(_evict_cached_agent=lambda route: calls.append(('evict', route))))
    return authority, adapter, calls


@pytest.fixture
def claimed_policy(tmp_path, monkeypatch):
    """``build_kanban_policy``'s frozen policy for a claimed card (run_task's shape),
    with its stored-receipt dict beside it for the identity comparison."""
    from dataclasses import asdict
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from gateway.session_contract import SessionActor
    from gateway.session_kanban import build_kanban_policy
    home = str(tmp_path / 'resume-policy-home')
    monkeypatch.setenv('HERMES_KANBAN_HOME', home)
    monkeypatch.setenv('HERMES_HOME', home)
    monkeypatch.delenv('HERMES_KANBAN_DB', raising=False)
    monkeypatch.delenv('HERMES_DELEGATED_CHILD', raising=False)
    monkeypatch.setattr('hermes_cli.profiles.resolve_profile_env',
                        lambda name: home if name == 'default' else os.path.join(home, name))
    kb.create_board('policy')
    with closing(connect(board='policy')) as conn:
        task_id = kb.create_task(conn, title='Unit', assignee='default',
                                 workspace_kind='dir', workspace_path=str(tmp_path / 'unit-ws'))
        kb.recompute_ready(conn)
        run = kb.claim_task(conn, task_id)
        params = dict(board='policy', task_id=task_id, run_id=run.current_run_id,
                      claim_lock=run.claim_lock)
    # build_policy refuses a cwd that is not an existing directory: the claimed card's
    # workspace must exist before its launch policy is frozen.
    (tmp_path / 'unit-ws').mkdir()
    actor = SessionActor('owner', home, frozenset({'session:create'}), 'transport')
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=home), actor=actor,
                                 native_owner=True)
    policy, _private = build_kanban_policy(connection, params, CONFIG)
    return policy, asdict(policy)


def _patch_restore(monkeypatch, adapter, receipt_policy, live_policy):
    """The restored route's live policy: the re-baptism replaces only ``kanban_json``,
    so it must be the same frozen policy class the route really holds."""
    from dataclasses import replace
    from gateway.config import Platform
    monkeypatch.setattr('gateway.session_local_recovery.restorable_receipt',
                        lambda authority, sid: ({'route': 'route-1', 'policy': receipt_policy},
                                                SimpleNamespace(session_id='local-prev')))
    monkeypatch.setattr('gateway.session_local_recovery.restore_local_session',
                        lambda authority, sid: SimpleNamespace(session_id=sid))
    monkeypatch.setattr('gateway.session_local_recovery.local_adapter_map',
                        lambda authority: {Platform.LOCAL: adapter})
    monkeypatch.setattr('gateway.session_policy.policy_for_source',
                        lambda runner, source: replace(live_policy, kanban_json='{"run_id": 1}'))


def test_resume_previous_session_re_baptises_only_the_run_identity(monkeypatch, claimed_policy):
    from gateway.session_kanban import resume_previous_session
    policy, as_dict = claimed_policy
    authority, adapter, calls = _fake_authority()
    _patch_restore(monkeypatch, adapter, as_dict, policy)
    ref = resume_previous_session(authority, 'local-prev', policy)
    assert ref.session_id == 'local-prev'
    # The route's live policy took this run's frozen card context; the receipt is untouched.
    assert json.loads(adapter.policies['chat-1'].kanban_json) == json.loads(policy.kanban_json)
    assert ('evict', 'route-1') in calls


def test_resume_previous_session_refuses_a_pending_approval(monkeypatch, claimed_policy):
    from approval import slash_confirm
    from gateway.session_kanban import resume_previous_session
    policy, as_dict = claimed_policy
    authority, adapter, _calls = _fake_authority()
    _patch_restore(monkeypatch, adapter, as_dict, policy)
    monkeypatch.setattr(slash_confirm, 'get_pending', lambda route: {'command': 'rm -rf'})
    with pytest.raises(AuthorityRefusal, match='resume_pending_approval'):
        resume_previous_session(authority, 'local-prev', policy)
    assert not adapter.policies  # nothing was published


def test_resume_previous_session_refuses_an_unsettled_admission(monkeypatch, claimed_policy):
    from gateway.session_kanban import resume_previous_session
    policy, as_dict = claimed_policy
    authority, adapter, _calls = _fake_authority(
        admission_rows=[SimpleNamespace(status='unknown')])
    _patch_restore(monkeypatch, adapter, as_dict, policy)
    with pytest.raises(AuthorityRefusal, match='resume_unsettled_admission'):
        resume_previous_session(authority, 'local-prev', policy)
    assert not adapter.policies


def test_resume_previous_session_refuses_an_unsettled_tool_call(monkeypatch, claimed_policy):
    from gateway.session_kanban import resume_previous_session
    policy, as_dict = claimed_policy
    rows = [SimpleNamespace(as_openai_message=lambda: {'role': 'assistant', 'content': '',
                                                       'tool_calls': [{'id': 'c1'}]})]
    authority, adapter, _calls = _fake_authority(rows=rows)
    _patch_restore(monkeypatch, adapter, as_dict, policy)
    with pytest.raises(AuthorityRefusal, match='resume_unsafe_transcript'):
        resume_previous_session(authority, 'local-prev', policy)
    assert not adapter.policies


def test_resume_previous_session_refuses_a_drifted_identity(monkeypatch, claimed_policy):
    from dataclasses import replace
    from gateway.session_kanban import resume_previous_session
    policy, as_dict = claimed_policy
    drifted = replace(policy, model='some-other-model')
    authority, adapter, _calls = _fake_authority()
    _patch_restore(monkeypatch, adapter, as_dict, policy)
    with pytest.raises(AuthorityRefusal, match='resume_identity_changed'):
        resume_previous_session(authority, 'local-prev', drifted)
    assert not adapter.policies