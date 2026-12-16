"""A completion the gateway admits while a `chat -q --max-budget-usd` run is attached.

A background process's exit (or an async delegation's result) carries no producer invocation identity,
so it used to run with no limit at all while a budgeted run was attached. Its owner is unknown: it is
refused before any model call (never charged to a guessed run), and no balance is kept on the session,
so a detach, reconnect or later resume never inherits spend.
"""
import asyncio
import threading

import pytest

from gateway.session_contract import Submission
from persistence_assembly import close_stores_under
from tests.gateway.test_session_end_delegations import _PROCESS, _deliver, _local
from tests.gateway.test_unviewed_completion_notes import _process_event, _target
from agent.subagents import background as delegation


@pytest.fixture(autouse=True)
def _no_delegations():
    delegation._reset_for_tests()
    yield
    delegation._reset_for_tests()


def _bound_ceilings(runner):
    from gateway.session_cli_turn import cli_turn
    seen = []

    async def handle(event):
        seen.append((event.text, cli_turn(event.message_id).get('spend_ceiling')))
        return 'ok'
    runner._handle_message = handle
    return seen


UNATTRIBUTED = {'require_pricing': True, 'spent_usd': 0.0, 'unmetered': True, 'unattributed': True}


@pytest.mark.asyncio
async def test_completion_while_a_budgeted_run_is_attached_is_refused_not_charged(tmp_path, monkeypatch):
    from gateway.session_contract import SessionActor
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _bound_ceilings(runner)
        other = SessionActor(actor.subject, actor.profile_id, actor.capabilities, 'second-client')
        snapshot = await authority.attach(actor, ref)
        await authority.attach(other, ref)
        mine = {'usd': 1.0, 'require_pricing': False, 'spent_usd': 0.25, 'unmetered': False}
        theirs = {'usd': 2.0, 'require_pricing': True, 'spent_usd': 0.5, 'unmetered': False}
        await authority.submit(actor, Submission('a-1', ref, {'text': 'A', 'finite': True, 'spend_ceiling': mine}, 'queue'))
        await authority.submit(other, Submission('b-1', ref, {'text': 'B', 'finite': True, 'spend_ceiling': theirs}, 'queue'))
        await authority._drain(ref)
        assert seen[:2] == [('A', mine), ('B', theirs)], 'each viewer runs under exactly its own balance'
        await _deliver(runner, authority, ref, _PROCESS)  # a process notice that resumes nothing (watch-match shape)
        await authority._drain(ref)
        assert seen[2][1] == {'usd': 1.0, **UNATTRIBUTED}, 'an unknown process\'s notice is refused too, not run unbounded'
        evt = _process_event(authority, ref, target, 'proc_shared')
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_shared', evt) is True
        await authority._drain(ref)
        assert seen[3][1] == {'usd': 1.0, **UNATTRIBUTED}, 'owner unknown: refused, strict, never a guessed balance'
        await authority.submit(actor, Submission('a-2', ref, {'text': 'A2', 'finite': True, 'spend_ceiling': mine}, 'queue'))
        await authority.submit(other, Submission('b-2', ref, {'text': 'B2', 'finite': True, 'spend_ceiling': theirs}, 'queue'))
        await authority._drain(ref)
        assert seen[4:6] == [('A2', mine), ('B2', theirs)], 'nothing settled into either viewer'

        await authority.detach(actor, snapshot.subscription_id)
        evt = _process_event(authority, ref, target, 'proc_one_left')
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_one_left', evt) is True
        await authority._drain(ref)
        assert seen[6][1] == {'usd': 2.0, **UNATTRIBUTED}, 'the detached viewer\'s limit is gone'

        fresh = {'usd': 3.0, 'require_pricing': False, 'spent_usd': 0.0, 'unmetered': False}
        await authority.attach(actor, ref)  # a new invocation reconnects as the same actor
        await authority.submit(actor, Submission('a-3', ref, {'text': 'A3', 'finite': True, 'spend_ceiling': fresh}, 'queue'))
        await authority._drain(ref)
        assert seen[7] == ('A3', fresh), 'no balance carried across detach/reconnect'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_no_budgeted_viewer_left_means_completions_and_resumes_run_unbound(tmp_path, monkeypatch):
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _bound_ceilings(runner)
        snapshot = await authority.attach(actor, ref)
        ceiling = {'usd': 1.0, 'require_pricing': True, 'spent_usd': 0.25, 'unmetered': False}
        await authority.submit(actor, Submission('oneshot-1', ref, {'text': 'Q', 'finite': True,
                                                                   'spend_ceiling': ceiling}, 'queue'))
        await authority._drain(ref)
        await authority.detach(actor, snapshot.subscription_id)
        await authority.attach(actor, ref)  # reconnect before the next event can prune stale state
        evt = _process_event(authority, ref, target, 'proc_after')
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_after', evt) is True
        await authority._drain(ref)
        await authority.submit(actor, Submission('resume-1', ref, {'text': 'R'}, 'queue'))
        await authority._drain(ref)
        assert [c for _t, c in seen] == [ceiling, {'usd': 0.0, **UNATTRIBUTED}, None], \
            'a budgeted run\'s session refuses unknown work after it leaves; a plain turn runs unbound'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_refused_budget_retry_cannot_restrict_a_plain_viewer(tmp_path, monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _bound_ceilings(runner)
        await authority.attach(actor, ref)
        await authority.submit(actor, Submission('plain', ref, {'text': 'Q'}, 'queue'))
        await authority._drain(ref)
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await authority.submit(actor, Submission('plain', ref, {'text': 'Q', 'finite': True,
                'spend_ceiling': {'usd': 2.0, 'require_pricing': True}}, 'queue'))
        evt = _process_event(authority, ref, target, 'proc_retry')
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_retry', evt) is True
        await authority._drain(ref)
        assert [c for _t, c in seen] == [None, None]
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


def test_unattributed_ceiling_refuses_before_the_first_call():
    from types import SimpleNamespace
    from agent.spend_ceiling import UNPRICED_EXIT_REASON, bind, stop_before_call
    agent = SimpleNamespace(session_estimated_cost_usd=0.0, session_api_calls=0, session_cost_status='estimated',
                            model='m', provider=None, base_url=None, api_key=None)
    bind(agent, 1.0, True, 0.0, True, unattributed=True)
    reason, message, report = stop_before_call(agent, 0)
    assert (reason, report['cause']) == (UNPRICED_EXIT_REASON, 'owner_unknown') and 'attributed' in message
    bind(agent, 1.0, True)  # the next turn binds afresh: nothing carries
    assert agent.spend_ceiling_unattributed is False


def _spawning(runner, spawns):
    """Each executed turn starts the background work named for its text, through the same recording
    call the process and delegation spawn sites make (``agent.spend_ceiling.record_producer``)."""
    from agent.spend_ceiling import record_producer
    from gateway.session_cli_turn import cli_turn
    seen = []

    async def handle(event):
        seen.append((event.text, cli_turn(event.message_id).get('spend_ceiling')))
        for kind, key in spawns.get(event.text, ()):
            record_producer(kind, key)
        return 'ok'
    runner._handle_message = handle
    return seen


@pytest.mark.asyncio
async def test_background_results_run_under_their_exact_producer(tmp_path, monkeypatch):
    from gateway.session_contract import SessionActor
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _spawning(runner, {'PLAIN': [('process', 'proc_plain')],
                                  'BUDGET': [('process', 'proc_budget'), ('process', 'proc_late')]})
        plain = SessionActor(actor.subject, actor.profile_id, actor.capabilities, 'plain-client')
        budgeted = await authority.attach(actor, ref)
        await authority.attach(plain, ref)
        mine = {'usd': 1.0, 'require_pricing': False, 'spent_usd': 0.25, 'unmetered': False}
        await authority.submit(plain, Submission('p-1', ref, {'text': 'PLAIN'}, 'queue'))
        await authority.submit(actor, Submission('a-1', ref, {'text': 'BUDGET', 'finite': True,
                                                               'spend_ceiling': mine}, 'queue'))
        await authority._drain(ref)

        async def complete(name):
            evt = _process_event(authority, ref, target, name)
            assert await runner._deliver_completion_notification(f'[finished] RESULT_{name}', evt) is True
            await authority._drain(ref)
            return seen[-1][1]
        assert await complete('proc_plain') is None, 'known unbudgeted work runs as before beside a budgeted viewer'
        assert await complete('proc_budget') == mine, 'its own run\'s limit and balance, nobody else\'s'
        assert await complete('proc_unknown') == {'usd': 1.0, **UNATTRIBUTED}, 'unknown producer: refused'
        await authority.detach(actor, budgeted.subscription_id)
        assert await complete('proc_late') == {'usd': 1.0, **UNATTRIBUTED}, 'detaching never unbudgets it'
        assert await complete('proc_unknown_2') == {'usd': 0.0, **UNATTRIBUTED}, \
            'no budgeted run left, but this session had one: unknown work fails closed'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_messaging_completion_uses_its_producer_off_loop(monkeypatch):
    from types import SimpleNamespace
    from agent import spend_ceiling
    from gateway.session_cli_turn import attached_spend_row, turn_message_id
    held = {'usd': 2.0, 'require_pricing': True, 'spent_usd': 2.0, 'unmetered': False}
    live = SimpleNamespace(spend_limits={'sub-a': held}, spend_owners={})
    authority, ref = SimpleNamespace(sessions={'s': live}), SimpleNamespace(session_id='s')
    identity = '["completion","proc-a",""]'
    descriptor = {'identity': identity, 'identities': [identity, '["completion","proc-b",""]']}
    row = {'admission_id': 'gateway-row', 'payload': {'native_text_v1': {'automation': descriptor}}}
    readers = []

    def read(home):
        readers.append(threading.get_ident())
        return {'process:proc-a': ['sub-a', 2.0], 'process:proc-b': ['sub-a', 2.0]}

    monkeypatch.setattr(spend_ceiling, '_durable_read', read)
    committed, producer, subscription = await attached_spend_row(authority, ref, row)
    assert committed.get('spend_ceiling') == held
    assert producer == ('sub-a', 2.0) and subscription == 'sub-a'
    assert turn_message_id(row) == identity
    assert len(readers) == 1 and threading.get_ident() not in readers


def test_folded_and_watch_results_resolve_every_producer():
    import json
    from types import SimpleNamespace
    from agent.spend_ceiling import producer_scope, record_producer
    from gateway.session_cli_turn import attached_spend_row
    held = {'usd': 2.0, 'require_pricing': True, 'spent_usd': 0.5, 'unmetered': False}
    live = SimpleNamespace(spend_limits={'sub-a': dict(held)}, spend_owners={})
    authority, ref = SimpleNamespace(sessions={'s': live}), SimpleNamespace(session_id='s')
    with producer_scope(('sub-a', 2.0)):
        record_producer('process', 'w-budget')
        record_producer('delegation', 'd-budget')
    with producer_scope((None, None)):
        record_producer('process', 'w-plain')

    def row(*identities):
        ids = [json.dumps(list(i), separators=(',', ':')) for i in identities]
        return {'payload': {'text': 't', 'local_automation_v1': {'identity': ids[0], 'identities': ids}}}
    bound = lambda r: asyncio.run(attached_spend_row(authority, ref, r))[0].get('spend_ceiling')
    assert bound(row(('watch_match', 'w-plain', '1'))) is None
    assert bound(row(('watch_match', 'w-budget', '1'), ('async_delegation', 'd-budget', ''))) == held
    assert bound(row(('completion', 'w-budget', ''), ('completion', 'w-plain', ''))) == held, \
        'one budgeted run plus known unbudgeted work stays that run\'s'
    assert bound(row(('completion', 'w-budget', ''), ('completion', 'w-nowhere', ''))) == {'usd': 2.0, **UNATTRIBUTED}
    with producer_scope(('sub-b', 5.0)):
        record_producer('process', 'w-other')
    assert bound(row(('completion', 'w-budget', ''), ('completion', 'w-other', ''))) == {'usd': 2.0, **UNATTRIBUTED}, \
        'two runs folded together are never charged to either'



def test_a_run_that_abandoned_an_in_flight_subagent_refuses_its_attached_completions(monkeypatch):
    """Its settled turn reported a child still running: the completion of work that run started binds
    ``spend_unresolved`` and is refused before its first call on any budget; another attached run's
    balance and completions are untouched."""
    import json
    from types import SimpleNamespace
    from agent import spend_ceiling
    from gateway.session_cli_turn import (attached_spend_row, bind_turn_spend_ceiling, cli_turn_scope,
                                          invocation_balance, settle_attached_spend)
    monkeypatch.setattr("agent.usage_pricing.has_known_pricing", lambda *a, **k: True)
    live = SimpleNamespace(spend_limits={s: {'usd': 1.0, 'require_pricing': False, 'spent_usd': 0.1, 'unmetered': False}
                                         for s in ('sub-a', 'sub-b')}, spend_owners={})
    authority, ref = SimpleNamespace(sessions={'s': live}), SimpleNamespace(session_id='s')
    for sub, key in (('sub-a', 'd-a'), ('sub-b', 'd-b')):
        with spend_ceiling.producer_scope((sub, 1.0)):
            spend_ceiling.record_producer('delegation', key)
    report = {'ceiling_usd': 1.0, 'estimated_usd': 0.2, 'model_calls': 1, 'cost_status': 'unknown', 'spend_unresolved': True}
    import io
    from agent.managed_worker import accept_result, encode_frame, read_frame, result_frame
    frame = result_frame({'final_response': 'done', 'api_calls': 1, 'spend_ceiling': report})
    wire = read_frame(io.BytesIO(encode_frame({'type': 'result', 'result': frame})))
    accepted, _ = accept_result(wire['result'])
    settle_attached_spend(authority, ref, 'sub-a', {'result': accepted})
    assert invocation_balance(live, 'sub-a')['spend_unresolved'] is True
    assert 'spend_unresolved' not in invocation_balance(live, 'sub-b'), 'another run never reads it'

    def run(key):
        ident = json.dumps(['async_delegation', key, ''], separators=(',', ':'))
        committed, _producer, _sub = asyncio.run(attached_spend_row(
            authority, ref, {'payload': {'text': 't', 'local_automation_v1': {'identity': ident}}}))
        agent = SimpleNamespace(model='m', provider='custom', base_url=None, api_key=None, api_mode='chat_completions',
                                session_estimated_cost_usd=0.0, session_api_calls=0, session_cost_status='estimated')
        with cli_turn_scope(ident, committed):
            bind_turn_spend_ceiling(SimpleNamespace(_ctx=SimpleNamespace(inbound_message_id=ident)), agent)
        return spend_ceiling.stop_before_call(agent, 0)
    refused = run('d-a')
    assert refused and refused[2]['cause'] == 'child_unresolved' and refused[2]['spend_unresolved'] is True
    assert run('d-b') is None, 'the other run\'s completion still runs'


@pytest.mark.asyncio
async def test_restart_eviction_and_worker_spawns_keep_budgeted_work_bounded(tmp_path, monkeypatch):
    """The gateway's memory is gone (restart, eviction, a worker's own process): a budgeted run's work is
    still refused, a plain session's unknown work still runs unbound."""
    import json
    from agent import spend_ceiling
    from gateway.session_managed_worker import worker_turn_scope
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _spawning(runner, {'BUDGET': [('process', 'proc_budget')]})
        await authority.attach(actor, ref)
        mine = {'usd': 1.0, 'require_pricing': False, 'spent_usd': 0.0, 'unmetered': False}
        await authority.submit(actor, Submission('a-1', ref, {'text': 'BUDGET', 'finite': True,
                                                               'spend_ceiling': mine}, 'queue'))
        await authority._drain(ref)
        frame = {'policy': {'request_json': json.dumps({'producer_v1': ['sub-w', 1.0]})}}
        with monkeypatch.context() as m, worker_turn_scope(frame):  # a managed worker's own spawn
            m.setattr('agent.runtime_session_store.is_worker_process', lambda: True)
            spend_ceiling.record_producer('process', 'proc_worker')
        spend_ceiling._PRODUCED.clear()  # restart / eviction: nothing in gateway memory
        authority.sessions[ref.session_id].spend_limits.clear()  # and no subscription survives it

        async def complete(name):
            evt = _process_event(authority, ref, target, name)
            assert await runner._deliver_completion_notification(f'[finished] RESULT_{name}', evt) is True
            await authority._drain(ref)
            return seen[-1][1]
        refused = {'usd': 0.0, **UNATTRIBUTED}
        assert (await complete('proc_budget'))['unattributed'] is True, 'durable budgeted producer: refused'
        assert (await complete('proc_worker'))['unattributed'] is True, 'worker-recorded producer: refused'
        assert await complete('proc_lost') == refused, 'unknown work in a once-budgeted session fails closed'
        with pytest.raises(ValueError, match='invalid_managed_worker_bootstrap'):
            with worker_turn_scope({'policy': {'request_json': json.dumps({'producer_v1': ['sub', None]})}}):
                pass
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


def test_a_malformed_durable_producer_reads_as_unknown(tmp_path, monkeypatch):
    """The durable record is narrowed like ``producer_v1``: a bad entry is an unknown producer (refused
    in a once-budgeted session), never a tuple that crashes the turn when hashed."""
    import json
    from agent.spend_ceiling import producer_of
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    bad = {'p:list': [['x'], 1.0], 'p:half': ['sub', None], 'p:bool': ['sub', True], 'p:long': ['a', 1.0, 2]}
    (tmp_path / 'spend_producers.json').write_text(json.dumps(
        {'work': {**bad, 'p:ok': ['sub', 2.0], 'p:plain': [None, None]}, 'sessions': {}}))
    assert [producer_of('p', k.split(':')[1]) for k in bad] == [None] * len(bad)
    assert (producer_of('p', 'ok'), producer_of('p', 'plain')) == (('sub', 2.0), None), \
        'only a budgeted producer is read back: the file can never unbind work'


@pytest.mark.asyncio
async def test_settled_balance_reaches_only_its_own_run_and_owners_end_with_it(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gateway.session_cli_turn import settle_attached_spend
    from gateway.session_contract import SessionActor
    from gateway.session_usage import stats
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        _target(runner, authority, ref)
        _spawning(runner, {'BUDGET': [('process', 'proc_budget')]})
        other = SessionActor(actor.subject, actor.profile_id, actor.capabilities, 'other-client')
        mine, theirs = await authority.attach(actor, ref), await authority.attach(other, ref)
        await authority.submit(actor, Submission('a-1', ref, {'text': 'BUDGET', 'finite': True, 'spend_ceiling':
            {'usd': 1.0, 'require_pricing': False, 'spent_usd': 0.25, 'unmetered': False}}, 'queue'))
        await authority.submit(other, Submission('b-1', ref, {'text': 'B', 'finite': True, 'spend_ceiling':
            {'usd': 2.0, 'require_pricing': False, 'spent_usd': 0.0, 'unmetered': False}}, 'queue'))
        await authority._drain(ref)
        live = authority.sessions[ref.session_id]
        assert live.spend_owners == {}, 'an executed admission keeps no owner entry'
        # The gateway settles a completion of proc_budget (this client never ran it) into run A's balance.
        settle_attached_spend(authority, ref, mine.subscription_id,
                              {'result': {'api_calls': 1, 'spend_ceiling': {'estimated_usd': 0.7, 'model_calls': 1,
                                                                             'cost_status': 'estimated'}}})

        async def read(subscription, who):
            conn = SimpleNamespace(authority=authority, actor=who, subscriptions={ref.session_id: subscription})
            return (await stats(conn, ref, {'session_id': ref.session_id})).get('invocation_spend')
        assert await read(mine.subscription_id, actor) == {'spent_usd': 0.7, 'unmetered': False}
        assert await read(mine.subscription_id, actor) == {'spent_usd': 0.7, 'unmetered': False}, 'a re-read is idempotent'
        assert await read(theirs.subscription_id, other) == {'spent_usd': 0.0, 'unmetered': False}, 'never A\'s spend'
        assert await read(None, actor) is None
        await authority.submit(actor, Submission('a-2', ref, {'text': 'A2', 'finite': True, 'spend_ceiling':
            {'usd': 1.0, 'require_pricing': False, 'spent_usd': 0.25, 'unmetered': False}}, 'queue'))
        assert live.spend_owners  # queued, not yet executed
        await authority.detach(actor, mine.subscription_id)
        assert mine.subscription_id not in live.spend_limits and live.spend_owners == {}, 'detach drops its owners'
        assert await read(mine.subscription_id, actor) is None
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_lost_forged_or_misfiled_records_never_unbind_a_budgeted_session(tmp_path, monkeypatch):
    """The budgeted mark is the session's own admission row, not a capped file entry: a restart with the
    producer file deleted, forged to unbudgeted, or written under another profile's home still refuses the
    budgeted session's work, while a plain session's unknown work runs unbound and unbudgeted spawns
    write nothing."""
    import json
    from agent import spend_ceiling
    from gateway.session_local import create_local_session
    from gateway.session_managed_worker import worker_turn_scope
    home_a, home_b = tmp_path / 'a', tmp_path / 'b'
    home_a.mkdir(), home_b.mkdir()
    runner, authority, ref, actor = await _local(home_a, monkeypatch)
    try:
        plain_ref = create_local_session(authority, actor, dict(request_id='plain', source='cli', model='fixture',
                                                                toolsets=[]))
        seen = _spawning(runner, {'BUDGET': [('process', 'proc_budget')], 'PLAIN': [('process', 'proc_plain')]})
        await authority.attach(actor, ref)
        mine = {'usd': 1.0, 'require_pricing': False, 'spent_usd': 0.0, 'unmetered': False}
        await authority.submit(actor, Submission('a-1', ref, {'text': 'BUDGET', 'finite': True,
                                                               'spend_ceiling': mine}, 'queue'))
        await authority.submit(actor, Submission('p-1', plain_ref, {'text': 'PLAIN'}, 'queue'))
        await authority._drain(ref)
        await authority._drain(plain_ref)
        frame = {'policy': {'request_json': json.dumps({'producer_v1': [None, None]})}}
        with monkeypatch.context() as m, worker_turn_scope(frame):  # an unbudgeted worker spawn
            m.setattr('agent.runtime_session_store.is_worker_process', lambda: True)
            spend_ceiling.record_producer('process', 'proc_worker_plain')
        record = home_a / 'spend_producers.json'
        assert list(json.loads(record.read_text())['work']) == ['process:proc_budget'], 'unbudgeted spawns write nothing'
        record.rename(home_b / 'spend_producers.json')  # misfiled under another profile's home

        def restart():
            spend_ceiling._PRODUCED.clear()
            for sid in (ref.session_id, plain_ref.session_id):
                live = authority.sessions[sid]
                live.spend_limits.clear()
                live.budgeted_run = None

        async def complete(target_ref, name):
            evt = _process_event(authority, target_ref, _target(runner, authority, target_ref), name)
            assert await runner._deliver_completion_notification(f'[finished] RESULT_{name}', evt) is True
            await authority._drain(target_ref)
            return seen[-1][1]
        refused = {'usd': 0.0, **UNATTRIBUTED}
        restart()
        assert await complete(ref, 'proc_budget') == refused, 'record under another profile: still refused'
        record.write_text(json.dumps({'work': {'process:proc_budget': [None, None]}}))
        restart()
        assert await complete(ref, 'proc_budget') == refused, 'forged unbudgeted record: still refused'
        record.unlink()
        restart()
        assert await complete(ref, 'proc_budget') == refused, 'record deleted: still refused'
        assert await complete(plain_ref, 'proc_plain') is None, 'a plain session\'s unknown work runs unbound'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('lost', ['none', 'detach', 'restart', 'restart_alone'])
async def test_queued_budgeted_turn_keeps_its_runs_settled_balance_or_is_refused(tmp_path, monkeypatch, lost):
    """Two turns of one budgeted run queue together; the first settles $1.10 against a $1 limit. The second
    runs under that balance while attached. Once the balance is gone (a restart: it lived only in gateway
    memory; a detach drops it) it is refused unless the ledger proves nothing ran ahead of it, never bound
    to the $0.20 its client reported at submission."""
    from gateway import session_cli_turn
    from agent import spend_ceiling
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        seen, live = [], authority.sessions[ref.session_id]

        async def handle(event):
            seen.append((event.text, session_cli_turn.cli_turn(event.message_id).get('spend_ceiling')))
            for held in live.spend_limits.values() if event.text == 'A1' else ():
                held['spent_usd'] = 1.10  # its metered calls settle into the run's balance
            return 'ok'
        runner._handle_message = handle
        real = session_cli_turn.attached_spend_row

        async def at_execution(authority_, ref_, row):
            if row['payload'].get('text') == 'A2' and lost.startswith('restart'):
                spend_ceiling._PRODUCED.clear()  # the gateway's memory is gone, the SQLite ledger stays
                live.spend_limits.clear(), live.spend_owners.clear()
                live.budgeted_run = None
            return await real(authority_, ref_, row)
        monkeypatch.setattr(session_cli_turn, 'attached_spend_row', at_execution)
        snapshot = await authority.attach(actor, ref)
        reported = {'usd': 1.0, 'require_pricing': False, 'spent_usd': 0.2, 'unmetered': False}
        if lost != 'restart_alone':
            await authority.submit(actor, Submission('a-1', ref, {'text': 'A1', 'finite': True,
                                                                   'spend_ceiling': reported}, 'queue'))
        await authority.submit(actor, Submission('a-2', ref, {'text': 'A2', 'finite': True,
                                                               'spend_ceiling': reported}, 'queue'))
        if lost == 'detach':
            await authority.detach(actor, snapshot.subscription_id)
        await authority._drain(ref)
        bound = dict(seen)['A2']
        if lost == 'restart_alone':
            assert bound == reported, 'nothing ran ahead of it: its own reported total is current'
        elif lost in ('restart', 'detach'):
            assert dict(seen)['A1'] == reported
            assert bound == {'usd': 1.0, **UNATTRIBUTED}, 'balance unprovable: refused, not the stale report'
        else:
            assert bound == {**reported, 'spent_usd': 1.10}, 'the run\'s settled balance, not the stale report'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('detached', [True, False])
async def test_cold_budget_history_reads_off_loop_and_a_budgeted_run_admitted_meanwhile_wins(
        tmp_path, monkeypatch, detached):
    """A session's first unattributed completion reads its budget history in a worker. The owner loop keeps
    admitting meanwhile, and a budgeted run admitted during that read (attached or already gone) refuses
    the completion although the read, taken before that admission committed, found none."""
    from gateway.session_contract import SessionActor
    from gateway.session_persistence import authority_persistence
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        seen = _bound_ceilings(runner)
        admissions = authority_persistence(authority).admissions
        read, entered, release, readers = admissions.has_budgeted_run, threading.Event(), threading.Event(), []

        def held_read(*, session_id):
            found = read(session_id=session_id)  # snapshot before the budgeted admission below commits
            readers.append(threading.get_ident())
            entered.set()
            assert release.wait(5), 'the owner loop never came back to release the read'
            return found
        monkeypatch.setattr(admissions, 'has_budgeted_run', held_read)
        budgeter = SessionActor(actor.subject, actor.profile_id, actor.capabilities, 'budgeted-client')
        await authority.attach(actor, ref)  # a plain viewer stays attached throughout
        budgeted = await authority.attach(budgeter, ref)
        await _deliver(runner, authority, ref, _PROCESS)  # its producer is recorded nowhere
        assert authority.sessions[ref.session_id].budgeted_run is None, 'cold: history not read yet'
        drain = asyncio.create_task(authority._drain(ref))
        assert await asyncio.to_thread(entered.wait, 5), 'the cold history read never started'
        await authority.submit(budgeter, Submission('a-1', ref, {'text': 'BUDGET', 'finite': True, 'spend_ceiling':
            {'usd': 1.0, 'require_pricing': False, 'spent_usd': 0.0, 'unmetered': False}}, 'queue'))
        if detached:
            await authority.detach(budgeter, budgeted.subscription_id)
        assert not drain.done(), 'the completion waits for its history read, not the loop'
        release.set()
        await drain
        assert readers and threading.get_ident() not in readers, 'history is read off the owner loop'
        bound = [ceiling for text, ceiling in seen if 'RESULT_proc_lc7' in text]
        assert bound == [{'usd': 0.0 if detached else 1.0, **UNATTRIBUTED}], \
            'a budgeted run admitted during the read owns the session: the completion is refused'
        assert authority.sessions[ref.session_id].budgeted_run is True
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_plain_managed_run_after_a_ceiling_keeps_its_completion_unbound(tmp_path, monkeypatch):
    """A session ran a --max-budget-usd run, then a plain run in a managed worker started background work.
    The worker's memory ends with its turn: that completion still runs unbound after the worker exits,
    while the budgeted run's own work and work recorded nowhere stay refused."""
    import json
    from agent import spend_ceiling
    from gateway.session_cli_turn import cli_turn
    from gateway.session_managed_worker import worker_producer_frame, worker_turn_scope
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen, relayed = [], []

        async def managed_turn(event):  # the worker side of a managed turn, in its own memory
            seen.append((event.text, cli_turn(event.message_id).get('spend_ceiling')))
            if event.text in ('BUDGET', 'PLAIN'):
                from io import BytesIO
                from agent.managed_worker import WorkerChannel, read_frame
                key, pipe = f'proc_{event.text.lower()}', BytesIO()
                channel = WorkerChannel(pipe)
                request = {'producer_v1': list(spend_ceiling.current_producer())}
                with monkeypatch.context() as m, worker_turn_scope({'policy': {'request_json': json.dumps(request)}}), \
                        spend_ceiling.relay_unbudgeted(lambda kind, k: channel.send('producer', kind=kind, key=k)):
                    m.setattr('agent.runtime_session_store.is_worker_process', lambda: True)
                    spend_ceiling.record_producer('process', key)
                spend_ceiling._PRODUCED.pop(('process', key), None)  # the worker exits with its turn
                pipe.seek(0)
                frames = [read_frame(pipe)] if pipe.getvalue() else []
                relayed.extend(frames)
                assert all(worker_producer_frame(f) for f in frames)  # the owner's frame loop (execute_managed)
            return 'ok'
        runner._handle_message = managed_turn
        budgeted = await authority.attach(actor, ref)
        await authority.submit(actor, Submission('a-1', ref, {'text': 'BUDGET', 'finite': True, 'spend_ceiling':
            {'usd': 1.0, 'require_pricing': False, 'spent_usd': 0.0, 'unmetered': False}}, 'queue'))
        await authority._drain(ref)
        await authority.detach(actor, budgeted.subscription_id)
        await authority.submit(actor, Submission('p-1', ref, {'text': 'PLAIN'}, 'queue'))
        await authority._drain(ref)
        assert relayed == [{'type': 'producer', 'kind': 'process', 'key': 'proc_plain'}], 'only unbudgeted work is relayed'
        assert not json.loads((tmp_path / 'spend_producers.json').read_text())['work'].get('process:proc_plain'), \
            'the durable record still holds budgeted producers only'

        async def complete(name):
            evt = _process_event(authority, ref, target, name)
            assert await runner._deliver_completion_notification(f'[finished] RESULT_{name}', evt) is True
            await authority._drain(ref)
            return seen[-1][1]
        assert await complete('proc_plain') is None, 'the plain run\'s completion runs unbound after its worker exits'
        with spend_ceiling.producer_scope(('sub-w', 1.0)):  # a frame from a budgeted turn's worker
            assert worker_producer_frame({'type': 'producer', 'kind': 'process', 'key': 'proc_budget'})
        assert not worker_producer_frame({'type': 'producer', 'kind': 'watch', 'key': 'proc_budget'}), 'unknown kind'
        assert (await complete('proc_budget'))['unattributed'] is True, 'the budgeted run\'s work stays refused'
        assert await complete('proc_nowhere') == {'usd': 0.0, **UNATTRIBUTED}, 'unknown work still fails closed'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
