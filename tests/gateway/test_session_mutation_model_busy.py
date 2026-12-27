"""A model pick on a session with a running turn lands for the next turn (RT-12, #138771)."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from tests.waiting import async_wait_until
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation, session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _owner(tmp_path, monkeypatch, handle):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from hermes_cli import model_switch
    monkeypatch.setattr(run, '_load_gateway_config', lambda *a: {})
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=True, new_model=k['raw_input'], target_provider='custom', base_url='http://127.0.0.1:9/v1'))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _handle_message=handle,
                             _resolve_session_agent_runtime=lambda **k: ('frozen', {}))
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner', persistence=storage_handle(db.scope.profile_dir),
                                 epoch=db.runtime.begin_epoch(instance_id='owner'))
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(request_id='m', source='gui', cwd=str(tmp_path),
                                                            model='frozen', toolsets=[]))
    return store, db, authority, owner, ref


def _running_model(authority, ref):
    from gateway.config import Platform
    from gateway.session_local_recovery import local_adapter_map
    live = authority.sessions[ref.session_id]
    return local_adapter_map(authority)[Platform.LOCAL].policies[live.source.chat_id].model


@pytest.mark.asyncio
async def test_model_pick_during_a_running_turn_applies_to_the_next_turn(tmp_path, monkeypatch):
    from gateway.session_contract import Submission
    started, release = threading.Event(), asyncio.Event()
    seen = []
    state = {}

    async def handle(event):
        seen.append((event.text, _running_model(state['authority'], state['ref'])))
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    state.update(authority=authority, ref=ref)
    try:
        first = await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
        snap = session_row(db, ref.session_id)
        reply = await owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'pick', 'expected_revision': snap['runtime_revision'],
            'expected_generation': snap['runtime_generation'], 'operation': 'model', 'payload': {'model': 'picked'}}})
        assert 'result' in reply, reply
        assert reply['result']['status'] == 'deferred'
        # The running turn keeps its route.
        assert _running_model(authority, ref) == 'frozen'
        release.set()
        await async_wait_until(
            lambda: db.admissions.get(admission_id=first.admission_id).status == 'terminal',
            timeout=10, what='the running turn settled')
        await async_wait_until(lambda: _running_model(authority, ref) == 'picked',
                               timeout=10, what='the pick published at the turn boundary')
        second = await authority.submit(owner.actor, Submission('next', ref, {'text': 'NEXT'}, 'queue'))
        await async_wait_until(
            lambda: db.admissions.get(admission_id=second.admission_id).status == 'terminal',
            timeout=10, what='the next turn ran')
        assert seen == [('RUNNING', 'frozen'), ('NEXT', 'picked')]
        assert session_row(db, ref.session_id)['model'] == 'picked'
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_revision_conflict_refusal_carries_the_fresh_fences(tmp_path, monkeypatch):
    async def handle(event):
        return 'ok'
    store, db, _authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    try:
        snap = session_row(db, ref.session_id)
        reply = await owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'stale', 'expected_revision': snap['runtime_revision'] + 7,
            'expected_generation': snap['runtime_generation'], 'operation': 'model', 'payload': {'model': 'picked'}}})
        data = reply['error']['data']
        assert data['reason'] == 'revision_conflict'
        assert (data['revision'], data['execution_generation']) == (snap['runtime_revision'], snap['runtime_generation'])
        retry = await owner.dispatch({'id': 2, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'retry', 'expected_revision': data['revision'],
            'expected_generation': data['execution_generation'], 'operation': 'model', 'payload': {'model': 'picked'}}})
        assert retry['result']['model'] == 'picked'
    finally:
        await owner.close()
        store.close_all_db_handles()


async def _mutate(owner, db, ref, rid, model, snap=None, *, call=1, provider=None):
    snap = snap or session_row(db, ref.session_id)
    return await owner.dispatch({'id': call, 'method': 'session.mutate', 'params': {
        'session_id': ref.session_id, 'request_id': rid, 'expected_revision': snap['runtime_revision'],
        'expected_generation': snap['runtime_generation'], 'operation': 'model',
        'payload': {'model': model, **({'provider': provider} if provider else {})}}})


async def _run_turn(authority, owner, db, ref, name):
    from gateway.session_contract import Submission
    turn = await authority.submit(owner.actor, Submission(name, ref, {'text': name}, 'queue'))
    await async_wait_until(
        lambda: db.admissions.get(admission_id=turn.admission_id).status == 'terminal',
        timeout=10, what=f'turn {name} settled')


@pytest.mark.asyncio
async def test_a_retried_deferred_pick_does_not_undo_a_newer_pick(tmp_path, monkeypatch):
    from gateway.session_contract import Submission
    started, release = threading.Event(), asyncio.Event()
    seen = []
    state = {}

    async def handle(event):
        seen.append((event.text, _running_model(state['authority'], state['ref'])))
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    state.update(authority=authority, ref=ref)
    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
        snap = session_row(db, ref.session_id)
        first = await _mutate(owner, db, ref, 'pick-a', 'model-a', snap)
        assert first['result']['status'] == 'deferred', first
        newer = await _mutate(owner, db, ref, 'pick-b', 'model-b', call=2)
        assert newer['result']['status'] == 'deferred', newer
        # A's reply was lost: the client retries it with the same identity and fences.
        retry = await _mutate(owner, db, ref, 'pick-a', 'model-a', snap, call=3)
        assert retry['result'] == first['result']
        release.set()
        await _run_turn(authority, owner, db, ref, 'NEXT')
        assert seen[-1] == ('NEXT', 'model-b')
        assert session_row(db, ref.session_id)['model'] == 'model-b'
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_newer_idle_pick_replaces_an_older_pending_pick(tmp_path, monkeypatch):
    from gateway.session_deferred_pick import defer_pick
    seen = []
    state = {}

    async def handle(event):
        seen.append((event.text, _running_model(state['authority'], state['ref'])))
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    state.update(authority=authority, ref=ref)
    try:
        # An older pick still pending when the drain is between turns (awaiting delivery).
        snap = session_row(db, ref.session_id)
        defer_pick(authority, owner.actor, ref, {
            'session_id': ref.session_id, 'request_id': 'old', 'expected_revision': snap['runtime_revision'],
            'expected_generation': snap['runtime_generation'], 'operation': 'model', 'payload': {'model': 'older'}})
        newer = await _mutate(owner, db, ref, 'new', 'newer')
        assert newer['result']['model'] == 'newer', newer
        await _run_turn(authority, owner, db, ref, 'NEXT')
        assert seen == [('NEXT', 'newer')]
        assert session_row(db, ref.session_id)['model'] == 'newer'
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_pending_pick_writes_do_not_stall_the_event_loop(tmp_path, monkeypatch):
    import time
    from gateway.session_contract import Submission
    started, release = threading.Event(), asyncio.Event()
    state = {}

    async def handle(event):
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    state.update(authority=authority, ref=ref)
    gaps = []

    async def heartbeat():
        while True:
            before = time.monotonic()
            await asyncio.sleep(0.01)  # health: allow HX013 -- the probe measures loop latency itself
            gaps.append(time.monotonic() - before)
    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
        holder = raw_holder(authority.persistence)
        write = holder._execute_write

        def contended(fn, *a, **k):  # a writer lock held elsewhere (transcript write, maintenance)
            time.sleep(0.4)  # health: allow HX013 -- a writer lock held elsewhere, the stall under test
            return write(fn, *a, **k)
        monkeypatch.setattr(holder, '_execute_write', contended)
        beat = asyncio.create_task(heartbeat())
        reply = await _mutate(owner, db, ref, 'pick', 'picked')
        assert reply['result']['status'] == 'deferred', reply
        release.set()
        await async_wait_until(lambda: _running_model(authority, ref) == 'picked',
                               timeout=20, what='the pick published at the turn boundary')
        beat.cancel()
        assert max(gaps) < 0.3, max(gaps)
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_guarded_deferred_pick_asks_for_confirmation_instead_of_being_dropped(tmp_path, monkeypatch):
    from agent.compaction.context_accounting import capture_usage_anchor
    from persistence.workers.vocabulary import USAGE_ANCHOR_MODEL_CONFIG_KEY
    from gateway.session_contract import Submission
    from hermes_cli import model_selection_guards
    monkeypatch.setattr(model_selection_guards, '_context_cache_threshold', lambda: 1000)
    started, release = threading.Event(), asyncio.Event()
    seen, events = [], []
    state = {}

    async def handle(event):
        seen.append((event.text, _running_model(state['authority'], state['ref'])))
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    state.update(authority=authority, ref=ref)
    authority.runner._cached_agent_for = lambda route: None
    stream = authority.sessions[ref.session_id].event_stream
    publish = stream.publish
    monkeypatch.setattr(stream, 'publish', lambda sid, payload, **k: (
        events.append((k.get('event_type'), payload)), publish(sid, payload, **k))[1])
    try:
        seed_messages(db, ref.session_id, {'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'hi'})
        db.sessions.patch_model_config(ref.session_id, {USAGE_ANCHOR_MODEL_CONFIG_KEY: capture_usage_anchor(
            250_000, 10, conversation(db, ref.session_id))})
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
        assert (await _mutate(owner, db, ref, 'pick', 'guarded'))['result']['status'] == 'deferred'
        release.set()

        def asks():
            return [p for t, p in events if t == 'session.updated' and p.get('status') == 'confirmation_required']
        # The running turn settled: the drain resolves the pick and asks instead of dropping it.
        await async_wait_until(lambda: asks(), timeout=10, what='the guarded pick asked for confirmation')
        ask = asks()[0]
        assert ask['target_model'] == 'guarded' and ask['payload'] == {'model': 'guarded'}
        assert ask['committed_model'] == 'frozen', ask
        assert not [p for t, p in events if p.get('status') == 'refused']
        assert _running_model(authority, ref) == 'frozen'
        # The user confirms: the canonical resend carries the owner's token and commits.
        snap = session_row(db, ref.session_id)
        confirmed = await owner.dispatch({'id': 9, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'confirmed', 'expected_revision': snap['runtime_revision'],
            'expected_generation': snap['runtime_generation'], 'operation': 'model',
            'payload': {'model': 'guarded', 'confirm': ask['confirm']}}})
        assert confirmed['result']['model'] == 'guarded', confirmed
        assert len(asks()) == 1
        await _run_turn(authority, owner, db, ref, 'AFTER')
        assert seen[-1] == ('AFTER', 'guarded')
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('expired', [False, True])
async def test_a_refused_deferred_pick_names_the_reason_and_the_committed_model(tmp_path, monkeypatch, expired):
    import json
    from hermes_constants import get_hermes_home
    from gateway.session_contract import Submission
    from hermes_cli import model_switch
    started, release = threading.Event(), asyncio.Event()
    events = []

    async def handle(event):
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    switch = model_switch.switch_model
    slug = 'google-ai-ultra'
    if expired:
        (get_hermes_home() / 'auth.json').write_text(json.dumps({'credential_pool': {slug: [
            {'id': 'a', 'auth_type': 'oauth', 'last_error_reason': 'unauthorized_client'}]}}))
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=False, target_provider=slug, provider_label='Google AI Ultra',
        error_message='Model unavailable.\n' + 'x' * 200) if k['raw_input'] == 'gone' else switch(**k))
    stream = authority.sessions[ref.session_id].event_stream
    publish = stream.publish
    monkeypatch.setattr(stream, 'publish', lambda sid, payload, **k: (
        events.append((k.get('event_type'), payload)), publish(sid, payload, **k))[1])
    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
        assert (await _mutate(owner, db, ref, 'pick', 'gone', provider='alias'))['result']['status'] == 'deferred'
        release.set()

        def refused():
            return [p for t, p in events if t == 'session.updated' and p.get('status') == 'refused']
        await async_wait_until(lambda: refused(), timeout=10, what='the refusal was announced')
        event = refused()[0]
        assert event.items() >= {'operation': 'model', 'target_model': 'gone', 'model': 'frozen'}.items()
        assert event['target_provider'] == 'alias'
        assert session_row(db, ref.session_id)['model'] == 'frozen'
        if expired:
            assert event['reason'] == 'provider_reauth_required' and event['field'] == slug
            assert event['detail'] == 'Your session expired. Reconnect to resume.'
        else:
            assert event['reason'] == 'model_resolution_failed'
            assert event['detail'] == ('Model unavailable. ' + 'x' * 200)[:160]
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('error', [RuntimeError, OSError])
async def test_a_deferred_pick_that_raises_is_refused_and_the_queue_keeps_draining(tmp_path, monkeypatch, error):
    from gateway.session_contract import Submission
    from hermes_cli import model_switch
    started, release = threading.Event(), asyncio.Event()
    events, seen, state, raising = [], [], {}, threading.Event()

    async def handle(event):
        seen.append((event.text, _running_model(state['authority'], state['ref'])))
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    state.update(authority=authority, ref=ref)
    switch = model_switch.switch_model

    def resolve(**k):
        if raising.is_set() and k['raw_input'] == 'boom':
            raise error('resolver exploded')
        return switch(**k)
    monkeypatch.setattr(model_switch, 'switch_model', resolve)
    stream = authority.sessions[ref.session_id].event_stream
    publish = stream.publish
    monkeypatch.setattr(stream, 'publish', lambda sid, payload, **k: (
        events.append((k.get('event_type'), payload)), publish(sid, payload, **k))[1])
    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
        assert (await _mutate(owner, db, ref, 'pick', 'boom'))['result']['status'] == 'deferred'
        raising.set()
        nxt = await authority.submit(owner.actor, Submission('next', ref, {'text': 'NEXT'}, 'queue'))
        release.set()
        await async_wait_until(
            lambda: db.admissions.get(admission_id=nxt.admission_id).status == 'terminal',
            timeout=10, what='the queued turn ran despite the failing pick')
        assert seen == [('RUNNING', 'frozen'), ('NEXT', 'frozen')]
        assert db.runtime.deferred_pick(ref.session_id) is None
        refused = [p for t, p in events if t == 'session.updated' and p.get('status') == 'refused']
        assert refused and refused[0].items() >= {'operation': 'model', 'reason': 'model_resolution_failed',
                                                 'target_model': 'boom', 'model': 'frozen'}.items()
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_deferred_model_and_reasoning_pick_commits_both_together(tmp_path, monkeypatch):
    from gateway.session_contract import Submission
    from gateway.session_policy import policy_for_source
    started, release = threading.Event(), asyncio.Event()
    seen = []
    state = {}

    async def handle(event):
        live = state['authority'].sessions[state['ref'].session_id]
        effort = policy_for_source(state['authority'].runner, live.source).reasoning_config
        seen.append((event.text, _running_model(state['authority'], state['ref']), (effort or {}).get('effort')))
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    state.update(authority=authority, ref=ref)
    authority.runner._set_session_reasoning_override = lambda *a: None
    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
        snap = session_row(db, ref.session_id)
        reply = await owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'pick', 'expected_revision': snap['runtime_revision'],
            'expected_generation': snap['runtime_generation'], 'operation': 'model',
            'payload': {'model': 'picked', 'reasoning': 'high'}}})
        assert reply.get('result', {}).get('status') == 'deferred', reply
        release.set()
        await _run_turn(authority, owner, db, ref, 'NEXT')
        assert seen[-1] == ('NEXT', 'picked', 'high'), seen
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_reasoning_command_during_a_running_turn_is_committed_for_the_next_turn(tmp_path, monkeypatch):
    """Desktop's and Ink's ``/reasoning <level> --global`` and ``/reasoning reset`` while a turn runs reach
    the owner as ``config.set``: run by the messaging handler as on main (never refused ``session_busy``),
    then committed to the session's policy when the turn ends, so the next turn and an owner restart run
    them. A messaging chat viewed in Desktop has no policy: its handler alone runs, as on main."""
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    from gateway.session_contract import Submission
    from gateway.session_policy import policy_for_source
    started, release = threading.Event(), asyncio.Event()
    seen, handled, state = [], [], {}

    async def handle(event):
        live = state['authority'].sessions[state['ref'].session_id]
        seen.append((policy_for_source(state['authority'].runner, live.source).reasoning_config or {}).get('effort'))
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    monkeypatch.chdir(tmp_path)  # the handler's profile scope is the owner's relative profile id
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    state.update(authority=authority, ref=ref)
    authority.runner._set_session_reasoning_override = lambda *a: None
    authority.runner._apply_reasoning_selection = lambda route, platform, value, persist_global=False: handled.append(value)
    seed_session(db, 'telegram-row', 'telegram')
    authority.sessions['telegram-row'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='42'), 'tg:42')
    try:
        for value, scope in (('minimal', 'global'), ('reset', 'session')):
            started.clear()
            release.clear()
            await authority.submit(owner.actor, Submission('run-' + value, ref, {'text': 'RUNNING'}, 'queue'))
            await async_wait_until(started.is_set, timeout=10, what='a turn is running')
            for sid in (ref.session_id, 'telegram-row'):
                reply = await owner.dispatch({'id': 1, 'method': 'config.set', 'params': {
                    'session_id': sid, 'key': 'reasoning', 'value': value, 'scope': scope}})
                assert reply.get('result', {}).get('value') == value, reply
            release.set()
            await _run_turn(authority, owner, db, ref, 'NEXT-' + value)
        assert handled == ['minimal', 'minimal', 'reset', 'reset']
        assert seen[1:] == ['minimal', 'minimal', seen[0]] and seen[0] != 'minimal', seen
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('conflicts', [1, 99], ids=['moved-once', 'keeps-moving'])
async def test_a_reasoning_command_raced_by_another_mutation_is_not_refused(tmp_path, monkeypatch, conflicts):
    """Review of #140969: ``/reasoning high`` on an idle session whose fence another viewer's mutation just
    moved (``revision_conflict``) failed the command, where main always applied it. The fence moving is not
    a verdict on this command: it re-reads the fences and commits; a fence that keeps moving defers it to the
    next boundary like a busy session."""
    from gateway import session_mutations
    from gateway.session_policy import policy_for_source
    from persistence.core.errors import AuthorityRefusal

    async def handle(event):
        return 'ok'
    monkeypatch.chdir(tmp_path)
    store, _db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    authority.runner._set_session_reasoning_override = lambda *a: None
    authority.runner._apply_reasoning_selection = lambda *a, **k: 'ok'
    real, raced = session_mutations.mutate_session, []

    async def racing(authority_, actor, ref_, params, *a, **k):
        if params.get('operation') == 'reasoning' and len(raced) < conflicts:
            raced.append(params['expected_revision'])
            raise AuthorityRefusal('revision_conflict')
        return await real(authority_, actor, ref_, params, *a, **k)
    monkeypatch.setattr(session_mutations, 'mutate_session', racing)
    try:
        reply = await owner.dispatch({'id': 1, 'method': 'config.set', 'params': {
            'session_id': ref.session_id, 'key': 'reasoning', 'value': 'high', 'scope': 'session'}})
        assert reply.get('result', {}).get('value') == 'high', reply
        live = authority.sessions[ref.session_id]
        if conflicts == 1:
            assert (policy_for_source(authority.runner, live.source).reasoning_config or {}).get('effort') == 'high'
        else:
            assert live.pending_reasoning == (owner.actor.subject, 'high')
    finally:
        await owner.close()
        store.close_all_db_handles()
