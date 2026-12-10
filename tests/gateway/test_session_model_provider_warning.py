"""A canonical model commit that implicitly moved a local session to another provider tells the
session's viewers once, after the commit, through the ``model-switch-warning`` status event Ink and
Desktop already render: an idle ``session.mutate`` pick, one deferred to the turn boundary, and a
typed ``/model`` the owner commits at the next boundary (whose acknowledgement must not claim it),
also after an owner restart or the user's confirmation of a guarded target."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import session_row
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.waiting import async_wait_until

PREVIOUS, TARGET = 'openai-codex', 'openrouter'
WARNING = f'PROVIDER AUTOMATICALLY CHANGED: {PREVIOUS} -> {TARGET}.'


def _resolve(**k):
    """The resolver without catalogs: ``<provider>/<model>`` lands on that provider. The applied-switch
    warning keeps ``switch_model``'s contract: implicit picks only, measured from the current provider."""
    from hermes_cli.model_switch import ModelSwitchResult
    from hermes_cli.model_switch_provider_warning import implicit_provider_change_warning
    if k['raw_input'] == 'gone':
        return ModelSwitchResult(success=False, error_message='unknown model')
    target = k['explicit_provider'] or k['raw_input'].split('/', 1)[0]
    result = ModelSwitchResult(success=True, new_model=k['raw_input'], target_provider=target,
                               base_url='http://127.0.0.1:9/v1', provider_label=target)
    result.provider_switch_warning = '' if k['explicit_provider'] else implicit_provider_change_warning(
        k['current_provider'], target, k['user_providers'], k['custom_providers'])
    return result


def _runner(tmp_path, handle, *, runtime_provider=PREVIOUS):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _handle_message=handle,
                             _resolve_session_agent_runtime=lambda **k: ('frozen', {'provider': runtime_provider}))
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    return runner


def _owner(tmp_path, monkeypatch, handle, *, guard=None, configured_provider=PREVIOUS,
           runtime_provider=PREVIOUS, validation_warning=''):
    from gateway import run
    from gateway.session_authority import SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from hermes_cli import model_selection_guards, model_switch
    profile = {'model': {'default': 'frozen', **({'provider': configured_provider} if configured_provider else {})}}
    monkeypatch.setattr(run, '_load_gateway_config', lambda *a, **k: profile)

    def resolve(**kwargs):
        result = _resolve(**kwargs)
        result.warning_message = validation_warning
        return result
    monkeypatch.setattr(model_switch, 'switch_model', resolve)
    monkeypatch.setattr(model_selection_guards, 'selection_warnings', lambda *a, **k: guard or [])
    runner = _runner(tmp_path, handle, runtime_provider=runtime_provider)
    store, db = runner.session_store, runner._session_db
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner', persistence=storage_handle(db.scope.profile_dir),
                                 epoch=db.runtime.begin_epoch(instance_id='owner'))
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    refs = [create_local_session(authority, owner.actor, dict(request_id=rid, source='gui', cwd=str(tmp_path),
                                                              model='frozen', toolsets=[])) for rid in ('m', 'other')]
    return store, db, authority, owner, refs


def _frames(authority, ref):
    frames = []

    def observe(frame):
        frames.append(frame['params'])
    authority.sessions[ref.session_id].event_stream.observers.add(observe)
    return frames


def _warnings(frames):
    return [f for f in frames if f['type'] == 'status.update' and f['payload'].get('kind') == 'model-switch-warning']


def _committed_before_warning(frames, model):
    """The session.updated frame naming the committed model precedes the warning."""
    order = [f['type'] for f in frames if (f['type'] == 'session.updated' and f['payload'].get('model') == model
                                           and f['payload'].get('status') != 'deferred') or f in _warnings(frames)]
    return order[:2] == ['session.updated', 'status.update']


async def _mutate(owner, db, ref, rid, payload, snap=None, *, call=1):
    snap = snap or session_row(db, ref.session_id)
    return await owner.dispatch({'id': call, 'method': 'session.mutate', 'params': {
        'session_id': ref.session_id, 'request_id': rid, 'expected_revision': snap['runtime_revision'],
        'expected_generation': snap['runtime_generation'], 'operation': 'model', 'payload': payload}})


async def _run_turn(authority, owner, db, ref, name):
    from gateway.session_contract import Submission
    turn = await authority.submit(owner.actor, Submission(name, ref, {'text': name}, 'queue'))
    await async_wait_until(lambda: db.admissions.get(admission_id=turn.admission_id).status == 'terminal',
                           timeout=10, what=f'turn {name} settled')


async def _idle(event):
    return 'ok'


@pytest.mark.asyncio
@pytest.mark.parametrize('validation_warning', ['', 'Catalog validation notice.'])
async def test_idle_implicit_pick_announces_the_provider_change_once_after_its_commit(
        tmp_path, monkeypatch, validation_warning):
    store, db, authority, owner, (ref, other) = _owner(
        tmp_path, monkeypatch, _idle, validation_warning=validation_warning)
    frames, elsewhere = _frames(authority, ref), _frames(authority, other)
    try:
        snap = session_row(db, ref.session_id)
        first = await _mutate(owner, db, ref, 'pick', {'model': 'openrouter/model-a'}, snap)
        assert first['result']['model'] == 'openrouter/model-a', first
        [warning] = _warnings(frames)
        assert warning['session_id'] == ref.session_id
        from hermes_cli.model_switch_provider_warning import implicit_provider_change_warning
        expected = '\n\n'.join(w for w in (implicit_provider_change_warning(PREVIOUS, TARGET), validation_warning) if w)
        assert warning['payload']['text'] == expected
        assert isinstance(warning['payload']['timestamp'], float)
        assert warning['replay_epoch'] and isinstance(warning['seq'], int)  # the viewers' replay identity
        assert _committed_before_warning(frames, 'openrouter/model-a'), frames
        # An exact retry replays the receipt: no second announcement.
        retry = await _mutate(owner, db, ref, 'pick', {'model': 'openrouter/model-a'}, snap, call=2)
        assert retry['result'] == first['result']
        # A later implicit pick on the provider the session now runs changes no provider.
        later = await _mutate(owner, db, ref, 'later', {'model': 'openrouter/model-b'}, call=3)
        assert later['result']['model'] == 'openrouter/model-b', later
        assert len(_warnings(frames)) == (2 if validation_warning else 1)
        if validation_warning:
            assert _warnings(frames)[-1]['payload']['text'] == validation_warning
        assert _warnings(elsewhere) == []
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('configured_provider', ['auto', None], ids=['auto', 'unset'])
@pytest.mark.parametrize('runtime_provider', ['openrouter', 'anthropic'])
async def test_implicit_pick_compares_the_runtime_provider_behind_auto_or_unset(
        tmp_path, monkeypatch, configured_provider, runtime_provider):
    from hermes_cli import model_switch
    from hermes_cli.model_switch_provider_warning import implicit_provider_change_warning

    store, db, authority, owner, (ref, _other) = _owner(
        tmp_path, monkeypatch, _idle, configured_provider=configured_provider, runtime_provider=runtime_provider)
    frames = _frames(authority, ref)
    routed_from = []

    def resolve(**kwargs):
        routed_from.append(kwargs['current_provider'])
        return _resolve(**kwargs)
    monkeypatch.setattr(model_switch, 'switch_model', resolve)
    try:
        reply = await _mutate(owner, db, ref, 'pick', {'model': 'openrouter/model-a'})
        assert reply['result']['model'] == 'openrouter/model-a', reply
        # Warning identity must not change the provider passed into the routing pipeline.
        assert routed_from == [configured_provider or runtime_provider]
        expected = implicit_provider_change_warning(runtime_provider, TARGET)
        assert [f['payload']['text'] for f in _warnings(frames)] == ([expected] if expected else [])
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('payload', [
    {'model': 'openrouter/model-a', 'provider': 'openrouter'},
    {'model': 'openai-codex/model-a'},
    {'model': 'reset'},
], ids=['explicit-provider', 'same-provider', 'reset'])
async def test_applied_pick_keeps_validation_warning_without_a_provider_warning(tmp_path, monkeypatch, payload):
    from gateway import run

    store, db, authority, owner, (ref, _other) = _owner(
        tmp_path, monkeypatch, _idle, validation_warning='Catalog validation notice.')
    monkeypatch.setattr(run, '_resolve_gateway_model', lambda config: 'openrouter/default-model')
    frames = _frames(authority, ref)
    try:
        snap = session_row(db, ref.session_id)
        reply = await _mutate(owner, db, ref, 'pick', payload, snap)
        assert 'result' in reply, reply
        [warning] = _warnings(frames)
        assert warning['payload']['text'] == 'Catalog validation notice.'
        assert _committed_before_warning(frames, reply['result']['model'])
        retry = await _mutate(owner, db, ref, 'pick', payload, snap, call=2)
        assert retry['result'] == reply['result']
        assert len(_warnings(frames)) == 1
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('payload,guarded,outcome', [
    ({'model': 'openrouter/model-a', 'provider': 'openrouter'}, False, 'result'),
    ({'model': 'gone'}, False, 'error'),
    ({'model': 'openrouter/model-a'}, True, 'result'),
], ids=['explicit-provider', 'failed-resolution', 'pending-confirmation'])
async def test_explicit_failed_and_unconfirmed_picks_stay_quiet(tmp_path, monkeypatch, payload, guarded, outcome):
    guard = [SimpleNamespace(kind='cost', title='Expensive', message='Costs more.')] if guarded else None
    store, db, authority, owner, (ref, _other) = _owner(tmp_path, monkeypatch, _idle, guard=guard)
    frames = _frames(authority, ref)
    try:
        reply = await _mutate(owner, db, ref, 'pick', payload)
        assert outcome in reply, reply
        if guarded:
            assert reply['result']['status'] == 'confirmation_required', reply
        assert _warnings(frames) == []
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_reset_to_auto_default_crossing_providers_stays_quiet(tmp_path, monkeypatch):
    from gateway import run

    store, db, authority, owner, (ref, _other) = _owner(tmp_path, monkeypatch, _idle)
    frames = _frames(authority, ref)
    default = {'model': {'default': 'openrouter/default-model', 'provider': 'auto'}}
    monkeypatch.setattr(run, '_load_gateway_config', lambda *a, **k: default)
    monkeypatch.setattr(run, '_resolve_gateway_model', lambda config: config['model']['default'])
    try:
        reply = await _mutate(owner, db, ref, 'reset', {'model': 'reset'})

        assert reply['result']['model'] == 'openrouter/default-model', reply
        row = session_row(db, ref.session_id)
        assert row is not None and row['model'] == 'openrouter/default-model'
        assert _warnings(frames) == []
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('validation_warning', ['', 'Catalog validation notice.'])
async def test_deferred_implicit_pick_announces_once_when_the_boundary_commits_it(
        tmp_path, monkeypatch, validation_warning):
    from gateway.session_contract import Submission
    started, release = threading.Event(), asyncio.Event()

    async def handle(event):
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    store, db, authority, owner, (ref, other) = _owner(
        tmp_path, monkeypatch, handle, validation_warning=validation_warning)
    frames, elsewhere = _frames(authority, ref), _frames(authority, other)
    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
        reply = await _mutate(owner, db, ref, 'pick', {'model': 'openrouter/model-a'})
        assert reply['result']['status'] == 'deferred', reply
        assert _warnings(frames) == []  # queued, not applied
        release.set()
        await _run_turn(authority, owner, db, ref, 'NEXT')
        [warning] = _warnings(frames)
        from hermes_cli.model_switch_provider_warning import implicit_provider_change_warning
        expected = '\n\n'.join(w for w in (implicit_provider_change_warning(PREVIOUS, TARGET), validation_warning) if w)
        assert warning['session_id'] == ref.session_id and warning['payload']['text'] == expected
        assert _committed_before_warning(frames, 'openrouter/model-a'), frames
        await _run_turn(authority, owner, db, ref, 'AFTER')
        assert len(_warnings(frames)) == 1 and _warnings(elsewhere) == []
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


def _slash_runner(authority):
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.adapters, runner._voice_mode, runner._session_model_overrides, runner._running_agents = {}, {}, {}, {}
    runner.session_authority = authority
    runner._cached_agent_for = lambda session_key: None
    runner._evict_cached_agent = lambda session_key: None
    return runner


async def _typed(monkeypatch, authority, ref, command):
    """The typed ``/model`` reply on the local session *ref* (the command's own guard ask stays out)."""
    from gateway.platforms.event import MessageEvent, MessageType
    from hermes_cli import model_selection_guards
    monkeypatch.setattr('agent.models_dev.fetch_models_dev', dict)
    monkeypatch.setattr(model_selection_guards, 'combined_selection_warning', lambda *a, **k: None)
    source = authority.sessions[ref.session_id].source
    return await _slash_runner(authority)._handle_model_command(
        MessageEvent(text=command, message_type=MessageType.TEXT, source=source))


def _moved_warning(previous, target):
    return f'PROVIDER AUTOMATICALLY CHANGED: {previous} -> {target}.'


@pytest.mark.asyncio
@pytest.mark.parametrize('command,moved,model,warning', [
    ('/model openrouter/model-a --session', None, 'openrouter/model-a', WARNING),
    ('/model openrouter/model-a --provider openrouter --session', None, 'openrouter/model-a', None),
    ('/model openrouter/model-a --session', 'openrouter', 'openrouter/model-a', None),
    # The profile (what /model resolves from) already names the target; the session runs elsewhere.
    ('/model openai-codex/model-a --session', 'openrouter', 'openai-codex/model-a',
     _moved_warning(TARGET, PREVIOUS)),
], ids=['implicit', 'explicit-provider', 'session-already-on-target', 'profile-already-on-target'])
async def test_typed_local_model_pick_announces_only_after_the_boundary_commit(
        tmp_path, monkeypatch, command, moved, model, warning):
    store, db, authority, owner, (ref, _other) = _owner(tmp_path, monkeypatch, _idle)
    frames = _frames(authority, ref)
    try:
        if moved:
            # The session moved by an explicit pick; the profile (what /model reads) still names the old provider.
            pick = await _mutate(owner, db, ref, 'moved', {'model': f'{moved}/model-z', 'provider': moved})
            assert pick['result']['model'] == f'{moved}/model-z', pick
        reply = await _typed(monkeypatch, authority, ref, command)
        assert model in reply and 'PROVIDER AUTOMATICALLY CHANGED' not in reply, reply
        assert db.runtime.deferred_pick(ref.session_id) is not None  # queued for the boundary
        assert _warnings(frames) == []
        await _run_turn(authority, owner, db, ref, 'NEXT')
        assert session_row(db, ref.session_id)['model'] == model
        warnings = _warnings(frames)
        assert len(warnings) == (1 if warning else 0), warnings
        if warning:
            assert warnings[0]['payload']['text'].startswith(warning), warnings
            assert _committed_before_warning(frames, model), frames
        await _run_turn(authority, owner, db, ref, 'AFTER')
        assert len(_warnings(frames)) == (1 if warning else 0)
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('command,announced', [
    ('/model openrouter/model-a --session', 1),
    ('/model openrouter/model-a --provider openrouter --session', 0),
], ids=['implicit', 'explicit-provider'])
async def test_typed_local_model_pick_keeps_its_provider_intent_across_an_owner_restart(
        tmp_path, monkeypatch, command, announced):
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    store, db, authority, owner, (ref, _other) = _owner(tmp_path, monkeypatch, _idle)
    cold_store = restarted = None
    try:
        reply = await _typed(monkeypatch, authority, ref, command)
        assert 'PROVIDER AUTOMATICALLY CHANGED' not in reply, reply
        assert db.runtime.deferred_pick(ref.session_id) is not None
        await owner.close()
        # The owner exits before the boundary; a fresh owner over the same state.db commits the pick.
        runner = _runner(tmp_path, _idle)
        cold_store = runner.session_store
        cold = await initialize_session_authority(runner, profile_id='owned', instance_id='restarted',
                                                  persistence=storage_handle(db.scope.profile_dir), register=False)
        restarted = AuthorityConnection(cold, object(), {'user_id': 'human'})
        frames = _frames(cold, ref)
        await _run_turn(cold, restarted, db, ref, 'NEXT')
        assert session_row(db, ref.session_id)['model'] == 'openrouter/model-a'
        warnings = _warnings(frames)
        assert len(warnings) == announced, warnings
        if announced:
            assert warnings[0]['payload']['text'].startswith(WARNING)
            assert _committed_before_warning(frames, 'openrouter/model-a'), frames
        await _run_turn(cold, restarted, db, ref, 'AFTER')
        assert len(_warnings(frames)) == announced
    finally:
        if restarted is not None:
            await restarted.close()
        else:
            await owner.close()
        if cold_store is not None:
            cold_store.close_all_db_handles()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_typed_implicit_pick_held_for_confirmation_announces_once_confirmed(tmp_path, monkeypatch):
    guard = [SimpleNamespace(kind='cost', title='Expensive', message='Costs more.')]
    store, db, authority, owner, (ref, _other) = _owner(
        tmp_path, monkeypatch, _idle, guard=guard, validation_warning='Catalog validation notice.')
    frames = _frames(authority, ref)
    try:
        await _typed(monkeypatch, authority, ref, '/model openrouter/model-a --session')
        await _run_turn(authority, owner, db, ref, 'NEXT')
        asks = [f['payload'] for f in frames if f['type'] == 'session.updated'
                and f['payload'].get('status') == 'confirmation_required']
        assert asks and db.runtime.deferred_pick(ref.session_id).pick.get('awaiting_confirm'), frames
        assert _warnings(frames) == []  # asked, not applied
        payload, call = {**asks[-1]['payload'], 'confirm': asks[-1]['confirm']}, 1
        reply = await _mutate(owner, db, ref, 'confirmed', payload)
        while reply['result'].get('status') == 'confirmation_required':  # a settled turn re-binds the token
            assert _warnings(frames) == []
            call += 1
            payload = {**payload, 'confirm': reply['result']['confirm']}
            reply = await _mutate(owner, db, ref, f'confirmed-{call}', payload, call=call)
        assert reply['result']['model'] == 'openrouter/model-a', reply
        [warning] = _warnings(frames)
        assert warning['payload']['text'].startswith(WARNING)
        assert warning['payload']['text'].endswith('\n\nCatalog validation notice.')
        assert _committed_before_warning(frames, 'openrouter/model-a'), frames
        await _run_turn(authority, owner, db, ref, 'AFTER')
        assert len(_warnings(frames)) == 1
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_typed_implicit_pick_confirmed_while_busy_announces_once_when_committed(tmp_path, monkeypatch):
    from gateway.session_contract import Submission
    started, release = threading.Event(), asyncio.Event()

    async def handle(event):
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    guard = [SimpleNamespace(kind='cost', title='Expensive', message='Costs more.')]
    store, db, authority, owner, (ref, _other) = _owner(tmp_path, monkeypatch, handle, guard=guard)
    frames = _frames(authority, ref)

    def asks():
        return [f['payload'] for f in frames if f['type'] == 'session.updated'
                and f['payload'].get('status') == 'confirmation_required']
    try:
        await _typed(monkeypatch, authority, ref, '/model openrouter/model-a --session')
        await _run_turn(authority, owner, db, ref, 'NEXT')
        [ask] = asks()
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='a turn is running')
        # The confirmed resend meets the running turn: deferred again, still unapplied.
        reply = await _mutate(owner, db, ref, 'confirmed', {**ask['payload'], 'confirm': ask['confirm']})
        assert reply['result']['status'] == 'deferred', reply
        assert _warnings(frames) == []
        release.set()
        await _run_turn(authority, owner, db, ref, 'AFTER')
        # The settled turn re-bound the token: the boundary asks again for the same pick, still quiet.
        assert session_row(db, ref.session_id)['model'] == 'frozen' and len(asks()) == 2
        assert _warnings(frames) == []
        payload, call = {**asks()[-1]['payload'], 'confirm': asks()[-1]['confirm']}, 2
        reply = await _mutate(owner, db, ref, 'reconfirmed', payload, call=call)
        while reply['result'].get('status') == 'confirmation_required':  # a settled turn re-binds the token
            assert _warnings(frames) == []
            call += 1
            payload = {**payload, 'confirm': reply['result']['confirm']}
            reply = await _mutate(owner, db, ref, f'reconfirmed-{call}', payload, call=call)
        assert reply['result']['model'] == 'openrouter/model-a', reply
        [warning] = _warnings(frames)
        assert warning['payload']['text'].startswith(WARNING)
        assert _committed_before_warning(frames, 'openrouter/model-a'), frames
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()
