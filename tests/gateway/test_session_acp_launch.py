"""An ACP session's launch credentials: who can bind them, and what a restart does to a bound turn."""
import json
from types import SimpleNamespace

import pytest

from gateway.session_acp_launch import ACP_LAUNCH_BINDING
from gateway.session_contract import SessionActor, Submission
from persistence.core.errors import AuthorityRefusal

CAPABILITIES = frozenset({'session:create', 'session:read', 'session:submit', 'session:control'})


def _launch(key):
    return {'client': 'buzz-acp', 'env': {'BUZZ_PRIVATE_KEY': key, 'BUZZ_RELAY_URL': 'wss://relay.example.invalid'}}


@pytest.fixture
def owner(tmp_path, monkeypatch):
    """``(start, actor, executed)``: ``start()`` boots a fresh authority over the same store; a turn that
    runs records its text and the launch values bound for its route."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_acp_launch import active_launch_env
    from gateway.session_authority import initialize_session_authority
    from gateway.session_context import clear_session_vars, set_session_vars

    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'acp': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    executed = []

    async def execute(authority, ref, row):
        tokens = set_session_vars(platform='acp', session_key=authority.sessions[ref.session_id].route)
        try:
            launch = active_launch_env()
            executed.append((row['payload']['text'], launch and launch['env']['BUZZ_PRIVATE_KEY']))
        finally:
            clear_session_vars(tokens)
        return 'fixture result'

    monkeypatch.setattr('gateway.session_ingress.execute_admission', execute)

    async def start(name):
        runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False)
        runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
        return await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id=name)

    yield start, SessionActor('uid:1000', str(tmp_path), CAPABILITIES, 'native'), executed
    store.close_all_db_handles()


def _session(authority, actor, tmp_path, source='acp'):
    from gateway.session_local import create_local_session
    return create_local_session(authority, actor, {'request_id': source, 'source': source, 'cwd': str(tmp_path),
                                                   'model': 'fixture', 'toolsets': []})


async def _submit(authority, actor, ref, name, launch=None):
    receipt = await authority.submit(actor, Submission(name, ref, {'text': name}, 'queue'), acp_launch_env=launch)
    if (task := authority.sessions[ref.session_id].task) is not None:
        await task
    return await authority.receipt(actor, ref, receipt.admission_id)


@pytest.mark.asyncio
async def test_a_session_keeps_its_first_launch_credentials_for_the_turns_that_carry_them(owner, tmp_path):
    start, actor, executed = owner
    authority = await start('first')
    ref = _session(authority, actor, tmp_path)
    await _submit(authority, actor, ref, 'bound', _launch('key-a'))
    await _submit(authority, actor, ref, 'plain')
    assert executed == [('bound', 'key-a'), ('plain', None)]
    with pytest.raises(AuthorityRefusal, match='admission_conflict'):
        await _submit(authority, actor, ref, 'changed', _launch('key-b'))
    other = _session(authority, actor, tmp_path, source='cli')
    await _submit(authority, actor, other, 'not-acp', _launch('key-a'))
    assert executed[2:] == [('not-acp', None)]
    rows = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
    assert 'key-a' not in json.dumps([row.payload for row in rows])


@pytest.mark.asyncio
@pytest.mark.parametrize('carried', [_launch('key-a'), None])
async def test_a_bound_turn_queued_over_a_restart_fails_and_its_retry_gets_the_same_answer(owner, tmp_path, monkeypatch, carried):
    start, actor, executed = owner
    authority = await start('first')
    ref = _session(authority, actor, tmp_path)
    with monkeypatch.context() as held:
        held.setattr(authority, '_schedule', lambda ref: None)
        queued = await authority.submit(actor, Submission('queued', ref, {'text': 'queued'}, 'queue'),
                                        acp_launch_env=_launch('key-a'))
    cold = await start('restarted')
    # The editor never saw the first answer: it sends the same input again.
    retried = await _submit(cold, actor, ref, 'queued', carried)
    assert (retried.admission_id, retried.status, retried.outcome) == (queued.admission_id, 'terminal', 'failed')
    assert executed == []
    # The person reads why and what to do, now and when the chat is opened again.
    from gateway.session_results import admission_result
    stored = admission_result(cold.persistence, queued.admission_id)['result']
    assert 'Send the message again' in stored['final_response']
    assert (stored['failure_reason'], stored['error_surface']['code'], stored['error_surface']['retryable']) == (
        'launch_handoff_lost', 'launch_handoff_lost', True)
    assert 'Send the message again' in repr(cold.persistence.messages.read_transcript(ref.session_id))
    await _submit(cold, actor, ref, 'next', _launch('key-a'))
    assert executed == [('next', 'key-a')]


@pytest.mark.asyncio
@pytest.mark.parametrize('retry', [None, _launch('key-b')])
async def test_a_retry_of_an_admitted_input_gets_its_receipt_whatever_it_carries(owner, tmp_path, retry):
    start, actor, executed = owner
    authority = await start('first')
    ref = _session(authority, actor, tmp_path)
    first = await _submit(authority, actor, ref, 'turn', _launch('key-a'))
    assert await _submit(authority, actor, ref, 'turn', retry) == first
    assert executed == [('turn', 'key-a')]


@pytest.mark.asyncio
async def test_a_refused_input_does_not_hold_the_session_to_its_credentials(owner, tmp_path, monkeypatch):
    start, actor, executed = owner
    authority = await start('first')
    ref = _session(authority, actor, tmp_path)
    with monkeypatch.context() as full:
        full.setattr('persistence.sqlite.authority._admission_store.ADMISSION_QUEUE_MAX', 0)
        with pytest.raises(AuthorityRefusal, match='queue_full'):
            await _submit(authority, actor, ref, 'refused', _launch('key-a'))
    await _submit(authority, actor, ref, 'other', _launch('key-b'))
    assert executed == [('other', 'key-b')]


def test_a_gateway_from_before_the_handoff_still_gives_the_editor_a_ticket(tmp_path, monkeypatch):
    """The code on disk was updated under a running gateway: the editor attaches as before, without the credentials."""
    from hermes_cli import gateway_client
    from hermes_cli.gateway_runtime import GatewayEndpoint
    asked = []

    def older_owner(home, request, timeout=5):
        params = json.loads(request)['params']
        asked.append(sorted(params))
        answer = ({'ok': False, 'error': gateway_client._UNKNOWN_TICKET_PARAMS} if 'acp_launch_env' in params else
                  {'ok': True, 'result': {'ticket': 'fixture-ticket', 'profile_id': str(tmp_path), 'instance_id': 'owner',
                                          'runtime_protocol': 1}})
        return json.dumps({'protocol': 1, 'id': 1, **answer}).encode() + b'\n'

    monkeypatch.setattr(gateway_client, 'private_control_query', older_owner)
    endpoint = GatewayEndpoint(str(tmp_path), 'owner', 1, 1, 'http://127.0.0.1:1', 'none', frozenset())
    assert gateway_client._session_ticket(tmp_path, endpoint, acp_launch_env=_launch('key-a')) == 'fixture-ticket'
    assert ['acp_launch_env' in params for params in asked] == [True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize('client,extra,excluded', [
    ('buzz-acp', {}, ('BUZZ_',)),
    ('buzz-acp', {f'BUZZ_ACP_{n}': 'x' * 4_000 for n in range(5)}, ('BUZZ_',)),  # too large to hand over
    ('example-editor', {}, None)])
async def test_the_daemon_an_editor_starts_leaves_the_harness_values_out(tmp_path, monkeypatch, client, extra, excluded):
    from acp_adapter.gateway_server import GatewayACPAgent
    from hermes_cli import gateway_client, gateway_runtime_start
    from hermes_cli.gateway_runtime_service import RuntimeStartError
    started = []

    def spawn(home, **options):
        started.append(options.get('exclude_inherited_prefixes'))
        raise RuntimeStartError('spawn_failed')

    monkeypatch.delenv('HERMES_TUI_GATEWAY_URL', raising=False)
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    for name, value in {**_launch('key-a')['env'], **extra}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr('hermes_cli.gateway_runtime_service.discover_existing_gateway_service', lambda *a, **k: None)
    monkeypatch.setattr(gateway_runtime_start, 'spawn_unmanaged_gateway', spawn)
    agent = GatewayACPAgent()
    await agent.initialize(client_info=SimpleNamespace(name=client))
    with pytest.raises(gateway_client.GatewayUnavailableError):
        await agent._client()
    assert started == [excluded]


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['another-owner', 'managed-worker'])
async def test_a_session_that_cannot_hold_the_credentials_runs_without_them(owner, tmp_path, monkeypatch, case):
    from dataclasses import replace
    from gateway.session_acp_launch import bind_admission
    start, actor, _executed = owner
    authority = await start('first')
    ref = _session(authority, actor, tmp_path)
    if case == 'another-owner':
        actor = replace(actor, subject='uid:2000')
    else:
        monkeypatch.setattr('gateway.session_managed_worker.policy_if_managed', lambda policy: policy)
    payload = {}
    assert bind_admission(authority, ref, actor, _launch('key-a'), payload, lambda: None) is None
    assert payload == {}


def test_the_module_loads_beside_the_vocabulary_from_before_an_update(monkeypatch):
    """A running gateway loads its queue modules at its first queued turn, maybe after the code on disk changed."""
    import runpy
    from gateway import session_acp_launch
    monkeypatch.delattr('persistence.authority.vocabulary.ACP_LAUNCH_BINDING')
    assert runpy.run_path(session_acp_launch.__file__)['ACP_LAUNCH_BINDING'] == ACP_LAUNCH_BINDING


def test_a_socket_without_credentials_opens_beside_session_controls_from_before_an_update(monkeypatch):
    from tui_gateway import ws
    monkeypatch.setattr('gateway.session_controls.AuthorityConnection',
                        lambda authority, transport, identity, *, operator=False: 'older connection')
    monkeypatch.setattr('tui_gateway.methods_provider_auth.register_session_authority', lambda authority: None)
    socket = SimpleNamespace(scope={'hermes.session_authority': object()})
    assert ws._authority_connection(socket, object(), {}, False) == 'older connection'


def _connection(authority, launch, **identity):
    from gateway.session_controls import AuthorityConnection
    return AuthorityConnection(authority, object(), {
        'user_id': 'uid:1000', 'provider': 'local', 'profile_id': authority.profile_id, 'instance_id': authority.instance_id,
        'capabilities': CAPABILITIES | {'session:respond'}, 'native_bootstrap': True, **identity}, acp_launch_env=launch)


@pytest.mark.asyncio
@pytest.mark.parametrize('native,bound', [(True, True), (False, False)])
async def test_the_answer_to_a_restored_question_runs_with_the_editors_credentials(owner, tmp_path, native, bound):
    """The answer becomes the editor's next input; only a private local grant brings credentials."""
    from tests.gateway.test_prompt_restore_across_restart import _clarify, _restored_admissions
    start, actor, _executed = owner
    authority = await start('first')
    ref = _session(authority, actor, tmp_path)
    store = authority.persistence
    store.admissions.admit(epoch=authority.epoch, principal_id=actor.subject, session_id=ref.session_id,
                           request_id='turn', payload={'text': 'deploy it'})
    generation = store.admissions.claim(epoch=authority.epoch, session_id=ref.session_id).generation
    await _clarify(authority, ref, generation, 'q-restart')

    cold = await start('restarted')
    connection = _connection(cold, _launch('key-a'), native_bootstrap=native)
    await cold.attach(connection.actor, ref)
    answer = {'session_id': ref.session_id, 'execution_generation': generation, 'prompt_id': 'q-restart', 'answer': 'staging'}
    assert (await connection.respond_clarify(ref, answer))['status'] == 'resolved'
    [admitted] = _restored_admissions(cold, ref)
    assert (ACP_LAUNCH_BINDING in admitted.payload) is bound


@pytest.mark.parametrize('extra,kept', [
    ({}, True),
    ({'BUZZ_ACP_NAME': '\u5b57' * 3_000}, True),  # 9 KB as text, 18 KB as escapes
    ({'BUZZ_ACP_SYSTEM_PROMPT': 'x' * 17_000}, False),
    ({'BUZZ_ACP_NAME': '\udc80' * 4_000}, False),  # bytes that are not UTF-8
    ({f'BUZZ_ACP_{n}': 'x' * 4_000 for n in range(5)}, None)])  # nothing can be handed over
def test_a_long_harness_setting_never_stops_the_editor_from_starting(monkeypatch, extra, kept):
    from acp_adapter.launch_env import collect_launch_env, validate_launch_env
    credentials = _launch('key-a')['env']
    environ = {**credentials, **extra}
    monkeypatch.setattr('hermes_cli.env_loader.environ_before_dotenv_all', lambda: environ)
    expected = {True: environ, False: credentials, None: None}[kept]
    assert collect_launch_env('buzz-acp') == (expected and {'client': 'buzz-acp', 'env': expected})
    for refused in ('x' * 17_000, '\udc80'):  # the gateway checks what it is sent for itself
        with pytest.raises(ValueError):
            validate_launch_env({**_launch('key-a'), 'env': {**_launch('key-a')['env'], 'BUZZ_EXTRA': refused}})
    with pytest.raises(ValueError):
        validate_launch_env({'client': 'buzz-acp', 'env': {'BUZZ_PRIVATE_KEY': 'key-a'}})


@pytest.mark.asyncio
async def test_an_explicit_gateway_url_attaches_without_the_credentials(monkeypatch):
    from contextlib import asynccontextmanager
    from hermes_cli import gateway_client

    @asynccontextmanager
    async def dial(url, **options):
        raise ConnectionRefusedError(url)
        yield

    monkeypatch.setenv('HERMES_TUI_GATEWAY_URL', 'ws://127.0.0.1:1/api/ws')
    monkeypatch.setattr('websockets.asyncio.client.connect', dial)
    with pytest.raises(gateway_client.GatewayClientError, match='connection failed'):
        async with gateway_client.connect_gateway(acp_launch_env=_launch('key-a')):
            pass
