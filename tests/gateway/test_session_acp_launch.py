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
async def test_a_bound_turn_queued_over_a_restart_fails_and_its_retry_gets_the_same_answer(owner, tmp_path, monkeypatch):
    start, actor, executed = owner
    authority = await start('first')
    ref = _session(authority, actor, tmp_path)
    with monkeypatch.context() as held:
        held.setattr(authority, '_schedule', lambda ref: None)
        queued = await authority.submit(actor, Submission('queued', ref, {'text': 'queued'}, 'queue'),
                                        acp_launch_env=_launch('key-a'))
    cold = await start('restarted')
    # The editor never saw the first answer: it sends the same input again, with the same credentials.
    retried = await _submit(cold, actor, ref, 'queued', _launch('key-a'))
    assert (retried.admission_id, retried.status, retried.outcome) == (queued.admission_id, 'terminal', 'failed')
    assert executed == []
    await _submit(cold, actor, ref, 'next', _launch('key-a'))
    assert executed == [('next', 'key-a')]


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
async def test_the_daemon_an_editor_starts_is_told_to_leave_the_launch_values_out(tmp_path, monkeypatch):
    from hermes_cli import gateway_client, gateway_runtime_start
    from hermes_cli.gateway_runtime_service import RuntimeStartError
    started = []

    def spawn(home, **options):
        started.append(options)
        raise RuntimeStartError('spawn_failed')

    monkeypatch.delenv('HERMES_TUI_GATEWAY_URL', raising=False)
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr('hermes_cli.gateway_runtime_service.discover_existing_gateway_service', lambda *a, **k: None)
    monkeypatch.setattr(gateway_runtime_start, 'spawn_unmanaged_gateway', spawn)
    with pytest.raises(gateway_client.GatewayUnavailableError):
        async with gateway_client.connect_gateway(acp_launch_env=_launch('key-a')):
            pass
    assert [options.get('exclude_inherited_prefixes') for options in started] == [('BUZZ_',)]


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


@pytest.mark.parametrize('extra,kept', [({}, True), ({'BUZZ_ACP_SYSTEM_PROMPT': 'x' * 17_000}, True),
                                        ({f'BUZZ_ACP_{n}': 'x' * 4_000 for n in range(5)}, False)])
def test_a_long_harness_setting_never_stops_the_editor_from_starting(monkeypatch, extra, kept):
    from acp_adapter.launch_env import collect_launch_env, validate_launch_env
    for name, value in {**_launch('key-a')['env'], **extra}.items():
        monkeypatch.setenv(name, value)
    collected = collect_launch_env('buzz-acp')
    assert (collected == _launch('key-a')) if kept else collected is None
    with pytest.raises(ValueError):  # the gateway checks what it is sent for itself
        validate_launch_env({**_launch('key-a'), 'env': {**_launch('key-a')['env'], 'BUZZ_BIG': 'x' * 17_000}})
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
