"""A dashboard sign-in whose chat the dashboard relays to the gateway continues a finished Inbox item,
as it did while the dashboard ran chats itself; a terminal client's reply stays refused, and a refused
reply leaves the finished run finished (gateway/session_inbox.py, gateway/session_authority.py).

The rig runs the dashboard's relay (``SessionRelay.relay``), which mints its ticket over the control
socket's request handler into a real ``TicketStore``, and the gateway's own ``/api/ws`` ticket redemption.
The network hops are replaced, the dashboard's own socket admission is stubbed to admit the given
identity, and live policy publication is a no-op.
"""
import asyncio
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

# Import-time update recovery stats the checkout's git dir; collection runs before the home I/O guard.
import gateway.session_managed_worker
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import session_row

SIGN_IN = {'user_id': 'alice', 'provider': 'basic'}
EMBEDDED_TUI = {'user_id': 'server-internal', 'provider': 'server-internal'}


class _Attached(Exception):
    pass


class _ClientSocket:
    """The dashboard client's socket as the relay sees it: it sends nothing while the relay dials."""
    query_params: dict = {}
    headers: dict = {}
    base_url = 'http://localhost:9120/'
    app = SimpleNamespace(state=SimpleNamespace(listener_public_url=''))

    def __init__(self):
        self.closed = []

    async def accept(self, subprotocol=None):
        pass

    async def receive(self):
        await asyncio.Event().wait()

    async def close(self, code=1000, reason=''):
        self.closed.append(code)


class _Transport:
    def __init__(self, identity):
        self.auth_identity, self.desktop_local = identity, False

    def write(self, frame):
        return True

    def close(self):
        pass


async def _gateway(monkeypatch):
    """A gateway owner for the test home: its authority, ticket store, control handler and ``/api/ws`` gate."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.control_socket import GatewayControlServer
    from gateway.owner_identity import host_owner_subject
    from gateway.run_api import GatewayRuntimeAPI
    from gateway.runtime_bootstrap import TicketStore
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from hermes_cli import gateway_client, gateway_runtime
    from hermes_cli import web_server as web
    from hermes_cli import web_server_chat
    from hermes_cli import web_server_session_relay as relay_mod
    from hermes_constants import get_hermes_home

    home = Path(get_hermes_home()).resolve()  # the home the session store opens
    monkeypatch.setattr(run, '_load_gateway_config', lambda *path: {'platform_toolsets': {'cli': []}})
    store = SessionStore(home / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _running=True, session_runtime_descriptor={'state': 'ready'},
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id='fixture')
    runner.session_authority = authority
    runner.session_ticket_store = TicketStore('fixture', frozenset({str(home)}))
    control = GatewayControlServer(home)
    control.ticket_store = runner.session_ticket_store
    owner = host_owner_subject()
    endpoint = gateway_runtime.GatewayEndpoint(str(home), 'fixture', 1, 1, 'http://127.0.0.1:1', 'none',
                                               frozenset())
    monkeypatch.setattr(relay_mod, '_resolve_gateway',
                        lambda home, *a, **k: gateway_runtime.GatewayDiscovery('ready', endpoint))
    # The control socket's peer gate verified the dashboard as the same OS user.
    monkeypatch.setattr(gateway_client, 'private_control_query',
                        lambda home, request, timeout=5: control.handle_request_line(request, owner))
    admitted = []

    async def handle(ws, **kwargs):
        admitted.append(kwargs)
        raise _Attached

    async def fallback(*args):
        pytest.fail('a ticketed native socket must not enter the legacy fallback')
    monkeypatch.setattr('tui_gateway.ws.handle_ws', handle)
    monkeypatch.setattr(web, '_DASHBOARD_EMBEDDED_CHAT_ENABLED', True)
    monkeypatch.setattr(web_server_chat, '_ws_request_is_allowed', lambda ws: True)
    api = GatewayRuntimeAPI(fallback, runner, web.app)

    async def dial(url, *, subprotocols, **_):
        async def receive():
            return {'type': 'websocket.connect'}

        async def send(message):
            sent.append(message)
        sent = []
        scope = {'type': 'websocket', 'path': '/api/ws', 'scheme': 'ws', 'query_string': b'',
                 'client': ('127.0.0.1', 1234), 'server': ('127.0.0.1', 1),
                 'headers': [(b'sec-websocket-protocol', ', '.join(subprotocols).encode())],
                 'subprotocols': subprotocols}
        with pytest.raises(_Attached):
            await api(scope, receive, send)
            pytest.fail(f'the gateway refused the relayed socket: {sent}')
        raise OSError('the fixture gateway keeps no socket open')
    monkeypatch.setattr('websockets.asyncio.client.connect', dial)
    return SimpleNamespace(authority=authority, owner=owner, admitted=admitted, home=home)


async def _relayed_connection(rig, identity):
    """The gateway connection of a dashboard socket admitted with *identity* and relayed to the gateway."""
    from gateway.session_controls import AuthorityConnection
    from hermes_cli import web_server_session_relay as relay_mod

    await relay_mod.SessionRelay(rig.home).relay(_ClientSocket(), identity, None)
    (admission,) = rig.admitted
    return AuthorityConnection(rig.authority, _Transport(admission['auth_identity']), admission['auth_identity'],
                               operator=admission['operator'])


def _filed_run(rig, *, ended=True):
    """A cron run session committed exactly as ``session_cron._create`` freezes it, then filed."""
    from cron.inbox import INBOX_MARKER
    from gateway.session_contract import SessionRef
    from gateway.session_local import commit_local_session
    from gateway.session_policy import build_policy
    from persistence.authority.bindings import local_session_id
    authority, store = rig.authority, rig.authority.persistence
    sid = local_session_id(authority.profile_id, rig.owner, 'cron:job-1:fire-1')
    policy = build_policy({'source': 'cli', 'request_id': 'cron:job-1:fire-1', 'toolsets': [], 'cwd': str(rig.home)},
                          {})
    policy = replace(policy, source='cron', platform='cron', request_json=json.dumps(
        {'cron_job': {'id': 'job-1'}, 'extra_prompt': None, 'request_id': 'cron:job-1:fire-1'}))
    route = f'agent:main:local:dm:{sid}'
    origin = {'platform': 'local', 'chat_id': sid, 'user_id': rig.owner, 'chat_type': 'dm', 'profile': None}
    entry = {'session_key': route, 'session_id': sid, 'created_at': '2026-01-01T00:00:00',
             'updated_at': '2026-01-01T00:00:00', 'origin': origin, 'platform': 'local'}
    commit_local_session(store, epoch=authority.epoch, receipt={
        'profile_id': authority.profile_id, 'principal_id': rig.owner, 'request_id': 'cron:job-1:fire-1',
        'session_id': sid, 'route': route, 'entry': entry, 'policy': asdict(policy)})
    store.sessions.patch_model_config(sid, {INBOX_MARKER: {
        'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0, 'preview': 'Remember standup'}})
    if ended:
        store.sessions.end(sid, 'cron_complete')
    return SessionRef(authority.profile_id, sid)


@pytest.mark.asyncio
@pytest.mark.parametrize('identity,ended,continues', [
    (SIGN_IN, True, True),  # a Web app, mobile or remote Desktop client signed in to the dashboard
    (SIGN_IN, False, False),  # the run is still executing: read-only for everyone
    ('native', True, False),  # a native ticket presented to the dashboard: a terminal client
    (EMBEDDED_TUI, True, False),  # the dashboard's own embedded TUI child
    (None, True, False),  # no verified sign-in
])
async def test_a_relayed_dashboard_sign_in_continues_a_finished_inbox_item(
        monkeypatch, identity, ended, continues):
    from gateway.session_inbox import CONTINUED, continue_if_inbox
    import gateway.session_policy_refresh as refresh
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    rig = await _gateway(monkeypatch)
    connection = None
    try:
        ref = _filed_run(rig, ended=ended)
        if identity == 'native':
            identity = {'user_id': rig.owner, 'provider': 'local'}
        connection = await _relayed_connection(rig, identity)
        rig.authority.authorize(connection.actor, ref, 'session:submit')  # the reply is this owner's to send
        await continue_if_inbox(connection, ref)
        store = rig.authority.persistence
        assert store.bindings.receipt(ref.session_id).policy['source'] == ('gui' if continues else 'cron')
        assert bool((store.sessions.get(ref.session_id).model_config or {}).get(CONTINUED)) is continues
    finally:
        if connection is not None:
            await connection.close()
        close_stores_under(rig.authority.persistence.scope.profile_dir)


def test_the_mark_is_minted_only_for_an_interactive_dashboard_sign_in(tmp_path):
    """The control socket names one ``via`` and only on an interactive ticket; a plain ticket's grant
    carries none, so the socket that redeems it stays a terminal client's."""
    from gateway.control_socket import GatewayControlServer
    from gateway.runtime_bootstrap import TicketStore
    control = GatewayControlServer(tmp_path)
    control.ticket_store = TicketStore('fixture', frozenset({str(tmp_path)}))

    def mint(purpose='interactive', **extra):
        params = {'profile_id': str(tmp_path), 'instance_id': 'fixture', 'purpose': purpose, **extra}
        return json.loads(control.handle_request_line(json.dumps(
            {'protocol': 1, 'id': 1, 'verb': 'session-ticket', 'params': params}).encode(), 'uid:501'))

    def grant(answer, purpose='interactive'):
        return control.ticket_store.redeem(answer['result']['ticket'], profile_id=None, purpose=purpose)

    assert grant(mint(via='dashboard-login'))['via'] == 'dashboard-login'
    assert 'via' not in grant(mint())
    # Where the relayed browser is served, for a sign-in that returns there: an address or nothing.
    assert grant(mint(browser_base='http://localhost:19120'))['browser_base'] == 'http://localhost:19120'
    assert 'browser_base' not in grant(mint())
    for bad in ('localhost:19120', 'javascript:alert(1)', 'http://a b', 7):
        assert mint(browser_base=bad)['ok'] is False, bad
    assert mint('native-http', browser_base='http://localhost:19120')['ok'] is False
    for refused in (mint(via='desktop'), mint(via=True), mint(via=None), mint('native-http', via='dashboard-login')):
        assert refused['ok'] is False, refused


@pytest.mark.asyncio
async def test_a_gateway_older_than_the_mark_still_serves_the_relayed_chat(monkeypatch):
    """The code on disk was updated under a running gateway: it refuses the parameter it does not
    know, and the dashboard's chat must still reach it (as a terminal client's, as before)."""
    from hermes_cli import gateway_client
    rig = await _gateway(monkeypatch)
    newer = gateway_client.private_control_query

    def older(home, request, timeout=5):
        if 'via' in json.loads(request)['params']:
            return json.dumps({'ok': False, 'error': gateway_client._UNKNOWN_TICKET_PARAMS, 'protocol': 1,
                               'id': 1}).encode() + b'\n'
        return newer(home, request)
    monkeypatch.setattr(gateway_client, 'private_control_query', older)
    connection = None
    try:
        connection = await _relayed_connection(rig, SIGN_IN)
        assert 'relayed_login' not in connection.transport.auth_identity
    finally:
        if connection is not None:
            await connection.close()
        close_stores_under(rig.authority.persistence.scope.profile_dir)


def test_a_gateway_that_knows_the_mark_keeps_it_when_it_does_not_know_the_browsers_address(monkeypatch):
    from types import SimpleNamespace

    from hermes_cli import gateway_client, gateway_runtime
    asked = []

    def older(home, request, timeout=5):
        params = json.loads(request)['params']
        asked.append(params)
        if 'browser_base' in params:
            return json.dumps({'ok': False, 'error': gateway_client._UNKNOWN_TICKET_PARAMS}).encode() + b'\n'
        return json.dumps({'ok': True, 'protocol': 1, 'id': 1, 'result': {
            'ticket': 't', 'profile_id': '/h', 'instance_id': 'i', 'runtime_protocol': 1}}).encode() + b'\n'
    monkeypatch.setattr(gateway_client, 'private_control_query', older)
    monkeypatch.setattr(gateway_runtime, 'control_home_for', lambda home, endpoint: home)
    endpoint = SimpleNamespace(profile_id='/h', instance_id='i')
    assert gateway_client._session_ticket('/h', endpoint, via='dashboard-login', browser_base='http://localhost:1') == 't'
    assert [set(p) & {'via', 'browser_base'} for p in asked] == [{'via', 'browser_base'}, {'via'}]


@pytest.mark.asyncio
async def test_a_refused_reply_leaves_the_finished_run_finished(monkeypatch):
    """A terminal client's reply is refused read-only. The refusal must not clear the run's end stamp:
    the item would then look still running, and a later reply from a client that may continue it
    would be refused too."""
    from cron import scheduler
    from gateway.session_contract import Submission
    from gateway.session_inbox import continue_if_inbox
    from gateway.session_results import admission_result
    import gateway.session_policy_refresh as refresh
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    monkeypatch.setattr(scheduler, 'run_job', lambda *a, **k: pytest.fail('a typed turn must not run the job'))
    rig = await _gateway(monkeypatch)
    connections = []
    try:
        ref = _filed_run(rig)
        connections.append(terminal := await _relayed_connection(rig, EMBEDDED_TUI))
        await continue_if_inbox(terminal, ref)
        receipt = await rig.authority.submit(terminal.actor, Submission('typed-1', ref, {'text': 'again'}, 'queue'))
        await rig.authority.sessions[ref.session_id].task
        store = rig.authority.persistence
        settled = store.admissions.get(admission_id=receipt.admission_id)
        assert (settled.status, settled.outcome) == ('terminal', 'failed')
        refusal = admission_result(store, receipt.admission_id)['result']
        assert refusal['error_surface']['code'] == 'cron_session_read_only'
        row = session_row(store, ref.session_id)
        assert (row['end_reason'], row['ended_at'] is not None) == ('cron_complete', True)

        rig.admitted.clear()
        connections.append(renderer := await _relayed_connection(rig, SIGN_IN))
        await continue_if_inbox(renderer, ref)
        assert store.bindings.receipt(ref.session_id).policy['source'] == 'gui'
    finally:
        for connection in connections:
            await connection.close()
        close_stores_under(rig.authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_reaction_continues_a_finished_inbox_item_as_a_typed_reply_does(monkeypatch):
    """With ``display.message_reaction_triggers`` on, the first reply to a finished run may be a reaction."""
    from gateway import session_reactions
    import gateway.session_policy_refresh as refresh
    from tests.fixtures.storage_seed import seed_messages
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    monkeypatch.setattr(session_reactions, '_triggers', lambda: set())
    rig = await _gateway(monkeypatch)
    store, submitted, connection = rig.authority.persistence, [], None

    async def submit(actor, submission, **flags):
        submitted.append((submission.payload['text'], store.bindings.receipt(submission.ref.session_id).policy['source']))
    monkeypatch.setattr(rig.authority, 'submit', submit)
    try:
        ref = _filed_run(rig)
        (row_id,) = seed_messages(store, ref.session_id, {'role': 'assistant', 'content': 'Standup is at ten'})
        connection = await _relayed_connection(rig, SIGN_IN)
        rig.authority.authorize(connection.actor, ref, 'session:submit')  # restores the filed run, as opening it does
        connection.subscriptions[ref.session_id] = 'view'
        await session_reactions.react(connection, ref, {'session_id': ref.session_id, 'row_id': row_id, 'emoji': '👍'})
        assert submitted == [('👍', 'gui')]
    finally:
        if connection is not None:
            connection.subscriptions.clear()
            await connection.close()
        close_stores_under(store.scope.profile_dir)
