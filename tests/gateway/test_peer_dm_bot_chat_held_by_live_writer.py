"""A peer turn into a Bot Chat that another session writer holds live is refused as held, not unbound.

The canonical Bot Chat can still be unadopted legacy history (a pre-authority Desktop or CLI row)
while a live session writer has it open: a Desktop ``hermes serve`` backend holds its active-session
lease. A remote sender never adopts unowned history, so ``hermes peer dm`` / ``peer run`` fail at the
adoption gate with a bare ``not_found``, which ``_refusal`` named ``bot_chat_unbound`` with the remedy
"open it once with `hermes chat -c "Bot Chat"`". That remedy cannot work while the holder is live:
the owner's own open goes through the same liveness guard and is refused too. The same-install door
(``bot_relay.deliver``) reports that chat as held by another session writer with nothing sent; the
peer now gets that same disposition. Once the holder lets go the unbound refusal and its remedy
apply again; after the owner's open the peer's DM lands, and keeps landing when a Desktop holds the
chat open again (the gateway owns it from then on).
"""
from types import SimpleNamespace

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from bots.failure_reasons import HELD_NOT_SENT
from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session
from tests.waiting import async_wait_until

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")  # symbolic profile ids are relative homes

AUTHOR = {"id": "bot:peer", "name": "peer", "is_bot": True}
LEGACY_ID = "20260101_120000_abc123"  # a legacy-format (pre-authority) session id


@pytest_asyncio.fixture
async def gateway(tmp_path, monkeypatch, api_store):
    """A gateway owning its home's session authority, with the peer HTTP doors mounted and a legacy
    Desktop conversation holding the canonical Bot Chat title (never adopted by the authority)."""
    from gateway import run
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, '_load_gateway_config',
                        lambda *_path: {'platform_toolsets': {'cli': []}, 'model': {'default': 'fixture'}})
    monkeypatch.setattr('bots.dm_delivery._LIVE_WAIT_SECONDS', 2.0)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             persistence=api_store(store.persistence))
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='fixture')
    db = authority.persistence
    seed_session(db, LEGACY_ID, 'desktop', title='Bot Chat')
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter.gateway_runner = runner
    adapter._session_db = db
    runner.adapters[Platform.API_SERVER] = adapter
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    executed = []

    async def execute(authority, ref, row):
        executed.append((ref.session_id, row['payload']['text']))
        return 'pong'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/chat", adapter._handle_session_chat)
    app.router.add_post("/v1/runs", adapter._handle_runs)
    app.router.add_get("/v1/runs/{run_id}", adapter._handle_get_run)
    try:
        async with TestClient(TestServer(app)) as cli:
            yield SimpleNamespace(cli=cli, authority=authority, db=db, home=tmp_path, executed=executed)
    finally:
        adapter._response_store.close()
        adapter._run_idempotency_store.close()
        store.close_all_db_handles()


def _hold_live(home, session_id=LEGACY_ID):
    """The Desktop's ``hermes serve`` backend holding the chat open: a liveness-tracked lease."""
    from hermes_cli.active_sessions import try_acquire_active_session
    lease, refusal = try_acquire_active_session(
        session_id=session_id, surface='desktop', config={}, registry_home=home, track_liveness=True,
        metadata={'live_session_id': 'live-desktop'})
    assert lease is not None and refusal is None, refusal
    return lease


def _local_owner(authority):
    """The same-install connection ``hermes chat`` uses: an interactive ticket redeemed on the
    loopback socket."""
    from gateway.runtime_bootstrap import _PURPOSE_CAPABILITIES
    from gateway.session_controls import AuthorityConnection
    return AuthorityConnection(authority, object(), {
        'user_id': 'uid:1000', 'provider': 'local', 'profile_id': authority.profile_id,
        'instance_id': authority.instance_id, 'capabilities': sorted(_PURPOSE_CAPABILITIES['interactive']),
        'native_bootstrap': True, 'profile_scope': 'profile'}, operator=True)


def _admissions(db):
    return raw_holder(db)._read_all("SELECT 1 FROM session_admissions")


async def _peer_dm(gateway, text='ping'):
    """``hermes peer dm``: the reason code and the message the peer is shown."""
    resp = await gateway.cli.post(f"/api/sessions/{LEGACY_ID}/chat", json={"message": text, "author": AUTHOR})
    body = await resp.json()
    assert resp.status == 502, body  # the status every refused Bot Chat admission on this door has
    return body['error']['code'], body['error']['message']


async def _peer_run(gateway, text='ping'):
    """``hermes peer run``: the failed run's reason and error."""
    resp = await gateway.cli.post("/v1/runs", json={"input": text, "session_id": LEGACY_ID, "author": AUTHOR})
    run_id = (await resp.json())['run_id']
    status = {}

    async def finished():
        status.update(await (await gateway.cli.get(f"/v1/runs/{run_id}")).json())
        return status.get('status') in ('completed', 'failed', 'cancelled')

    await async_wait_until(finished, timeout=10, interval=.05)
    assert status['status'] == 'failed', status
    return status.get('reason'), str(status.get('error'))


@pytest.mark.asyncio
@pytest.mark.parametrize("door", [_peer_dm, _peer_run], ids=["peer_dm", "peer_run"])
async def test_peer_turn_into_a_bot_chat_held_by_a_live_writer_is_refused_as_held(gateway, door):
    lease = _hold_live(gateway.home)
    try:
        reason, message = await door(gateway)
    finally:
        lease.release()
    assert reason == HELD_NOT_SENT, message
    assert 'another session writer' in message and 'nothing was sent' in message, message
    # The remedy the unbound refusal names is the one the live holder refuses: never offered here.
    assert 'hermes chat -c' not in message, message
    # Nothing ran, nothing was admitted, and the held chat was neither adopted nor moved aside.
    assert gateway.executed == [] and _admissions(gateway.db) == []
    row = session_row(gateway.db, LEGACY_ID)
    assert row['title'] == 'Bot Chat' and not str(row['chat_id'] or '').startswith('local-'), row


@pytest.mark.asyncio
async def test_once_the_holder_lets_go_the_owner_open_makes_the_peer_dm_land(gateway):
    _hold_live(gateway.home).release()
    # No live holder: the chat is merely unbound, and the named remedy is the right one.
    reason, message = await _peer_dm(gateway)
    assert reason == 'bot_chat_unbound' and 'hermes chat -c' in message, message
    # ``hermes chat -c "Bot Chat"``: the owner's own open adopts the legacy chat into the authority.
    local = _local_owner(gateway.authority)
    response = await local.dispatch({'id': 1, 'method': 'session.resume', 'params': {'title': 'Bot Chat'}})
    assert response.get('result', {}).get('session_id') == LEGACY_ID, response
    resp = await gateway.cli.post(f"/api/sessions/{LEGACY_ID}/chat", json={"message": 'ping', "author": AUTHOR})
    body = await resp.json()
    assert resp.status == 200 and body['message']['content'] == 'pong', body
    await async_wait_until(lambda: gateway.executed, timeout=10, interval=.05)
    assert gateway.executed == [(LEGACY_ID, 'ping')]
    # Adoption is once: the gateway owns the chat now, so a Desktop holding it open again is a
    # viewer and the next DM still lands (the held refusal is only for history it does not own yet).
    lease = _hold_live(gateway.home)
    try:
        resp = await gateway.cli.post(f"/api/sessions/{LEGACY_ID}/chat", json={"message": 'again', "author": AUTHOR})
        body = await resp.json()
    finally:
        lease.release()
    assert resp.status == 200 and body['message']['content'] == 'pong', body
    assert gateway.executed == [(LEGACY_ID, 'ping'), (LEGACY_ID, 'again')]
