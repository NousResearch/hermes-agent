"""Regression tests for gateway presence semantics, WS fast-lane handshake, and steer attribution."""
from __future__ import annotations

import asyncio
import dataclasses
import logging
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_context import clear_session_vars, set_session_vars
from gateway.session_controls import AuthorityConnection
from gateway.session_presence import ClientPresence, active_clients, report, viewers
from gateway.session_surface import surface_turn_client, surface_turn_scope
from gateway.session_state import TurnState
from hermes_cli.plugin_session import turn_client, turn_origin
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_local_desktop_identity import _connect
from tests.gateway.test_session_presence import _peer, _profiles
from tests.tui_gateway.test_ws_control_lane import Socket, rpc
from tests.waiting import async_wait_until
from tui_gateway import server
from tui_gateway import ws as ws_mod
from tui_gateway.contracts.liveness import ClientActivityParams

DESKTOP = {'name': 'hermes-desktop', 'version': '2.1.0', 'kind': 'desktop'}
MOBILE = {'name': 'hermes-mobile', 'version': '1.0.0', 'kind': 'mobile'}


def _make_event(text: str = 'hi') -> MessageEvent:
    return MessageEvent(text=text, source=SessionSource(platform=Platform.LOCAL, chat_id='s', chat_type='dm', user_id='u'))


def _stub_ws_runtime(monkeypatch):
    monkeypatch.setattr(ws_mod, '_start_backend_liveness', lambda: None)
    monkeypatch.setattr(server, '_ensure_skin_watcher', lambda: None)
    monkeypatch.setattr(server, '_ensure_lease_watcher', lambda: None)
    monkeypatch.setattr(server, '_WS_ORPHAN_REAP_GRACE_S', 0)
    monkeypatch.setattr(server, '_close_sessions_for_transport', lambda *a, **k: (0, 0))


# ── Presence semantics ───────────────────────────────────────────────────────────────────────────


def test_stale_negative_report_superseded_by_newer_input_while_newer_negative_wins():
    presence = ClientPresence()
    # Report received at t=100 saying can_alert=False (idle 10s -> last_input=90).
    presence.reported(['s1'], 90.0, 'system', False, reported_at=100.0)
    # Fresh prompt.submit at t=105 supersedes the stale negative report.
    presence.seen('home', 's1', 105.0)
    assert presence.read('home', 's1', 110.0) == (5.0, 'input', None)
    assert presence.read_client(110.0) == (5.0, 'input', None)

    # A can_alert=False report received *after* the submit (reported_at=108 >= 105) still wins,
    # even though its own idle clock (last_input=92) is older than the submit.
    presence.reported(['s1'], 92.0, 'page', False, reported_at=108.0)
    assert presence.read('home', 's1', 110.0) == (5.0, 'input', False)
    assert presence.read_client(110.0) == (5.0, 'input', False)

    # Equal timestamp (reported_at == seen.last_input) also wins.
    presence.seen('home', 's1', 120.0)
    presence.reported(['s1'], 115.0, 'page', False, reported_at=120.0)
    assert presence.read('home', 's1', 120.0) == (0.0, 'input', False)


def test_positive_can_alert_survives_newer_input_preservation():
    """Preservation guard: positive can_alert=True stays valid across newer input until replaced/away."""
    presence = ClientPresence()
    presence.reported(['s1'], 90.0, 'system', True, reported_at=100.0)
    presence.seen('home', 's1', 105.0)
    assert presence.read('home', 's1', 110.0) == (5.0, 'input', True)
    assert presence.read_client(110.0) == (5.0, 'input', True)


def test_non_away_empty_report_with_can_alert_false_records_report_and_preserves_seen():
    presence = ClientPresence()
    presence.seen('home', 's1', 100.0)
    presence.reported(['s1'], 95.0, 'system', True, reported_at=101.0)
    presence.reported([], 98.0, 'system', False, connection_active=False, reported_at=102.0)

    # Per-session reported entry is cleared, owner-seen stays intact.
    assert presence.read('home', 's1', 105.0) == (5.0, 'input', None)
    # Connection-level report records can_alert=False (received at 102 >= 100) without erasing _client_seen.
    assert presence.read_client(105.0) == (5.0, 'input', False)
    assert presence._client_seen is not None and presence._client_seen.last_input == 100.0

    # A subsequent submit at t=110 supersedes the recorded negative connection-level report.
    presence.seen('home', 's1', 110.0)
    assert presence.read_client(110.0) == (0.0, 'input', None)


def test_legacy_empty_withdraw_preserves_newer_seen_and_clears_older_seen():
    fresh = ClientPresence()
    fresh_t = SimpleNamespace(client_presence=fresh)
    fresh.seen('home', 's1', 105.0)
    # Delayed legacy withdraw (omits can_alert) stamped at t=100 must not erase seen at t=105.
    assert report(fresh_t, {'sessions': [], 'idle_seconds': 0, 'basis': 'system'}, now=100.0) is None
    assert fresh.read_client(105.0) == (0.0, 'input', None)

    # Legacy withdraw stamped at or after seen clears _client_seen and _client_report.
    assert report(fresh_t, {'sessions': [], 'idle_seconds': 0, 'basis': 'system'}, now=105.0) is None
    assert fresh.read_client(105.0) is None


def test_away_clears_seen_only_up_to_reported_at_and_preserves_newer_input():
    presence = ClientPresence()
    transport = SimpleNamespace(client_presence=presence)
    presence.seen('home', 'old', 90.0)
    presence.seen('home', 'new', 110.0)
    assert report(transport, {'sessions': ['old', 'new'], 'idle_seconds': 1, 'basis': 'system', 'can_alert': True}, now=95.0) is None

    # Away stamped at t=100 clears 'old' (90 <= 100) and reported records, keeps 'new' (110 > 100) and _client_seen (110).
    assert report(transport, {'sessions': [], 'idle_seconds': 0, 'basis': 'system', 'away': True}, now=100.0) is None
    assert presence.read('home', 'old', 115.0) is None
    assert presence.read('home', 'new', 115.0) == (5.0, 'input', None)
    assert presence.read_client(115.0) == (5.0, 'input', None)

    # Away stamped at t=115 clears 'new' and _client_seen as well.
    presence.reported([], 115.0, 'system', True, reported_at=115.0, away=True)
    assert presence.read('home', 'new', 115.0) is None
    assert presence.read_client(115.0) is None


def test_non_empty_report_preserves_owner_seen_on_unlisted_sessions():
    presence = ClientPresence()
    presence.seen('home', 'pane-a', 100.0)
    presence.reported(['pane-b'], 98.0, 'system', True, reported_at=101.0)
    assert presence.read('home', 'pane-a', 102.0) == (2.0, 'input', None)
    assert presence.read('home', 'pane-b', 102.0) == (4.0, 'system', True)

    # Reporting pane-c drops reported pane-b while still preserving owner-seen pane-a.
    presence.reported(['pane-c'], 101.0, 'system', True, reported_at=102.0)
    assert presence.read('home', 'pane-a', 102.0) == (2.0, 'input', None)
    assert presence.read('home', 'pane-b', 102.0) is None
    assert presence.read('home', 'pane-c', 102.0) == (1.0, 'system', True)


def test_out_of_order_stale_reported_at_ignored_for_report_and_away():
    presence = ClientPresence()
    presence.reported(['s1'], 100.0, 'system', True, reported_at=200.0)
    # Older report (reported_at=150) is ignored completely.
    presence.reported(['s2'], 140.0, 'page', False, reported_at=150.0)
    assert presence.read('home', 's1', 205.0) == (105.0, 'system', True)
    assert presence.read('home', 's2', 205.0) is None
    assert presence.read_client(205.0) == (105.0, 'system', True)

    # Older away (reported_at=180) is also ignored.
    presence.clear(reported_at=180.0)
    assert presence.read('home', 's1', 205.0) == (105.0, 'system', True)

    # Newer away (reported_at=210) clears, and an older report (reported_at=205) cannot resurrect it.
    presence.clear(reported_at=210.0)
    presence.reported(['s1'], 200.0, 'system', True, reported_at=205.0)
    assert presence.read('home', 's1', 215.0) is None
    assert presence.read_client(215.0) is None


def test_active_clients_and_viewers_skip_closed_transports_and_retired_authorities():
    live_transport = SimpleNamespace(client_identity=DESKTOP, client_presence=ClientPresence(), _closed=False)
    closed_transport = SimpleNamespace(client_identity=MOBILE, client_presence=ClientPresence(), _closed=True)
    retired_transport = SimpleNamespace(client_identity={'name': 'hermes-tui', 'kind': 'tui'},
                                        client_presence=ClientPresence(), _closed=False)
    session_live = SimpleNamespace(subscribers={
        'a': SimpleNamespace(transport_id='t-live'),
        'b': SimpleNamespace(transport_id='t-closed'),
    })
    runner = SimpleNamespace(session_authorities=[])
    live_auth = SimpleNamespace(profile_id='p1', runner=runner, retired=False,
                                events={'t-live': live_transport, 't-closed': closed_transport},
                                sessions={'s': session_live})
    retired_auth = SimpleNamespace(profile_id='p2', runner=runner, retired=True,
                                   events={'t-ret': retired_transport},
                                   sessions={'s': SimpleNamespace(subscribers={'c': SimpleNamespace(transport_id='t-ret')})})
    runner.session_authorities[:] = [live_auth, retired_auth]

    got_active = active_clients(live_auth)
    assert [c['name'] for c in got_active] == ['hermes-desktop']
    expected_cid = live_transport.client_presence.connection_id
    assert isinstance(expected_cid, str) and expected_cid
    assert expected_cid != str(id(live_transport))
    assert got_active[0]['connection_id'] == expected_cid

    got_viewers = viewers(live_auth, 's')
    assert [v['name'] for v in got_viewers] == ['hermes-desktop']
    assert got_viewers[0]['connection_id'] == expected_cid
    assert viewers(retired_auth, 's') == []


def test_client_activity_params_defaults_can_alert_to_none():
    parsed = ClientActivityParams.model_validate({'sessions': [], 'idle_seconds': 0, 'basis': 'system'})
    assert parsed.can_alert is None
    assert ClientActivityParams.model_validate(
        {'sessions': ['s'], 'idle_seconds': 1, 'basis': 'page', 'can_alert': False}).can_alert is False


def test_client_activity_emits_debug_logs_without_user_content(caplog):
    presence = ClientPresence()
    transport = SimpleNamespace(client_presence=presence)
    with caplog.at_level(logging.DEBUG, logger='gateway.session_presence'):
        assert report(transport, {'sessions': ['secret-session-token-xyz'], 'idle_seconds': 1, 'basis': 'system'},
                      now=100.0) is None
        assert report(transport, {'sessions': [], 'idle_seconds': 0, 'basis': 'system'}, now=90.0) is None
        assert report(transport, {'sessions': [], 'idle_seconds': -1, 'basis': 'system'}, now=110.0) is not None
        assert report(transport, {'sessions': [], 'idle_seconds': 0, 'basis': 'system', 'away': True}, now=120.0) is None
    messages = [r.getMessage() for r in caplog.records if r.name == 'gateway.session_presence']
    assert any('sessions=1' in m for m in messages), messages
    assert any('stale report' in m for m in messages), messages
    assert any('refused' in m for m in messages), messages
    assert any('cleared away' in m for m in messages), messages
    assert all('secret-session-token-xyz' not in m for m in messages), messages


# ── Authority handshake, restart-wait, and sibling cleanup ───────────────────────────────────────


@pytest.mark.asyncio
async def test_client_hello_sets_client_identity_atomically_before_replay():
    """Preservation guard: client.hello applies client_identity before awaiting any session replay."""
    from gateway import session_hello
    from tui_gateway import server_requests

    class _HelloTransport:
        def __init__(self):
            self.client_identity: dict | None = None
            self.skin_etag = 'etag-1'
            self.client_presence = ClientPresence()

    transport = _HelloTransport()
    observed = []

    class Conn:
        actor = SimpleNamespace(profile_id='owned')

        def __init__(self):
            self.transport = transport

        async def events_since(self, ref, params):
            assert self.transport.client_identity is not None
            observed.append(dict(self.transport.client_identity))
            return {'events': [], 'latest_seq': 0, 'last_sequence': 0, 'epoch': 'e', 'replay_epoch': 'e',
                    'truncated': False, 'snapshot_required': False, 'count': 0, 'open_requests': []}

    try:
        await session_hello.hello(Conn(), None, {
            'capabilities': {'server_requests': True, 'client': DESKTOP},
            'watermarks': {'s1': 0},
        })
        assert observed == [DESKTOP]
        assert transport.client_identity == DESKTOP
    finally:
        server_requests.forget(transport)


@pytest.mark.asyncio
async def test_client_capabilities_and_activity_allowed_during_restart_wait_and_bypass_legacy_fallback(
        tmp_path, monkeypatch):
    from gateway import session_authorities
    from gateway.drain_control import RESTART_WAIT_WS_METHODS

    assert {'client.capabilities', 'client.activity'} <= RESTART_WAIT_WS_METHODS
    conn = await _connect(tmp_path, monkeypatch)
    identity = dict(conn.connection._identity)
    peer = _peer(identity)
    op = AuthorityConnection(conn.authority, peer, identity, operator=True)
    legacy_calls = []
    scope_calls = []
    monkeypatch.setattr(ws_mod, 'dispatch_legacy', lambda *a, **k: legacy_calls.append((a, k)))

    orig_scope = session_authorities.async_owner_scope

    def spy_scope(auth):
        scope_calls.append(auth)
        return orig_scope(auth)

    monkeypatch.setattr(session_authorities, 'async_owner_scope', spy_scope)
    conn.runner._draining = True
    try:
        assert 'client.capabilities' in op.handlers()
        assert 'client.activity' in op.handlers()
        caps = await ws_mod._dispatch_request(
            op, {'jsonrpc': '2.0', 'id': 1, 'method': 'client.capabilities', 'params': {'client': DESKTOP}},
            'client.capabilities', peer)
        assert 'result' in caps, caps
        assert peer.client_identity == DESKTOP
        act = await ws_mod._dispatch_request(
            op, {'jsonrpc': '2.0', 'id': 2, 'method': 'client.activity',
                 'params': {'sessions': [], 'idle_seconds': 0, 'basis': 'system', 'can_alert': True}},
            'client.activity', peer)
        assert act['result'] == {}, act
        assert legacy_calls == []
        assert scope_calls == []
    finally:
        await op.close()
        await conn.connection.close()


@pytest.mark.asyncio
async def test_client_capabilities_and_activity_reject_unknown_keys_and_non_interactive_grants(tmp_path, monkeypatch):
    conn = await _connect(tmp_path, monkeypatch)
    identity = dict(conn.connection._identity)
    peer = _peer(identity)
    interactive = AuthorityConnection(conn.authority, peer, identity)
    worker = AuthorityConnection(conn.authority, _peer(identity), {**identity, 'capabilities': ['worker:adopt']})
    try:
        bad_caps = await interactive.dispatch(
            {'jsonrpc': '2.0', 'id': 1, 'method': 'client.capabilities', 'params': {'future_key': True}})
        assert bad_caps['error']['code'] == 4000, bad_caps
        bad_act = await interactive.dispatch(
            {'jsonrpc': '2.0', 'id': 2, 'method': 'client.activity',
             'params': {'sessions': [], 'idle_seconds': 0, 'basis': 'system', 'bogus': 1}})
        assert bad_act['error']['code'] == 4000, bad_act
        bad_val = await interactive.dispatch(
            {'jsonrpc': '2.0', 'id': 3, 'method': 'client.activity',
             'params': {'sessions': [], 'idle_seconds': -5, 'basis': 'system'}})
        assert bad_val['error']['code'] == 4001, bad_val
        for method, params in (
            ('client.capabilities', {'client': DESKTOP}),
            ('client.activity', {'sessions': [], 'idle_seconds': 0, 'basis': 'system'}),
        ):
            denied = await worker.dispatch({'jsonrpc': '2.0', 'id': 4, 'method': method, 'params': params})
            assert denied['error']['code'] == 4001 and denied['error']['data']['reason'] == 'permission_denied', denied
    finally:
        await worker.close()
        await interactive.close()
        await conn.connection.close()


@pytest.mark.asyncio
async def test_sibling_for_cleans_up_replaced_retired_sibling(tmp_path, monkeypatch):
    launch, old_beta, client = await _profiles(tmp_path, monkeypatch)
    try:
        first_sibling = client.connection._sibling_for('beta')
        assert first_sibling is not None
        old_tid = first_sibling.actor.transport_id
        assert old_tid in old_beta.events

        # Replace beta authority (without subscriptions): old_beta.events entry is removed synchronously.
        new_beta = SimpleNamespace(profile_id=old_beta.profile_id, instance_id='owner-2',
                                   runner=launch.runner, events={}, sessions={})
        launch.runner.session_authorities = [launch, new_beta]
        second_sibling = client.connection._sibling_for('beta')
        assert second_sibling is not first_sibling
        assert old_tid not in old_beta.events

        # Replace again when the old sibling holds a subscription: scheduled close cleans up events.
        new_tid = second_sibling.actor.transport_id
        second_sibling.subscriptions['s'] = 'sub-1'
        third_beta = SimpleNamespace(profile_id=old_beta.profile_id, instance_id='owner-3',
                                     runner=launch.runner, events={}, sessions={})
        launch.runner.session_authorities = [launch, third_beta]
        third_sibling = client.connection._sibling_for('beta')
        assert third_sibling is not second_sibling
        await async_wait_until(lambda: new_tid not in new_beta.events, timeout=5.0,
                               what='replaced sibling cleanup to remove transport from old authority events')
    finally:
        await client.connection.close()


# ── WS fast lane & received_at stamping ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ws_control_lane_runs_client_capabilities_and_activity_in_order_ahead_of_serial_lane(monkeypatch):
    _stub_ws_runtime(monkeypatch)
    gates: dict[str, asyncio.Event] = {'shell.exec': asyncio.Event()}
    shell_started = asyncio.Event()
    activity_done = asyncio.Event()
    log: list[str] = []

    async def dispatch(authority, req, method, transport):
        log.append(f'start:{method}')
        if method == 'shell.exec':
            shell_started.set()
            await gates['shell.exec'].wait()
        log.append(f'done:{method}')
        if method == 'client.activity':
            activity_done.set()
        return {'jsonrpc': '2.0', 'id': req['id'], 'result': {}}

    monkeypatch.setattr(ws_mod, '_dispatch_request', dispatch)
    sock = Socket()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc(1, 'shell.exec'))
        await asyncio.wait_for(shell_started.wait(), timeout=2.0)
        sock.inbound.put_nowait(rpc(2, 'client.capabilities'))
        sock.inbound.put_nowait(rpc(3, 'client.activity'))
        await asyncio.wait_for(activity_done.wait(), timeout=2.0)
        assert 'done:shell.exec' not in log
        client_log = [e for e in log if 'client.' in e]
        assert client_log == [
            'start:client.capabilities',
            'done:client.capabilities',
            'start:client.activity',
            'done:client.activity',
        ], log
    finally:
        gates['shell.exec'].set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, timeout=5.0)


@pytest.mark.asyncio
async def test_ws_reader_stamps_client_activity_received_at_before_queueing(monkeypatch):
    from gateway import session_presence
    _stub_ws_runtime(monkeypatch)
    now = [1000.0]
    monkeypatch.setattr(ws_mod, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(session_presence, 'time', SimpleNamespace(monotonic=lambda: now[0]))

    interrupt_started = asyncio.Event()
    interrupt_release = asyncio.Event()
    activity_done = asyncio.Event()
    seen_transport = {}
    activity_queued = asyncio.Event()

    orig_read = Socket.receive_text

    class ObservingSocket(Socket):
        async def receive_text(self) -> str:
            text = await orig_read(self)
            if '"client.activity"' in text:
                now[0] = 1005.0  # stamp on receipt is 1005.0
                activity_queued.set()
            return text

    async def dispatch(authority, req, method, transport):
        seen_transport['t'] = transport
        if method == 'session.interrupt':
            interrupt_started.set()
            await interrupt_release.wait()
        elif method == 'client.activity':
            # Dispatched much later at t=1050.0, after a prompt.submit at t=1020.0.
            assert report(transport, req['params']) is None
            activity_done.set()
        return {'jsonrpc': '2.0', 'id': req['id'], 'result': {}}

    monkeypatch.setattr(ws_mod, '_dispatch_request', dispatch)
    sock = ObservingSocket()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc(1, 'session.interrupt'))
        await asyncio.wait_for(interrupt_started.wait(), timeout=2.0)

        sock.inbound.put_nowait({
            'jsonrpc': '2.0', 'id': 2, 'method': 'client.activity',
            'params': {'sessions': ['s1'], 'idle_seconds': 5, 'basis': 'system', 'can_alert': False},
        })
        await asyncio.wait_for(activity_queued.wait(), timeout=2.0)
        # Send gateway.ping after client.activity: its reply guarantees the reader finished queueing
        # client.activity with received_at=1005.0 while the control lane is still blocked.
        sock.inbound.put_nowait(rpc(3, 'gateway.ping'))
        await async_wait_until(lambda: any(f.get('id') == 3 for f in sock.sent), timeout=2.0,
                               what='gateway.ping reply confirming client.activity was queued')
        # Simulate prompt.submit arriving at t=1020.0, before the queued negative report runs at t=1050.0.
        now[0] = 1020.0
        seen_transport['t'].client_presence.seen('home', 's1', 1020.0)
        now[0] = 1050.0
        interrupt_release.set()
        await asyncio.wait_for(activity_done.wait(), timeout=2.0)

        # Because client.activity was stamped at t=1005.0 (< 1020.0), it must not poison the submit!
        assert seen_transport['t'].client_presence.read('home', 's1', 1050.0) == (30.0, 'input', None)
        assert seen_transport['t'].client_presence.read_client(1050.0) == (30.0, 'input', None)
    finally:
        interrupt_release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, timeout=5.0)


# ── turn_client updates on steer / redirect / steer_queued ───────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize('verb,opening_client,opening_origin', [
    ('steer', MOBILE, None),
    ('redirect', None, 'process_notification'),
])
async def test_turn_client_updated_on_steer_and_redirect(tmp_path, verb, opening_client, opening_origin):
    from gateway.session_busy_controls import correct
    from gateway.session_contract import SessionRef
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'gui')
        event = _make_event('opening')
        if opening_origin:
            event.set_turn_origin(opening_origin)
        rewritten = dataclasses.replace(event, text='rewritten')
        rewritten._rewritten_from = event
        turn_state = TurnState(event=event)
        slot = SimpleNamespace(turn=turn_state)
        runner = SimpleNamespace(_draining=False, _peek_session_state=lambda key: slot if key == 's' else None)
        authority = SessionAuthority(runner, profile_id='default', instance_id='owner',
                                     epoch=db.runtime.begin_epoch(instance_id='owner'), persistence=db)
        authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id='s'), 's')
        agent = SimpleNamespace(steer=lambda text: True, redirect=lambda text: True)
        authority.executing['s'] = 1
        authority.adopted['s'] = (1, agent)
        authority.sessions['s'].event_stream.execution = {'execution_generation': 1, 'admission_id': 'a1'}
        transport = SimpleNamespace(client_identity=DESKTOP)
        conn = AuthorityConnection(authority, transport, {'user_id': 'owner'}, operator=True)
        anon = AuthorityConnection(authority, SimpleNamespace(client_identity=None), {'user_id': 'owner'}, operator=True)
        tokens = set_session_vars(platform='local', chat_id='s', session_key='s', session_id='s', turn_event=rewritten)
        try:
            with surface_turn_scope({'client': opening_client} if opening_client else None):
                assert turn_client() == opening_client
                assert turn_origin() == opening_origin
                res = await correct(conn, SessionRef('default', 's'),
                                    {'session_id': 's', 'text': 'adjust', 'execution_generation': 1}, verb=verb)
                assert res['status'] in ('queued', 'redirected'), res
                assert surface_turn_client() == DESKTOP
                assert turn_client() == DESKTOP
                assert turn_origin() is None
                # Unannounced connection leaves the recorded turn_client intact.
                await correct(anon, SessionRef('default', 's'),
                              {'session_id': 's', 'text': 'more', 'execution_generation': 1}, verb=verb)
                assert turn_client() == DESKTOP
        finally:
            clear_session_vars(tokens)
            await anon.close()
            await conn.close()


@pytest.mark.asyncio
async def test_turn_client_updated_on_steer_queued(tmp_path, monkeypatch):
    from gateway.session_queued_controls import steer_queued
    from tests.gateway.test_prompt_queued_controls import Turn, interactive
    from tests.gateway.test_session_authority_cancel_settlement import REF, _authority, _submit

    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    event = _make_event('opening')
    event.set_turn_origin('delegation_result')
    slot = SimpleNamespace(turn=TurnState(event=event))
    authority.runner._peek_session_state = lambda key: slot
    turn = Turn(monkeypatch)
    transport = SimpleNamespace(client_identity=DESKTOP)
    conn = AuthorityConnection(authority, transport, {'user_id': 'owner'}, operator=True)
    tokens = set_session_vars(platform='local', chat_id='s', session_key='s', session_id='s', turn_event=event)
    with db:
        try:
            await _submit(authority, 'running')
            await asyncio.wait_for(turn.claimed.wait(), 10)
            queued = await _submit(authority, 'queued steer')
            with surface_turn_scope({'client': MOBILE}):
                assert turn_client() == MOBILE
                assert turn_origin() == 'delegation_result'
                await steer_queued(conn, REF, {'session_id': 's', 'admission_id': queued.admission_id})
                assert turn_client() == DESKTOP
                assert turn_origin() is None
                # Replay path also stays consistent and accepts retry cleanly.
                await steer_queued(conn, REF, {'session_id': 's', 'admission_id': queued.admission_id})
                assert turn_client() == DESKTOP
        finally:
            turn.release.set()
            if authority.sessions['s'].task is not None:
                await asyncio.wait_for(authority.sessions['s'].task, 10)
            clear_session_vars(tokens)
            await conn.close()


@pytest.mark.asyncio
async def test_turn_client_updated_on_latched_steer(tmp_path):
    from gateway.session_busy_controls import correct
    from gateway.session_contract import SessionRef
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'gui')
        event = _make_event('opening')
        slot = SimpleNamespace(turn=TurnState(event=event))
        runner = SimpleNamespace(_draining=False, _peek_session_state=lambda key: slot if key == 's' else None,
                                 _adapter_for_source=lambda source: None)
        authority = SessionAuthority(runner, profile_id='default', instance_id='owner',
                                     epoch=db.runtime.begin_epoch(instance_id='owner'), persistence=db)
        authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id='s'), 's')
        authority.executing['s'] = 1  # running, no agent adopted yet -> steer latches
        authority.sessions['s'].event_stream.execution = {'execution_generation': 1, 'admission_id': 'a1'}
        conn = AuthorityConnection(authority, SimpleNamespace(client_identity=DESKTOP), {'user_id': 'owner'}, operator=True)
        tokens = set_session_vars(platform='local', chat_id='s', session_key='s', session_id='s', turn_event=event)
        try:
            with surface_turn_scope({'client': MOBILE}):
                res = await correct(conn, SessionRef('default', 's'),
                                    {'session_id': 's', 'text': 'early', 'execution_generation': 1}, verb='steer')
                assert res['status'] == 'queued', res
                assert turn_client() == DESKTOP
        finally:
            clear_session_vars(tokens)
            await conn.close()


# ── Cross-lane ordering, null can_alert, opaque connection_id, replay lock, retired sibling ──────


@pytest.mark.asyncio
async def test_delayed_prompt_submit_cannot_resurrect_after_overtaking_away(monkeypatch):
    from gateway import session_presence
    _stub_ws_runtime(monkeypatch)
    now = [1.0]
    monkeypatch.setattr(ws_mod, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(session_presence, 'time', SimpleNamespace(monotonic=lambda: now[0]))

    shell_started = asyncio.Event()
    shell_release = asyncio.Event()
    away_done = asyncio.Event()
    submit_done = asyncio.Event()
    seen_transport = {}
    orig_read = Socket.receive_text

    class ObservingSocket(Socket):
        async def receive_text(self) -> str:
            text = await orig_read(self)
            if '"prompt.submit"' in text:
                now[0] = 1.5
            elif '"client.activity"' in text:
                now[0] = 2.0
            return text

    async def dispatch(authority, req, method, transport):
        seen_transport['t'] = transport
        if method == 'shell.exec':
            shell_started.set()
            await shell_release.wait()
        elif method == 'client.activity':
            assert report(transport, req['params']) is None
            away_done.set()
        elif method == 'prompt.submit':
            conn = SimpleNamespace(transport=transport, authority=SimpleNamespace(profile_id='home'))
            session_presence.touch(conn, method, req['params'])
            submit_done.set()
        return {'jsonrpc': '2.0', 'id': req['id'], 'result': {}}

    monkeypatch.setattr(ws_mod, '_dispatch_request', dispatch)
    sock = ObservingSocket()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc(1, 'shell.exec'))
        await asyncio.wait_for(shell_started.wait(), timeout=2.0)

        sock.inbound.put_nowait({'jsonrpc': '2.0', 'id': 2, 'method': 'prompt.submit', 'params': {'session_id': 's1'}})
        sock.inbound.put_nowait(rpc(3, 'gateway.ping'))
        await async_wait_until(lambda: any(f.get('id') == 3 for f in sock.sent), timeout=2.0,
                               what='ping after prompt.submit queued')

        sock.inbound.put_nowait({
            'jsonrpc': '2.0', 'id': 4, 'method': 'client.activity',
            'params': {'sessions': [], 'idle_seconds': 0, 'basis': 'system', 'away': True},
        })
        await asyncio.wait_for(away_done.wait(), timeout=2.0)

        now[0] = 10.0
        shell_release.set()
        await asyncio.wait_for(submit_done.wait(), timeout=2.0)

        presence = seen_transport['t'].client_presence
        assert presence.read('home', 's1', 10.0) is None
        assert presence.read_client(10.0) is None

        # Equal timestamp to _last_away_at is still ignored; strictly newer is accepted; older never rolls back.
        presence.seen('home', 's1', 2.0)
        assert presence.read_client(10.0) is None
        presence.seen('home', 's1', 2.5)
        assert presence.read('home', 's1', 10.0) == (7.5, 'input', None)
        assert presence.read_client(10.0) == (7.5, 'input', None)
        presence.seen('home', 's1', 2.2)
        assert presence.read('home', 's1', 10.0) == (7.5, 'input', None)
        assert presence.read_client(10.0) == (7.5, 'input', None)
    finally:
        shell_release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, timeout=5.0)


@pytest.mark.asyncio
async def test_delayed_prompt_submit_cannot_clear_overtaking_can_alert_false(monkeypatch):
    from gateway import session_presence
    _stub_ws_runtime(monkeypatch)
    now = [1.0]
    monkeypatch.setattr(ws_mod, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(session_presence, 'time', SimpleNamespace(monotonic=lambda: now[0]))

    shell_started = asyncio.Event()
    shell_release = asyncio.Event()
    activity_done = asyncio.Event()
    submit_done = asyncio.Event()
    seen_transport = {}
    orig_read = Socket.receive_text

    class ObservingSocket(Socket):
        async def receive_text(self) -> str:
            text = await orig_read(self)
            if '"prompt.submit"' in text:
                now[0] = 1.5
            elif '"client.activity"' in text:
                now[0] = 20.0
            return text

    async def dispatch(authority, req, method, transport):
        seen_transport['t'] = transport
        if method == 'shell.exec':
            shell_started.set()
            await shell_release.wait()
        elif method == 'client.activity':
            assert report(transport, req['params']) is None
            activity_done.set()
        elif method == 'prompt.submit':
            conn = SimpleNamespace(transport=transport, authority=SimpleNamespace(profile_id='home'))
            session_presence.touch(conn, method, req['params'])
            submit_done.set()
        return {'jsonrpc': '2.0', 'id': req['id'], 'result': {}}

    monkeypatch.setattr(ws_mod, '_dispatch_request', dispatch)
    sock = ObservingSocket()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc(1, 'shell.exec'))
        await asyncio.wait_for(shell_started.wait(), timeout=2.0)

        sock.inbound.put_nowait({'jsonrpc': '2.0', 'id': 2, 'method': 'prompt.submit', 'params': {'session_id': 's1'}})
        sock.inbound.put_nowait(rpc(3, 'gateway.ping'))
        await async_wait_until(lambda: any(f.get('id') == 3 for f in sock.sent), timeout=2.0,
                               what='ping after prompt.submit queued')

        # last_input = 20.0 - 19.0 = 1.0 (< 1.5), reported_at = 20.0 (> 1.5).
        sock.inbound.put_nowait({
            'jsonrpc': '2.0', 'id': 4, 'method': 'client.activity',
            'params': {'sessions': ['s1'], 'idle_seconds': 19.0, 'basis': 'system', 'can_alert': False},
        })
        await asyncio.wait_for(activity_done.wait(), timeout=2.0)

        now[0] = 25.0
        shell_release.set()
        await asyncio.wait_for(submit_done.wait(), timeout=2.0)

        presence = seen_transport['t'].client_presence
        # prompt.submit stamped at 1.5 <= reported_at 20.0 must keep can_alert=False.
        assert presence.read('home', 's1', 25.0) == (23.5, 'input', False)
        assert presence.read_client(25.0) == (23.5, 'input', False)
    finally:
        shell_release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, timeout=5.0)


@pytest.mark.asyncio
async def test_client_activity_explicit_null_can_alert_matches_omitted(tmp_path, monkeypatch):
    from gateway.session_presence import activity_problem
    assert activity_problem({'sessions': ['s1'], 'idle_seconds': 1, 'basis': 'system', 'can_alert': None}) is None
    assert activity_problem({'sessions': [], 'idle_seconds': 0, 'basis': 'system', 'can_alert': None}) is None
    assert activity_problem({'sessions': ['s1'], 'idle_seconds': 1, 'basis': 'system', 'can_alert': 'yes'}) is not None
    assert activity_problem({'sessions': ['s1'], 'idle_seconds': 1, 'basis': 'system', 'away': None}) is not None

    conn = await _connect(tmp_path, monkeypatch)
    transport = _peer(dict(conn.connection._identity))
    ac = AuthorityConnection(conn.authority, transport, dict(conn.connection._identity))
    try:
        resp = await ac.dispatch({
            'jsonrpc': '2.0', 'id': 1, 'method': 'client.activity',
            'params': {'sessions': ['s1'], 'idle_seconds': 2, 'basis': 'system', 'can_alert': None},
        })
        assert resp == {'jsonrpc': '2.0', 'id': 1, 'result': {}}
        read = transport.client_presence.read_client(transport.client_presence._last_reported_at)
        assert read == (2.0, 'system', True)

        withdraw = await ac.dispatch({
            'jsonrpc': '2.0', 'id': 2, 'method': 'client.activity',
            'params': {'sessions': [], 'idle_seconds': 0, 'basis': 'system', 'can_alert': None},
        })
        assert withdraw == {'jsonrpc': '2.0', 'id': 2, 'result': {}}
        assert transport.client_presence.read_client(transport.client_presence._last_reported_at) is None

        bad = await ac.dispatch({
            'jsonrpc': '2.0', 'id': 3, 'method': 'client.activity',
            'params': {'sessions': ['s1'], 'idle_seconds': 1, 'basis': 'system', 'can_alert': 'yes'},
        })
        assert bad['error']['code'] in (4000, 4001)
    finally:
        await ac.close()
        await conn.connection.close()


@pytest.mark.asyncio
async def test_overtaking_client_capabilities_not_overwritten_by_older_client_hello(monkeypatch):
    from gateway import session_hello, session_presence
    from tui_gateway import server_requests
    from tui_gateway.connection_capabilities import apply_client_capabilities
    _stub_ws_runtime(monkeypatch)
    # Keep monotonic clock frozen so sequence tie-breaking is also exercised.
    monkeypatch.setattr(ws_mod, 'time', SimpleNamespace(monotonic=lambda: 100.0))

    shell_started = asyncio.Event()
    shell_release = asyncio.Event()
    caps_done = asyncio.Event()
    hello_done = asyncio.Event()
    seen_transport = {}

    class Conn:
        actor = SimpleNamespace(profile_id='owned')

        def __init__(self, transport):
            self.transport = transport

    async def dispatch(authority, req, method, transport):
        seen_transport['t'] = transport
        if method == 'shell.exec':
            shell_started.set()
            await shell_release.wait()
        elif method == 'client.capabilities':
            apply_client_capabilities(transport, req['params'])
            caps_done.set()
        elif method == 'client.hello':
            await session_hello.hello(Conn(transport), None, req['params'])
            hello_done.set()
        return {'jsonrpc': '2.0', 'id': req['id'], 'result': {}}

    monkeypatch.setattr(ws_mod, '_dispatch_request', dispatch)
    sock = Socket()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        sock.inbound.put_nowait(rpc(1, 'shell.exec'))
        await asyncio.wait_for(shell_started.wait(), timeout=2.0)

        # Older client.hello arrives first on serial lane (v1.0, server_requests=False).
        sock.inbound.put_nowait({
            'jsonrpc': '2.0', 'id': 2, 'method': 'client.hello',
            'params': {'capabilities': {
                'client': {'name': 'hermes-desktop', 'version': '1.0', 'kind': 'desktop'},
                'server_requests': False,
            }},
        })
        sock.inbound.put_nowait(rpc(3, 'gateway.ping'))
        await async_wait_until(lambda: any(f.get('id') == 3 for f in sock.sent), timeout=2.0,
                               what='ping after client.hello queued')

        # Newer client.capabilities overtakes on control lane (v2.0, server_requests=True).
        sock.inbound.put_nowait({
            'jsonrpc': '2.0', 'id': 4, 'method': 'client.capabilities',
            'params': {
                'client': {'name': 'hermes-desktop', 'version': '2.0', 'kind': 'desktop'},
                'server_requests': True,
            },
        })
        await asyncio.wait_for(caps_done.wait(), timeout=2.0)

        shell_release.set()
        await asyncio.wait_for(hello_done.wait(), timeout=2.0)

        t = seen_transport['t']
        assert t.client_identity == {'name': 'hermes-desktop', 'version': '2.0', 'kind': 'desktop'}
        assert server_requests.is_advertised(t) if hasattr(server_requests, 'is_advertised') else t in server_requests._answering_clients

        # Partial control-lane update (server_requests only) must not discard an older hello's client key.
        class _PartialTransport:
            client_identity = None
            skin_etag = 'e'

        pt = _PartialTransport()
        try:
            with session_presence.receipt_time(10.0, 2):
                apply_client_capabilities(pt, {'server_requests': True})
            with session_presence.receipt_time(10.0, 1):
                apply_client_capabilities(pt, {'client': {'name': 'hermes-desktop', 'version': '1.0', 'kind': 'desktop'},
                                               'server_requests': False})
            assert pt.client_identity == {'name': 'hermes-desktop', 'version': '1.0', 'kind': 'desktop'}
            assert pt in server_requests._answering_clients
        finally:
            server_requests.forget(pt)

        # Bare object() transport does not raise AttributeError when writing _capabilities_order.
        bare = object()
        with session_presence.receipt_time(5.0, 1):
            apply_client_capabilities(bare, {})
    finally:
        shell_release.set()
        if 't' in seen_transport:
            server_requests.forget(seen_transport['t'])
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, timeout=5.0)


@pytest.mark.asyncio
async def test_steer_queued_idempotent_replay_does_not_overwrite_newer_turn_client_and_holds_lock(tmp_path, monkeypatch):
    from gateway import session_busy_controls
    from gateway.session_queued_controls import steer_queued
    from tests.gateway.test_prompt_queued_controls import Turn, interactive
    from tests.gateway.test_session_authority_cancel_settlement import REF, _authority, _submit

    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    event = _make_event('opening')
    slot = SimpleNamespace(turn=TurnState(event=event))
    authority.runner._peek_session_state = lambda key: slot
    turn = Turn(monkeypatch)
    desktop_conn = AuthorityConnection(authority, SimpleNamespace(client_identity=DESKTOP), {'user_id': 'owner'}, operator=True)
    mobile_conn = AuthorityConnection(authority, SimpleNamespace(client_identity=MOBILE), {'user_id': 'owner'}, operator=True)
    tokens = set_session_vars(platform='local', chat_id='s', session_key='s', session_id='s', turn_event=event)

    lock_states = []
    orig_notify = session_busy_controls.notify_person_joined

    def spy_notify(auth, ref, conn):
        lock_states.append(auth.sessions[ref.session_id].event_stream.lock.locked())
        orig_notify(auth, ref, conn)

    monkeypatch.setattr(session_busy_controls, 'notify_person_joined', spy_notify)
    with db:
        try:
            await _submit(authority, 'running')
            await asyncio.wait_for(turn.claimed.wait(), 10)
            queued = await _submit(authority, 'queued steer')
            with surface_turn_scope({'client': MOBILE}):
                await steer_queued(desktop_conn, REF, {'session_id': 's', 'admission_id': queued.admission_id})
                assert turn_client() == DESKTOP
                assert lock_states == [True]

                # A newer steer updates turn_client to MOBILE; idempotent replay must not overwrite it.
                event.set_turn_client(MOBILE)
                await steer_queued(desktop_conn, REF, {'session_id': 's', 'admission_id': queued.admission_id})
                assert turn_client() == MOBILE
                assert lock_states == [True]

                # Replay of a committed-but-not-yet-delivered transfer DOES notify while holding the lock.
                _, transfers = authority.steer_transfers['s']
                transfers[queued.admission_id] = False
                await steer_queued(mobile_conn, REF, {'session_id': 's', 'admission_id': queued.admission_id})
                assert turn_client() == MOBILE
                assert lock_states == [True, True]
        finally:
            turn.release.set()
            if authority.sessions['s'].task is not None:
                await asyncio.wait_for(authority.sessions['s'].task, 10)
            clear_session_vars(tokens)
            await desktop_conn.close()
            await mobile_conn.close()


def test_connection_id_is_opaque_and_works_on_bare_object_transport():
    shared = SimpleNamespace(client_identity=DESKTOP, client_presence=ClientPresence())
    bare = object()
    runner = SimpleNamespace(session_authorities=[])
    auth_a = SimpleNamespace(profile_id='p1', runner=runner, retired=False,
                             events={'tid-a': shared, 'tid-bare': bare},
                             sessions={'s': SimpleNamespace(subscribers={
                                 '1': SimpleNamespace(transport_id='tid-a'),
                                 '2': SimpleNamespace(transport_id='tid-bare'),
                             })})
    auth_b = SimpleNamespace(profile_id='p2', runner=runner, retired=False,
                             events={'tid-b': shared},
                             sessions={'s': SimpleNamespace(subscribers={'1': SimpleNamespace(transport_id='tid-b')})})
    runner.session_authorities[:] = [auth_a, auth_b]

    va = viewers(auth_a, 's')
    vb = viewers(auth_b, 's')
    ac = active_clients(auth_a)
    for entry in (*va, *vb, *ac):
        assert entry['connection_id'] not in (str(id(shared)), str(id(bare)))
    assert next(e for e in va if e['name'] == 'hermes-desktop')['connection_id'] == shared.client_presence.connection_id
    assert next(e for e in vb if e['name'] == 'hermes-desktop')['connection_id'] == shared.client_presence.connection_id
    assert next(e for e in va if e['name'] is None)['connection_id'] == 'tid-bare'
    assert next(e for e in ac if e['name'] is None)['connection_id'] == 'tid-bare'


@pytest.mark.asyncio
async def test_retire_sibling_skips_close_on_retired_authority_and_queue_request_pops_on_park_error(caplog, monkeypatch):
    from gateway.session_controls import _retire_sibling

    closed = []
    released = []

    async def fail_close():
        closed.append(True)
        raise AssertionError('close() must not run on a retired authority')

    old = SimpleNamespace(
        authority=SimpleNamespace(retired=True, sessions={'s1': object()}),
        subscriptions={'s1': 'sub-1'},
        handed_back={'s1'},
        _siblings={},
        close=fail_close,
        _release=lambda: released.append(True),
    )
    with caplog.at_level(logging.ERROR):
        _retire_sibling(old)
        await asyncio.sleep(0)
    assert released == [True]
    assert closed == []
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []

    # queue_request removes _received_at entry if bounded_park raises.
    lanes = ws_mod._WSDispatchLanes('peer-test')

    async def fail_park(aw, stage):
        aw.close()
        raise ws_mod._SendFailed

    monkeypatch.setattr(lanes, 'bounded_park', fail_park)
    req = {'jsonrpc': '2.0', 'id': 1, 'method': 'prompt.submit', 'params': {'session_id': 's1'}}
    with pytest.raises(ws_mod._SendFailed):
        await lanes.queue_request(req, received_at=42.0)
    assert id(req) not in lanes._received_at


@pytest.mark.asyncio
async def test_capabilities_and_hello_offload_desktop_boot_after_sync_state(monkeypatch):
    import threading
    from gateway import session_hello
    from gateway.runtime_bootstrap import _PURPOSE_CAPABILITIES
    from gateway.session_contract import SessionActor
    from hermes_cli import process_identity

    loop_tid = threading.get_ident()
    boot_tids: list[int] = []
    boot_seen_state: list[tuple] = []
    boot_started = threading.Event()
    boot_release = threading.Event()

    class _BootTransport:
        def __init__(self):
            self.client_identity: dict | None = None
            self.auth_identity = {'user_id': 'owner'}
            self.desktop_local = False
            self.skin_etag = 'etag-boot'
            self.client_presence = ClientPresence()

    transport = _BootTransport()

    def fake_boot():
        tid = threading.get_ident()
        boot_tids.append(tid)
        boot_seen_state.append((transport.client_identity, transport.desktop_local))
        boot_started.set()
        if tid != loop_tid:
            assert boot_release.wait(timeout=5.0), 'boot worker was not released'

    monkeypatch.setattr(server, 'begin_local_desktop_boot', fake_boot)
    monkeypatch.setattr(process_identity, 'local_desktop_client', lambda identity, raw: bool(raw))

    conn = SimpleNamespace(
        transport=transport,
        actor=SessionActor('owner', 'default', frozenset(_PURPOSE_CAPABILITIES['interactive']), 't-boot'),
    )

    # 1. capabilities(): identity and desktop_local are set synchronously before the boot thread finishes.
    cap_task = asyncio.create_task(session_hello.capabilities(conn, None, {'client': DESKTOP, 'desktop_local': True}))
    try:
        assert await asyncio.to_thread(boot_started.wait, 2.0)
        assert boot_tids[-1] != loop_tid, 'begin_local_desktop_boot must not run on the event loop'
        assert not cap_task.done()
        assert transport.client_identity == DESKTOP
        assert transport.desktop_local is True
        assert boot_seen_state[-1] == (DESKTOP, True)
    finally:
        boot_release.set()
        await asyncio.wait_for(cap_task, timeout=2.0)

    # 2. hello(): same synchronous state update + off-loop boot.
    boot_started.clear()
    boot_release.clear()
    transport.client_identity = None
    transport.desktop_local = False
    hello_task = asyncio.create_task(
        session_hello.hello(conn, None, {'capabilities': {'client': MOBILE, 'desktop_local': True}})
    )
    try:
        assert await asyncio.to_thread(boot_started.wait, 2.0)
        assert boot_tids[-1] != loop_tid, 'begin_local_desktop_boot in hello() must not run on the event loop'
        assert not hello_task.done()
        assert transport.client_identity == MOBILE
        assert transport.desktop_local is True
        assert boot_seen_state[-1] == (MOBILE, True)
    finally:
        boot_release.set()
        res = await asyncio.wait_for(hello_task, timeout=2.0)
    assert 'capabilities_result' in res
    assert len(boot_tids) == 2


@pytest.mark.asyncio
async def test_latched_steer_preserves_client_across_adopt_agent_and_drops_stale_gen(tmp_path):
    from gateway.session_busy_controls import correct
    from gateway.session_contract import SessionRef

    class _Agent:
        def __init__(self):
            self.steered: list[tuple[str, str | None]] = []

        def steer(self, text, *, voice=None):
            self.steered.append((text, voice))
            return True

    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'gui')
        slot = SimpleNamespace(turn=TurnState(event=None))
        runner = SimpleNamespace(_draining=False, _peek_session_state=lambda key: slot if key == 's' else None,
                                 _adapter_for_source=lambda source: None)
        authority = SessionAuthority(runner, profile_id='default', instance_id='owner',
                                     epoch=db.runtime.begin_epoch(instance_id='owner'), persistence=db)
        authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id='s'), 's')
        authority.executing['s'] = 1
        authority.sessions['s'].event_stream.execution = {'execution_generation': 1, 'admission_id': 'a1'}
        desktop_conn = AuthorityConnection(authority, SimpleNamespace(client_identity=DESKTOP), {'user_id': 'owner'}, operator=True)
        mobile_conn = AuthorityConnection(authority, SimpleNamespace(client_identity=MOBILE), {'user_id': 'owner'}, operator=True)
        try:
            # 1. Steer latches while running_event() is still None (e.g. during on_session_open).
            res = await correct(desktop_conn, SessionRef('default', 's'),
                                {'session_id': 's', 'text': 'early', 'execution_generation': 1}, verb='steer')
            assert res['status'] == 'queued', res
            assert 's' in authority.pending_steers

            # Runner installs the turn event and adopts the agent; client and turn_origin update must apply.
            event1 = _make_event('opening')
            event1.set_turn_origin('delegation_result')
            slot.turn.event = event1
            agent1 = _Agent()
            authority.adopt_agent('s', 1, agent1)
            assert agent1.steered == [('early', None)]
            assert not authority.pending_steers
            tokens = set_session_vars(platform='local', chat_id='s', session_key='s', session_id='s', turn_event=event1)
            try:
                with surface_turn_scope({'client': MOBILE}):
                    assert turn_client() == DESKTOP
                    assert turn_origin() is None
            finally:
                clear_session_vars(tokens)

            # 2. Stale-generation latched steer is dropped on adopt_agent without altering the new generation.
            authority.adopted.pop('s', None)
            slot.turn.event = None
            res2 = await correct(mobile_conn, SessionRef('default', 's'),
                                 {'session_id': 's', 'text': 'stale', 'execution_generation': 1}, verb='steer')
            assert res2['status'] == 'queued', res2
            authority.executing['s'] = 2
            authority.sessions['s'].event_stream.execution = {'execution_generation': 2, 'admission_id': 'a2'}
            event2 = _make_event('next')
            event2.set_turn_client(DESKTOP)
            event2.set_turn_origin('process_notification')
            slot.turn.event = event2
            agent2 = _Agent()
            authority.adopt_agent('s', 2, agent2)
            assert agent2.steered == []
            assert not authority.pending_steers
            assert event2.turn_client() == DESKTOP
            assert event2.turn_origin() == 'process_notification'
        finally:
            await desktop_conn.close()
            await mobile_conn.close()
