"""A terminal viewer leaving a conversation its chat still names must not acknowledge its lost turn.

The viewer's ``session.detach {end_reason}`` ran the owner's session-end lifecycle, which resolved an
``unknown_execution`` admission to ``terminal``: the chat read that as "my interrupted turn was
acknowledged" and the queued follower was released as discarded. The lane that currently names the
conversation decides when it ends — any conversational messaging lane, never one platform label. A
detached copy the apps own is a different thing, and it still closes
(``session_detached.detached_route_of``), as do local, API and producer-only transports.
"""

import pytest

from tests.gateway.test_viewer_close_lifecycle import _call
from tests.waiting import async_wait_until


def _adapter(platform):
    from gateway.config import Platform, PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter
    from plugins.platforms.telegram.adapter import TelegramAdapter
    adapter = TelegramAdapter if platform == Platform.TELEGRAM else DiscordAdapter
    return adapter(PlatformConfig(enabled=True, token='***', typing_indicator=False))


async def _owner(tmp_path, monkeypatch):
    """Real runner, routing, provenance, persistence and authority; only sends and turns are stubbed."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr('gateway.session_bot._watch_reply', lambda *args: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='fence-fixture')
    authority._schedule = lambda ref: None  # nothing runs a turn before the test asks it to
    return runner, authority


async def _native_owner(tmp_path, monkeypatch, platform, fields):
    """A live native conversation whose route the real adapter built, as a chat's inbound would."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_ingress_context import native_callback, register_transport_home
    runner, authority = await _owner(tmp_path, monkeypatch)
    adapter = _adapter(platform)
    runner.adapters = {platform: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    monkeypatch.setenv(f'{platform.value.upper()}_ALLOWED_USERS', '42')
    source = adapter.build_source(**fields)
    human = MessageEvent(text='human', source=adapter.build_source(**fields, message_id='human'),
                         message_id='human')
    with native_callback(runner, human, tmp_path):
        await authority.admit_native(human)
    return runner, authority, adapter, source, runner.session_store._generate_session_key(source)


def _stub_turn(runner, monkeypatch, executed):
    """Model execution and the network send, nothing else: the authority runs the real drain."""
    async def answer(event):
        from gateway.session_results import execution_result
        executed.append(event.text)
        execution_result.get()['result'] = {'final_response': 'ACK', 'completed': True, 'messages': []}
        return 'ACK'

    async def sent(*args, **kwargs):
        return True

    monkeypatch.setattr(runner, '_handle_message', answer)
    monkeypatch.setattr('gateway.session_ingress.deliver_response', sent)


@pytest.mark.asyncio
@pytest.mark.parametrize('platform', ['discord', 'telegram'])
@pytest.mark.parametrize('stored_close', [False, True], ids=['viewer-detaches', 'recovered-close'])
async def test_a_chat_keeps_unknown_turn_and_follower_after_viewer_close(
        tmp_path, monkeypatch, platform, stored_close):
    from types import SimpleNamespace

    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_ingress_context import native_callback
    from gateway.session_viewer_close import _PendingClose, settle_viewer_close

    platform = Platform(platform)
    runner, old, adapter, source, route = await _native_owner(
        tmp_path, monkeypatch, platform, dict(chat_id='648', chat_type='dm', user_id='42'))
    sid = runner.session_store.peek_session_id(route)
    assert not old.sessions[sid].detached
    store = old.persistence
    executed = []
    _stub_turn(runner, monkeypatch, executed)
    try:
        head = store.admissions.claim(epoch=old.epoch, session_id=sid)
        event = MessageEvent(text='wait behind the fence', source=source, message_id='follower')
        with native_callback(runner, event, tmp_path):
            follower = await old.admit_native(event)
        owner = await initialize_session_authority(runner, profile_id='default', instance_id='after-crash')
        await owner.recover_native_sessions([(sid, source, adapter)])
        assert store.admissions.get(admission_id=head.admission_id).status == 'unknown'

        if stored_close:
            close = _PendingClose('shutdown')
            store.runtime.store_viewer_close(owner.epoch, session_id=sid, record=close.record)
            owner.pending_closes[sid] = close
            await settle_viewer_close(owner, sid)
        else:
            viewer = AuthorityConnection(owner, SimpleNamespace(write=lambda _frame: None), {
                'provider': 'local', 'user_id': 'native', 'profile_id': 'default', 'instance_id': 'after-crash',
            })
            snapshot = await _call(viewer, 'session.resume', session_id=sid)
            await _call(viewer, 'session.detach', session_id=sid,
                        subscription_id=snapshot['subscription_id'], end_reason='shutdown')

        # Nothing ran and nothing ended: the chat still names this conversation.
        assert store.admissions.get(admission_id=head.admission_id).status == 'unknown'
        assert store.admissions.get(admission_id=follower.admission_id).status == 'queued'
        assert store.runtime.viewer_close(sid) is None
        assert sid not in owner.pending_closes
        assert owner.sessions[sid].route == route  # nothing detached or re-laned
        assert executed == []

        # The chat's own /discard resolves the probe, and the follower drains once behind it.
        from gateway.slash_commands_session import discard_lost_turns
        await discard_lost_turns(owner, sid)
        assert store.admissions.get(admission_id=head.admission_id).status == 'terminal'
        await async_wait_until(lambda: executed == ['wait behind the fence'], timeout=30,
                               what='the follower ran once after the chat discarded')
        await async_wait_until(
            lambda: store.admissions.get(admission_id=follower.admission_id).status == 'terminal', timeout=30,
            what='the follower settled after its turn')
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_detached_copy_still_closes(tmp_path, monkeypatch):
    """The chat moved past it: the copy the apps own is nobody's chat conversation any more, so its
    last viewer still ends it (the guard is the route, not the platform alone)."""
    from types import SimpleNamespace

    from gateway.config import Platform
    from gateway.session_controls import AuthorityConnection

    runner, old, adapter, _source, route = await _native_owner(
        tmp_path, monkeypatch, Platform.DISCORD, dict(chat_id='42', chat_type='dm', user_id='42'))
    sid = runner.session_store.peek_session_id(route)
    store = old.persistence
    try:
        moved_on = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
        # The chat names its next conversation (``/new``): this one is left to the apps.
        old.name_lane(route, 'next-conversation', moved_on)
        assert old.sessions[sid].detached
        assert old.sessions[sid].source.platform == Platform.DISCORD

        viewer = AuthorityConnection(old, SimpleNamespace(write=lambda _frame: None), {
            'provider': 'local', 'user_id': 'native', 'profile_id': 'default', 'instance_id': 'fence-fixture',
        })
        snapshot = await _call(viewer, 'session.resume', session_id=sid)
        await _call(viewer, 'session.detach', session_id=sid,
                    subscription_id=snapshot['subscription_id'], end_reason='tui_close')
        # Its close is honoured and waits for the FIFO to go idle (the head turn is still queued here).
        assert old.pending_closes[sid].reason == 'tui_close'
        assert store.runtime.viewer_close(sid) is not None
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_conversation_a_chat_takes_over_is_fenced(tmp_path, monkeypatch):
    """A local conversation's last viewer ends it. Once a chat names it (a cross-chat ``/resume`` or
    ``/handoff`` reaches ``name_lane``), the same close settles nothing: ownership follows the lane,
    not the surface the conversation was created on."""
    from gateway.config import Platform
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from gateway.session_viewer_close import close_viewer_session

    runner, owner = await _owner(tmp_path, monkeypatch)
    store = owner.persistence

    async def finalize(**_kwargs):
        return []
    monkeypatch.setattr(runner, '_finalize_session_off_loop', finalize)
    runner._evict_cached_agent_at_boundary = lambda key: None
    actor = SessionActor('native', 'default', frozenset({'session:create', 'session:submit', 'session:read'}),
                         'fixture')
    source = _adapter(Platform.TELEGRAM).build_source(chat_id='648', chat_type='dm', user_id='42')
    route = runner.session_store._generate_session_key(source)
    try:
        plain = create_local_session(owner, actor, {'request_id': 'plain', 'source': 'cli', 'toolsets': []})
        await close_viewer_session(owner, plain.session_id, 'tui_close')
        assert store.sessions.get(plain.session_id).ended_at is not None

        moved = create_local_session(owner, actor, {'request_id': 'moved', 'source': 'cli', 'toolsets': []})
        owner.name_lane(route, moved.session_id, source)  # the Telegram chat's /resume takes it over
        assert owner.sessions[moved.session_id].source.platform == Platform.TELEGRAM
        await close_viewer_session(owner, moved.session_id, 'tui_close')
        assert moved.session_id not in owner.pending_closes
        assert store.sessions.get(moved.session_id).ended_at is None
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_chat_takeover_lifts_the_viewer_close_refusal(tmp_path, monkeypatch):
    """A viewer closes a local conversation mid-turn, then a chat resumes it before the FIFO idles.
    The close no longer applies, so neither does its refusal of new background work."""
    from agent.subagents.background import refused_for_session
    from gateway.config import Platform
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from gateway.session_viewer_close import close_viewer_session

    runner, owner = await _owner(tmp_path, monkeypatch)
    store = owner.persistence
    actor = SessionActor('native', 'default', frozenset({'session:create', 'session:submit', 'session:read'}),
                         'fixture')
    source = _adapter(Platform.TELEGRAM).build_source(chat_id='648', chat_type='dm', user_id='42')
    try:
        sid = create_local_session(owner, actor, {'request_id': 'busy', 'source': 'cli', 'toolsets': []}).session_id
        store.admissions.admit(epoch=owner.epoch, principal_id='native', session_id=sid,
                               request_id='turn', payload={'text': 'still running'})
        await close_viewer_session(owner, sid, 'tui_close')
        assert refused_for_session((owner.profile_id, sid))

        route = runner.session_store.get_or_create_session(source).session_key
        runner.session_store.switch_session(route, sid)  # the chat's /resume

        assert owner.sessions[sid].route == route
        assert not refused_for_session((owner.profile_id, sid))
    finally:
        runner.session_store.close_all_db_handles()
