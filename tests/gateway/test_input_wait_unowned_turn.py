"""An input-wait notice never takes a path to a turn that cannot judge it again when the turn starts.

The session FIFO judges a queued notice at its claim. Two paths had no such row: an API session's wake is a
self-post that carries no notice, and a profile whose authority is still being built fell back to the adapter's
pending slot.
"""
import asyncio

import pytest

import terminal_backends.process_registry as pr
from gateway.config import Platform, PlatformConfig
from persistence_assembly import close_stores_under
from tests.gateway.test_input_wait_queued_turn import _Pty, _registry
from tests.gateway.test_session_end_delegations import _local


@pytest.mark.asyncio
@pytest.mark.parametrize('listener', ['api_server', 'room_link'])
async def test_an_api_turn_never_arms_a_wake(tmp_path, monkeypatch, listener):
    """Also through the internal RoomLink listener, which is kept out of ``runner.adapters``."""
    from gateway import session_api_turn
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.platforms.api_server_room_link import RoomLinkAdapter
    from gateway.session_context import async_delivery_supported, get_session_env
    runner, authority, _ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        if listener == 'api_server':
            adapter = APIServerAdapter(PlatformConfig(enabled=True))
            adapter.gateway_runner, runner.adapters = runner, {Platform.API_SERVER: adapter}
        else:
            adapter = RoomLinkAdapter(runner)
            runner.adapters, runner.room_link_adapter = {}, adapter
            # The room grant's own checks are not under test.
            monkeypatch.setattr(session_api_turn, 'check_api_settings', lambda adapter, settings: adapter)
        adapter._session_db = authority.persistence
        _, ref, _row = session_api_turn.admit_api_turn(
            adapter, session_id='api-session', user_message='hi', conversation_history=[])
        bound = []

        async def run_agent(*_args, **_kwargs):
            bound.append((get_session_env('HERMES_SESSION_PLATFORM'), async_delivery_supported()))
            return {'final_response': 'ok', 'messages': [], 'api_calls': 1}
        monkeypatch.setattr(runner, '_run_agent', run_agent)
        await authority._drain(ref)
        assert bound == [('api_server', False)]
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('answered', [True, False])
async def test_a_notice_waits_for_its_profiles_authority(tmp_path, monkeypatch, answered):
    """A rescan serves ``beta`` while its chat's job asks. The chat is routed through the default bot."""
    import gateway.session_authority as session_authority
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.profile_routing import ProfileRoute
    from plugins.platforms.discord.adapter import DiscordAdapter
    from tests.gateway.test_parked_profile_ingress import _close, _homes, _runner_with_beta_parked, _serve_beta_again
    from tests.waiting import async_wait_until
    homes = _homes(tmp_path, monkeypatch)
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    turns, release = [], asyncio.Event()
    runner = await _runner_with_beta_parked(tmp_path, monkeypatch, homes, profile_routes=[
        ProfileRoute(name='to-beta', platform='discord', profile='beta', chat_id='42')])
    try:
        adapter = DiscordAdapter(PlatformConfig(enabled=True, token='fixture-token', typing_indicator=False))
        adapter.gateway_runner, runner.adapters = runner, {Platform.DISCORD: adapter}

        async def send(*_args, **_kwargs):
            return SendResult(success=True, message_id='sent')
        monkeypatch.setattr(adapter, 'send', send)
        runner._wire_adapter_handlers(adapter)
        async def turn(event, *_args):
            turns.append(event.text)
            await release.wait()
            return 'ok'
        monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
        registry = _registry(monkeypatch)

        def drain():
            for evt in list(registry.completion_queue.queue):
                evt.pop('_watch_next_retry_at', None)  # its backoff passed
            return runner._drain_watch_notifications(registry.completion_queue)

        async def ask(name):
            job = pr.ProcessSession(
                id=name, command='deploy', notify_on_complete=True, started_at=1.0,
                session_key='agent:beta:discord:dm:42', watcher_platform='discord', watcher_chat_id='42',
                watcher_user_id='42')
            job._pty = _Pty()
            registry._running[name] = job
            job.append_output(f'{name}: Apply? [y/N] ')
            job._last_output_at = 1.0
            registry._scan_input_waits(100.0)
            await drain()
            await asyncio.sleep(0)
        build = session_authority.initialize_session_authority

        async def asked_while_building(*args, **kwargs):
            await ask('proc_a')
            # Before the fix this one waited, already checked, behind the turn the first one started.
            second = asyncio.create_task(ask('proc_b'))
            await asyncio.wait({second}, timeout=2)
            if answered:
                assert registry.submit_stdin('proc_b', 'y')['status'] == 'ok'
            release.set()
            await second
            await async_wait_until(lambda: not adapter._active_sessions, what='the adapter to be idle')
            return await build(*args, **kwargs)
        monkeypatch.setattr(session_authority, 'initialize_session_authority', asked_while_building)
        await _serve_beta_again(runner, homes[1][1].resolve())
        assert turns == []
        assert registry.completion_queue.qsize() == 2  # kept, not dropped

        source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
        await adapter.handle_message(MessageEvent(text='hello', source=source, message_id='m1'))
        await async_wait_until(lambda: turns == ['hello'], what="the person's turn on the served profile")
        for evt in registry.completion_queue.queue:  # the conversation that started the jobs
            evt['parent_session_id'] = runner.session_store.peek_session_id(evt['session_key'])
        await drain()
        assert registry.completion_queue.empty()
        told = lambda: [sum(f'{name}: Apply?' in text for text in turns) for name in ('proc_a', 'proc_b')]
        await async_wait_until(lambda: told() == [1, 0 if answered else 1] and not adapter._active_sessions,
                               what='the live notices')
    finally:
        release.set()
        _close(runner, homes)
