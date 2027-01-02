"""A Grok Voice hand-off keeps its contract through the durable FIFO (native admission).

The FIFO runs a restored copy of the adapter's event: the hand-off flags must survive that
snapshot, and the delivery choice the turn makes on the copy (the voice model spoke the answer)
must reach the adapter event that sends the reply.
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import asyncio

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_results import execution_result
from persistence_assembly import close_stores_under
from tests.waiting import async_wait_until

GUILD, CHANNEL = 111, '123'


class _DiscordAdapter(BasePlatformAdapter):
    async def connect(self, **kwargs):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {'name': 'general', 'type': 'group'}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(content)
        return SendResult(success=True, message_id='s')


class _Controller:
    """The live hand-off: it takes the finished answer and speaks its own summary."""

    session = SimpleNamespace(alive=True, config=SimpleNamespace(discord_text_mirror=False))

    def __init__(self):
        self.completed = []

    def on_turn_complete(self, task, response, *, interrupted):
        self.completed.append((task, response))
        return True


@pytest.mark.asyncio
async def test_queued_hand_off_answer_goes_to_the_voice_model_not_the_text_channel(tmp_path, monkeypatch):
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    adapter = _DiscordAdapter(PlatformConfig(enabled=True), Platform.DISCORD)
    adapter.sent = []
    adapter.gateway_runner, runner.adapters = runner, {Platform.DISCORD: adapter}
    controller = _Controller()
    runner._voice_realtime_controllers = {(None, GUILD): controller}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='voice')
    runner._wire_adapter_handlers(adapter)
    seen = []

    async def turn(event, *_args, **_kwargs):
        # The completion step of ``run_turn_persistence``: only a turn the live controller owns
        # hands its answer to the voice model, and that decides the reply's delivery.
        seen.append(event.voice_consult)
        owner = runner._voice_realtime_controller_for_event(event)
        if owner is not None and owner.on_turn_complete(event.text, 'disk is 40% full', interrupted=False):
            event.voice_reply_consumed = True
        execution_result.get()['result'] = {'final_response': 'disk is 40% full', 'messages': []}
        return 'disk is 40% full'

    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    monkeypatch.setattr(adapter, '_record_delivery_obligation', AsyncMock(return_value=None))
    source = adapter.build_source(chat_id=CHANNEL, chat_type='group', user_id='42', user_name='42')
    source.scope_id = str(GUILD)
    event = MessageEvent(text='check disk usage', source=source, message_type=MessageType.TEXT,
                         raw_message=SimpleNamespace(guild_id=GUILD, guild=None), voice_consult=True)
    try:
        await adapter.handle_message(event)
        await async_wait_until(lambda: seen and not adapter._background_tasks, timeout=20, what='hand-off turn')
        assert seen == [True]
        assert controller.completed == [('check disk usage', 'disk is 40% full')]
        assert adapter.sent == []  # text mirroring is off: the voice model owns this answer
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


async def _busy_gateway(tmp_path, monkeypatch):
    """A real GatewayRunner + session authority whose first turn ('what time is it') holds the
    conversation until ``release`` is set, so the hand-off that follows takes the busy path into the
    durable FIFO (``dispatch_shared_busy``)."""
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    adapter = _DiscordAdapter(PlatformConfig(enabled=True), Platform.DISCORD)
    adapter.sent = []
    adapter.gateway_runner, runner.adapters = runner, {Platform.DISCORD: adapter}
    controller = _Controller()
    runner._voice_realtime_controllers = {(None, GUILD): controller}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='voice')
    runner._wire_adapter_handlers(adapter)
    release, seen = asyncio.Event(), []

    async def turn(event, *_args, **_kwargs):
        seen.append(event.text)
        if event.text == 'what time is it':
            await release.wait()
            execution_result.get()['result'] = {'final_response': 'noon', 'messages': []}
            return 'noon'
        owner = runner._voice_realtime_controller_for_event(event)
        if owner is not None and owner.on_turn_complete(event.text, 'disk is 40% full', interrupted=False):
            event.voice_reply_consumed = True
        execution_result.get()['result'] = {'final_response': 'disk is 40% full', 'messages': []}
        return 'disk is 40% full'

    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    monkeypatch.setattr(adapter, '_record_delivery_obligation', AsyncMock(return_value=None))
    source = adapter.build_source(chat_id=CHANNEL, chat_type='group', user_id='42', user_name='42')
    source.scope_id = str(GUILD)
    monkeypatch.setattr(runner, '_voice_channel_source', lambda _adapter, _guild, _user: source)

    def event(text, message_id, **kwargs):
        return MessageEvent(text=text, source=source, message_type=MessageType.TEXT, message_id=message_id,
                            raw_message=SimpleNamespace(guild_id=GUILD, guild=None), **kwargs)

    await adapter.handle_message(event('what time is it', 'm1'))
    await async_wait_until(lambda: seen == ['what time is it'], timeout=20, what='the first turn')
    await adapter.handle_message(event('check disk usage', 'm2', voice_consult=True))  # busy: queued
    return runner, adapter, authority, release, seen


@pytest.mark.asyncio
async def test_a_busy_hand_off_answer_is_spoken_not_posted_to_the_text_channel(tmp_path, monkeypatch):
    _runner, adapter, authority, release, seen = await _busy_gateway(tmp_path, monkeypatch)
    try:
        release.set()
        await async_wait_until(lambda: len(seen) == 2 and not adapter._background_tasks, timeout=20,
                               what='the queued hand-off turn')
        assert seen == ['what time is it', 'check disk usage']
        assert adapter.sent == ['noon']  # text mirroring is off: the voice model said the hand-off's answer
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_cancelling_a_task_withdraws_its_hand_off_from_the_durable_queue(tmp_path, monkeypatch):
    from gateway.voice_realtime.bridge import DiscordVoiceTurnRunner

    runner, adapter, authority, release, seen = await _busy_gateway(tmp_path, monkeypatch)
    try:
        turns = DiscordVoiceTurnRunner(runner, adapter, GUILD, asyncio.get_running_loop())
        turns._active_user_id = 42
        turns.withdraw(['check disk usage'])  # cancel_hermes on a task that has not started
        await asyncio.wrap_future(turns._op_tail)
        release.set()
        await async_wait_until(lambda: not adapter._background_tasks, timeout=20, what='the first turn to finish')
        await asyncio.sleep(0.5)  # health: allow HX013 -- a negative check: the withdrawn turn must never run
        assert seen == ['what time is it']
        assert adapter.sent == ['noon']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
