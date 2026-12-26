"""A reply past MAX_SPLIT_MESSAGES goes out as one file on every path the #153476 review found (#152012)."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from gateway.config import PlatformConfig
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from tests.gateway.test_reply_file_handoff import _telegram, _body, _Bot
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram import adapter as tg

@pytest.fixture(autouse=True)
def parse(monkeypatch):
    monkeypatch.setattr(tg, 'ParseMode', SimpleNamespace(MARKDOWN_V2='MarkdownV2'))

@pytest.mark.asyncio
@pytest.mark.parametrize('commentary', [False, True])
async def test_rich_refusal_recounts_before_legacy_flood(commentary):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token='fake', extra={'rich_messages': True}))
    adapter._telegram_chat_outbound_slot_secs = 0
    bot = _Bot()
    bot.do_api_request = AsyncMock(side_effect=RuntimeError('Bad Request: unsupported rich message'))
    adapter._bot = bot
    text = '\n\n'.join('<details><summary>Section</summary>\n\n' + _body(18000) + '\n\n</details>' for _ in range(4))
    if commentary:
        consumer = GatewayStreamConsumer(adapter, '4242')
        consumer.on_commentary(text)
        consumer.finish(text)
        await consumer.run()
    else:
        await adapter._send_with_retry('4242', text)
    bot.do_api_request.assert_awaited()
    sends = sum(k == 'send' for k, _ in bot.calls)
    assert bot.files == [text.encode()]
    assert sends <= 8

@pytest.mark.asyncio
@pytest.mark.parametrize('forum', [False, True])
@pytest.mark.parametrize('attached', [True, False])
async def test_discord_tool_long_reply_uses_file(monkeypatch, forum, attached):
    import json
    import aiohttp
    from gateway.config import Platform
    from gateway.outbound.send import _send_to_platform
    from contextlib import nullcontext
    from hermes_cli.plugins import discover_plugins
    calls = []
    class Session:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def post(self, url, **kwargs):
            calls.append(dict(kwargs, url=url))
            msg = {'id': str(len(calls)), 'attachments': [{'id': '42'}] if attached else []}
            data = {'id': '1111', 'message': msg} if url.endswith('/threads') else msg
            read = AsyncMock(side_effect=[json.dumps(data).encode(), b''])
            return nullcontext(SimpleNamespace(status=200, content=SimpleNamespace(read=read)))
    discover_plugins()
    monkeypatch.setattr(aiohttp, 'ClientSession', Session)
    monkeypatch.setattr('gateway.channel_directory.lookup_channel_type', lambda *_: 'forum' if forum else 'text')
    text = _body(60000)
    await _send_to_platform(Platform.DISCORD, PlatformConfig(enabled=True, token='fake'), '111', text)
    assert 'data' in calls[0]
    assert calls[0]['url'].endswith('/111/threads' if forum else '/111/messages')
    if attached:
        assert len(calls) == 1
    else:
        target = '/1111/messages' if forum else '/111/messages'
        assert all(c['url'].endswith(target) for c in calls[1:])
        messages = [c['json'] for c in calls[1:]]
        words = [word for msg in messages for word in msg['content'].split() if word.startswith('w')]
        assert words == text.split()

@pytest.mark.asyncio
@pytest.mark.parametrize('platform', ['discord', 'telegram'])
async def test_commentary_checks_cap_before_direct_send(platform, monkeypatch):
    from pathlib import Path
    from gateway.platforms.base import SendResult
    from plugins.platforms.discord.adapter import DiscordAdapter

    config = PlatformConfig(enabled=True, token='fake', extra={'rich_messages': True})
    if platform == 'discord':
        adapter = DiscordAdapter(config)
        text = _body(60000)
    else:
        adapter = TelegramAdapter(config)
        adapter._bot = SimpleNamespace(do_api_request=AsyncMock())
        text = '\n\n'.join('<details><summary>Section</summary>\n\n' + _body(18000) + '\n\n</details>' for _ in range(10))
        from plugins.platforms.telegram.rich_parts import rich_part_count
        count = rich_part_count(adapter, text)
        assert count is not None and count > adapter.MAX_SPLIT_MESSAGES

    files = []
    async def upload(chat_id, path, **kwargs):
        files.append(Path(path).read_bytes())
        return SendResult(success=True, message_id='42')

    monkeypatch.setattr(adapter, 'send_reply_document', upload)
    adapter.send = AsyncMock(return_value=SendResult(success=True))
    consumer = GatewayStreamConsumer(adapter, '4242')
    consumer.on_commentary(text)
    consumer.finish(text)
    await consumer.run()
    assert files == [text.encode()]
    adapter.send.assert_not_awaited()

@pytest.mark.asyncio
async def test_caption_only_commentary_reuses_discord_forum_post(monkeypatch):
    from plugins.platforms.discord import adapter as dc

    monkeypatch.setattr(dc, 'discord', SimpleNamespace(File=lambda path, filename: SimpleNamespace(filename=filename)))
    adapter = dc.DiscordAdapter(PlatformConfig(enabled=True, token='fake'))
    thread = SimpleNamespace(id=222, send=AsyncMock(return_value=SimpleNamespace(id=333)))
    starter = SimpleNamespace(thread=thread, message=SimpleNamespace(id=222, attachments=[]))
    forum = SimpleNamespace(id=111, create_thread=AsyncMock(return_value=starter))
    adapter._client = SimpleNamespace()
    adapter._resolve_channel = AsyncMock(side_effect={'111': forum, '222': thread}.get)
    adapter._is_forum_parent = lambda channel: channel is forum
    adapter.delete_message = AsyncMock()

    text = _body(60000)
    consumer = GatewayStreamConsumer(adapter, '111', metadata={'source': 'handoff'})
    consumer.on_commentary(text)
    consumer.finish(text)
    await consumer.run()

    forum.create_thread.assert_awaited_once()
    assert forum.create_thread.await_args.kwargs['files']
    adapter.delete_message.assert_not_awaited()
    words = [word for call in thread.send.await_args_list
             for word in call.kwargs['content'].split() if word.startswith('w')]
    assert words == text.split()
    assert consumer.metadata == {'source': 'handoff'}

@pytest.mark.asyncio
async def test_file_segment_remains_known_as_delivered():
    adapter = _telegram()
    text = _body(60000)
    c = GatewayStreamConsumer(adapter, '4242')
    c.on_delta(text)
    c.on_segment_break()
    # After a tool round the agent streams the same reply again, led by a "\n\n" paragraph break.
    again = '\n\n' + text
    for i in range(0, len(again), 1500):
        c.on_delta(again[i:i + 1500])
    c.finish(text)
    await c.run()
    from gateway.run_turn import GatewayTurnMixin
    confirmed = GatewayTurnMixin._run_agent_stream_confirmed_final_delivery(c, text)
    if not confirmed:
        await adapter._send_with_retry('4242', text)
    assert adapter._bot.files == [text.encode()]

@pytest.mark.asyncio
async def test_completed_commentary_reply_also_hands_off():
    adapter = _telegram()
    text = _body(60000)
    c = GatewayStreamConsumer(adapter, '4242')
    c.on_commentary(text)
    c.finish(text)
    await c.run()
    assert adapter._bot.files == [text.encode()]


@pytest.mark.asyncio
async def test_stream_reply_file_surfaces_route_fallback_marker(caplog):
    """Finding 3: long-reply files on the streamed lane forward and log route markers."""
    import logging
    from gateway.platforms.base import SendResult

    adapter = _telegram()
    text = _body(60000)
    uploads = []

    async def upload(chat_id, path, **kwargs):
        uploads.append(path)
        return SendResult(success=True, message_id='42', raw_response={
            'thread_fallback': True, 'requested_thread_id': 631677})

    adapter.send_reply_document = upload
    consumer = GatewayStreamConsumer(adapter, '4242', metadata={'thread_id': '631677'})
    consumer._ceiling_hit = True
    with caplog.at_level(logging.WARNING, logger='gateway.stream_consumer'):
        delivered = await consumer._deliver_reply_file(text)

    assert delivered is True
    assert len(uploads) == 1
    assert consumer._handoff_route_markers == {
        'thread_fallback': True, 'requested_thread_id': 631677}
    assert "fell back from its route" in caplog.text
    assert "631677" in caplog.text


@pytest.mark.asyncio
async def test_multipart_reply_file_keeps_later_requested_thread_id():
    """L3: an early part without requested_thread_id must not mask a later part's id."""
    from gateway.platforms.base import SendResult
    from gateway.platforms.helpers import send_reply_as_file

    adapter = _telegram()
    adapter.REPLY_FILE_MAX_BYTES = 60
    raw_by_part = [
        {'thread_fallback': True},
        {'thread_fallback': True, 'requested_thread_id': 7},
    ]
    uploads = []

    async def upload(chat_id, path, **kwargs):
        uploads.append(path)
        return SendResult(success=True, message_id=str(40 + len(uploads)),
                          raw_response=dict(raw_by_part[len(uploads) - 1]))

    adapter.send_reply_document = upload
    markers = {}
    ids = await send_reply_as_file(adapter, '4242', 'a' * 50 + '\n' + 'b' * 50,
                                   route_markers=markers)

    assert len(uploads) == 2
    assert ids == ['41', '42']
    assert markers['thread_fallback'] is True
    assert markers['requested_thread_id'] == 7


@pytest.mark.asyncio
@pytest.mark.parametrize('success,raw', [
    (False, {'thread_fallback': True, 'requested_thread_id': 631677}),
    (True, {'ambiguous': True, 'thread_fallback': True, 'requested_thread_id': 631677}),
], ids=['failed', 'ambiguous'])
async def test_stream_reply_file_failed_upload_surfaces_route_fallback_marker(caplog, success, raw):
    """Finding 3: a failed/ambiguous streamed reply-file upload still surfaces its route markers."""
    import logging
    from gateway.platforms.base import SendResult

    adapter = _telegram()
    text = _body(60000)
    uploads = []

    async def upload(chat_id, path, **kwargs):
        uploads.append(path)
        return SendResult(success=success, error=None if success else 'flood control',
                          raw_response=dict(raw))

    adapter.send_reply_document = upload
    consumer = GatewayStreamConsumer(adapter, '4242', metadata={'thread_id': '631677'})
    consumer._ceiling_hit = True
    with caplog.at_level(logging.WARNING, logger='gateway.stream_consumer'):
        delivered = await consumer._deliver_reply_file(text)

    assert delivered is False
    assert len(uploads) == 1
    assert consumer._handoff_route_markers == {
        'thread_fallback': True, 'requested_thread_id': 631677}
    assert "fell back from its route" in caplog.text
    assert "631677" in caplog.text
