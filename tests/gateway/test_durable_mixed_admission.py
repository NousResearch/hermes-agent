"""Replay filtering must not discard the fresh tail of a partially answered batch."""
import asyncio
import contextlib
import os
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway import delivery_ledger as dl, session_ingress as ingress, shutdown_flush as spool
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SendResult, merge_pending_message_event
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.gateway.durable_crash import run_crashing_child
from tests.gateway.test_durable_output_recovery import restart


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(dl, "ledger_enabled", lambda *a, **k: True)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="synthetic", user_id="owner")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fixture", extra={}))
    adapter._send_with_retry = AsyncMock(return_value=SendResult(success=True, message_id="receipt"))
    runner = object.__new__(GatewayRunner)
    runner._pending_native_image_paths = {}
    runner.config = SimpleNamespace()
    return source, adapter, runner, "agent:main:telegram:dm:synthetic"


def event(source, identity, text):
    return MessageEvent(text=text, source=source, message_id=identity,
                        timestamp=datetime(2026, 1, 1), reply_to_message_id="reply-" + identity)


@pytest.mark.asyncio
@pytest.mark.parametrize("attachments", [False, True])
async def test_partial_batch_executes_and_transfers_only_fresh_members(world, tmp_path, attachments):
    source, adapter, runner, key = world
    old = event(source, "old", "obsolete instruction")
    fresh = event(source, "fresh", "current question")
    if attachments:
        for item in (old, fresh):
            path = tmp_path / (item.message_id + ".txt")
            path.write_text("synthetic attachment", encoding="utf-8")
            item.media_urls = [str(path)]
            item.media_types = ["text/plain"]
            item.media_text_inlined = [True]
    for item in (old, fresh):
        assert spool.record_durable_inbound_event(key, item)
    await adapter.send_final_ledgered(old, key, "previous answer", {}, reply_to=None)
    old_id = spool.durable_inbound_obligation_id(old)
    pending = {key: spool._deserialise_inbound_event(spool._serialise_inbound_event(old))}
    merge_pending_message_event(pending, key, fresh, merge_text=True)
    batch = pending[key]
    text = await runner._prepare_inbound_message_text(
        event=batch, source=source, history=[], session_key=key)
    assert text is not None
    assert [m["message_id"] for m in batch.original_inputs()] == [fresh.message_id]
    assert batch.reply_to_message_id == fresh.reply_to_message_id
    assert batch.text == fresh.text
    assert batch.media_urls == fresh.media_urls
    assert batch.media_text_inlined == fresh.media_text_inlined
    await adapter.send_final_ledgered(batch, key, "current answer", {}, reply_to=None)
    assert spool.recover_durable_inbound_events() == []
    assert dl.inbound_transfer_state(key, old_id) == "delivered"
    with raw_holder(storage_handle(dl._scope().profile_dir))._read_ctx() as conn:
        assert conn.execute("SELECT count(*) FROM delivery_obligations").fetchone()[0] == 2
    assert adapter._send_with_retry.await_count == 2


def test_repeated_pending_identity_is_not_appended(world):
    source, _, _, key = world
    original = event(source, "one", "same text")
    original_text = original.text
    assert spool.record_durable_inbound_event(key, original)
    duplicate = spool._deserialise_inbound_event(spool._serialise_inbound_event(original))
    pending = {key: original}
    merge_pending_message_event(pending, key, duplicate, merge_text=True)
    assert pending[key].text == original_text
    assert len(pending[key].original_inputs()) == 1
    fresh = event(source, "two", original.text)
    assert spool.record_durable_inbound_event(key, fresh)
    merge_pending_message_event(pending, key, fresh, merge_text=True)
    assert len(pending[key].original_inputs()) == 2

@pytest.mark.asyncio
async def test_durable_inbound_recording_failure_does_not_accept_the_event(world, monkeypatch):
    source, adapter, _runner, key = world
    incoming = event(source, 'unpersisted', 'must not enter the agent queue')
    handler = AsyncMock()
    adapter._message_handler = handler
    monkeypatch.setattr(adapter, '_drop_unresolved', lambda _event: False)
    monkeypatch.setattr('gateway.session_ingress_burst.burst_gate', AsyncMock(return_value=False))
    attempts = []

    def refuse_durable_record(session_key, candidate):
        attempts.append((session_key, candidate))
        return False

    monkeypatch.setattr(spool, 'record_durable_inbound_event', refuse_durable_record)
    await adapter.handle_message(incoming)

    assert attempts == [(key, incoming)]
    handler.assert_not_awaited()
    assert incoming._gateway_accepted is False
    assert adapter._session_tasks == {}


def _shared_crash_child(tmp_path, path):
    os.environ['HERMES_HOME'] = str(tmp_path)
    dl.ledger_enabled = lambda *a, **k: True
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='synthetic', user_id='owner')
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token='fixture', extra={}))

    async def send(chat_id, content, **kwargs):
        with (tmp_path / 'sent.txt').open('a', encoding='utf-8') as sent:
            sent.write(content + '\n')
        return SendResult(success=True, message_id='receipt')

    adapter._send_with_retry = send

    async def crash(**kwargs):
        os._exit(73)

    adapter.send_document = crash
    incoming = event(source, 'shared', 'question')
    key = 'agent:main:telegram:dm:synthetic'
    assert spool.record_durable_inbound_event(key, incoming)
    response = f'answer\nMEDIA:{tmp_path / "out.txt"}'

    async def run():
        if path == 'busy':
            adapter._message_handler = AsyncMock(return_value=response)
            await ingress.dispatch_shared_busy(adapter, incoming, key)
        else:
            authority = SimpleNamespace(pending_deliveries={'id': (adapter, incoming, key, response, tmp_path)}, native_waiters=set())
            ingress._execution_scope = AsyncMock(return_value=contextlib.nullcontext())
            await ingress.deliver_settled(authority, 'id')
    asyncio.run(run())


@pytest.mark.parametrize('path', ['busy', 'recovered'])
def test_shared_reply_recovers_attachment_after_process_exit(tmp_path, monkeypatch, path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    (tmp_path / 'out.txt').write_text('artifact', encoding='utf-8')
    run_crashing_child(tmp_path, _shared_crash_child, path)
    assert (tmp_path / 'sent.txt').read_text(encoding='utf-8') == 'answer\n'
    snapshot = restart(tmp_path, simulate_dead_owner=False)
    assert snapshot['pending'] == []
    assert snapshot['sent'] == []
    assert [item['file_path'] for item in snapshot['documents']] == [str(tmp_path / 'out.txt')]
    assert snapshot['rows'][0][1] == 'delivered'
    second = restart(tmp_path, simulate_dead_owner=False)
    assert second['documents'] == []
    assert second['sent'] == []


@pytest.mark.asyncio
@pytest.mark.parametrize('fails', [False, True])
async def test_shared_delivery_releases_typing_for_next_turn(world, fails):
    source, adapter, _, key = world
    incoming = event(source, 'typing', 'question')
    if fails:
        adapter._send_with_retry = AsyncMock(side_effect=RuntimeError('send failed'))
        with pytest.raises(RuntimeError, match='send failed'):
            await ingress.deliver_response(adapter, incoming, key, 'answer')
    else:
        assert await ingress.deliver_response(adapter, incoming, key, 'answer')
    stop = asyncio.Event()

    async def send_typing(chat_id, metadata=None):
        stop.set()

    adapter.send_typing = AsyncMock(side_effect=send_typing)
    await asyncio.wait_for(adapter._keep_typing(source.chat_id, stop_event=stop), timeout=2)
    adapter.send_typing.assert_awaited_once_with(source.chat_id, metadata=None)
