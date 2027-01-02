"""Recover native batch input after a process exits during its first stream send."""
import asyncio
import json
import os
from pathlib import Path

import pytest

from gateway import delivery_ledger as dl, shutdown_flush as spool
from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig, StreamingConfig
from gateway.display_config import resolve_display_setting
from gateway.durable_transfer import resolve_durable_inbound_provenance
from gateway.platforms.base import merge_pending_message_event
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_envelope import restore_native, snapshot_native
from gateway.session_ingress_context import native_callback, register_transport_home
from gateway.turn_context import TurnContext
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.gateway.durable_crash import run_crashing_child
from tests.gateway.test_durable_batch_transfer import inputs

pytest_plugins = ("tests.gateway.test_durable_batch_transfer",)


def _streaming():
    return StreamingConfig(enabled=True, transport="edit", edit_interval=0.0,
                           buffer_threshold=1, cursor="")


def _native_runner(tmp_path):
    platform_config = PlatformConfig(
        enabled=True, token="fixture", home_channel=HomeChannel(Platform.TELEGRAM, "42", "test"),
    )
    runner = GatewayRunner(GatewayConfig(
        sessions_dir=tmp_path / "sessions", streaming=_streaming(),
        platforms={Platform.TELEGRAM: platform_config},
    ))
    adapter = TelegramAdapter(platform_config)
    runner.adapters = {Platform.TELEGRAM: adapter}
    source = adapter.build_source(chat_id="42", user_id="42", chat_type="dm")
    key = runner.session_store._generate_session_key(source)
    return runner, adapter, source, key


def _crash_first_send(tmp_path, proxy):
    async def run():
        os.environ["TELEGRAM_ALLOWED_USERS"] = "42"
        runner, adapter, source, key = _native_runner(tmp_path)
        await initialize_session_authority(runner, profile_id="default", instance_id="stream-crash")
        register_transport_home(runner, None, tmp_path)
        _, batch = inputs(source, key, count=3)

        async def send(chat_id, content, **_):
            assert chat_id == source.chat_id
            (tmp_path / "transport.txt").write_text(content, encoding="utf-8")
            os._exit(73)

        async def turn(*, inbound_event, session_id, **_):
            event = inbound_event
            assert event is not batch
            assert event._restored_native_input
            if proxy:
                consumer = runner._proxy_stream_consumer(event.source, None, None, lambda: True, event)
                delta = consumer.on_delta
            else:
                ctx = TurnContext(source=event.source, session_key=key, inbound_event=event,
                                  session_id=session_id,
                                  user_config={}, resolve_display_setting=resolve_display_setting)
                consumer, delta, _, _ = TurnRunner(runner, ctx)._setup_stream_consumer("telegram")
            delta("partial answer")
            consumer.finish()
            await consumer.run()

        adapter.send = send
        runner._run_agent = turn
        with native_callback(runner, batch, tmp_path):
            await runner._handle_message(batch)

    asyncio.run(run())


@pytest.mark.parametrize("proxy", [False, True], ids=["local", "proxy"])
@pytest.mark.asyncio
async def test_crash_after_first_native_batch_stream_send_is_not_replayed(tmp_path, monkeypatch, proxy):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    run_crashing_child(tmp_path, _crash_first_send, proxy)
    assert (tmp_path / "transport.txt").read_text(encoding="utf-8") == "partial answer"
    restarted, _, source, key = _native_runner(tmp_path)
    try:
        assert restarted.session_store.lookup_by_session_key(key).active_turn_token
        assert await restarted._recover_unclean_sessions() == (0, 0)
        recovered = restarted.session_store.lookup_by_session_key(key)
        assert recovered.active_turn_token is None
        assert not recovered.resume_pending
        assert restarted._restore_durable_inbound_queue() == 0
        assert dl.sweep_recoverable() == []
        quarantined = sorted(spool._get_inbound_dir().glob("indeterminate-inbound-*.json"))
        assert [json.loads(path.read_text(encoding="utf-8"))["data"]["message_id"]
                for path in quarantined] == ["member-0", "member-1", "member-2"]
        # A fresh same-text input is still admitted.
        fresh = MessageEvent(text="same fresh question", source=source, message_id="fresh")
        assert spool.record_durable_inbound_event(key, fresh)
        assert restarted._restore_durable_inbound_queue() == 1
        assert [event.message_id for event in restarted._startup_restore_queue] == ["fresh"]
    finally:
        restarted.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_native_batch_members_reuse_verified_media(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "42")
    runner, adapter, source, key = _native_runner(tmp_path)
    try:
        local = tmp_path / "attachment.pdf"
        local.write_bytes(b"original file contents")
        first = MessageEvent(text="see these files", source=source, message_id="1")
        assert spool.record_durable_inbound_event(key, first)
        first_id = spool.durable_inbound_obligation_id(first)
        await adapter._record_delivery_obligation(first, key, "already handled", adapter, False)
        second = MessageEvent(text="files", source=source, message_id="2", message_type=MessageType.DOCUMENT,
                              media_urls=["https://example.invalid/file", str(local)],
                              media_types=["image/png", "application/pdf"], media_text_inlined=[False])
        assert spool.record_durable_inbound_event(key, second)
        pending = {key: first}
        merge_pending_message_event(pending, key, second)
        pending[key].input_members[0] = {"inbound_id": first_id}
        payload = snapshot_native(runner, pending[key])
        local.write_bytes(b"different contents")
        restored = restore_native(json.loads(json.dumps(payload)), runner)
        assert restored.original_inputs()[0]["inbound_id"] == first_id
        members, _, rebuilt = resolve_durable_inbound_provenance(restored, key, source)
        assert rebuilt
        member, = members
        assert member["inbound_id"] == spool.durable_inbound_obligation_id(second)
        assert member["media_urls"] == restored.media_urls
        assert member["media_types"] == ["application/pdf"]
        assert member["media_text_inlined"] == [None]
        assert Path(member["media_urls"][0]).read_bytes() == b"original file contents"
    finally:
        runner.session_store.close_all_db_handles()


def consumer_for(adapter, batch, sent):
    async def send(chat_id, content, **_):
        sent.append(content)
        pytest.fail("the transport should not be called")

    adapter.send = send
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(streaming=_streaming())
    runner.adapters = {batch.source.platform: adapter}
    return runner._proxy_stream_consumer(batch.source, None, None, lambda: True, batch)


@pytest.mark.asyncio
async def test_no_stream_effect_stays_replayable(world):
    adapter, source, key = world
    events, batch = inputs(source, key)
    sent = []
    consumer = consumer_for(adapter, batch, sent)
    consumer.finish()  # nothing streamed: the gateway's own final send owns delivery
    await consumer.run()
    assert not sent
    assert len(spool.recover_durable_inbound_events()) == len(events)


@pytest.mark.asyncio
async def test_marked_spool_is_retired_by_obligation_write(world):
    adapter, source, key = world
    events, batch = inputs(source, key)
    assert spool.mark_durable_inbound_output_started(batch) == len(events)
    assert spool.mark_durable_inbound_output_started(batch) == 0  # idempotent
    await adapter._record_delivery_obligation(batch, key, "answer", adapter, False)
    assert not list(spool._get_inbound_dir().glob("*inbound-*.json"))
    assert spool.recover_durable_inbound_events() == []


@pytest.mark.asyncio
async def test_failed_output_mark_does_not_expose_unowned_stream(world, monkeypatch):
    adapter, source, key = world
    events, batch = inputs(source, key)
    sent = []
    consumer = consumer_for(adapter, batch, sent)

    def fail(*args, **kwargs):
        raise OSError("cannot write output marker")

    monkeypatch.setattr(spool, "_write_payload", fail)
    consumer.on_delta("uncommitted preview")
    consumer.finish()
    await consumer.run()
    assert not sent
    assert not consumer.already_sent
    assert len(spool.recover_durable_inbound_events()) == len(events)
