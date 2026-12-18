"""``pre_gateway_dispatch`` on relay deliveries runs at admission, before the commit, but never on the
relay socket reader: a hook may await ``adapter.send()``, whose ``outbound_result`` only that reader
delivers, or wait for another inbound message. A cancelled admission releases the media its
preparation copied unless the admission write already began (that write may still commit)."""
import asyncio
import json
import threading
from contextlib import asynccontextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from persistence_assembly import close_stores_under
from tests.fixtures.storage_holder import raw_holder

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")  # symbolic profile ids are relative homes


def _hook(callback):
    from hermes_cli.plugins import get_plugin_manager

    manager = get_plugin_manager()
    manager._discovered = True
    manager._hooks.setdefault("pre_gateway_dispatch", []).append(callback)


def _inbound(message_id, chat_id="relay-chat", **fields):
    return {"text": "hello", "message_id": message_id, **fields,
            "source": {"platform": "telegram", "chat_id": chat_id, "chat_type": "dm", "user_id": "relay-user"}}


@asynccontextmanager
async def _relay(tmp_path, monkeypatch, media=None, *, schedule=False):
    """A real relay adapter, transport and reader against a fixture connector that answers every
    outbound frame. Yields ``(adapter, ws, outgoing, authority, admissions)``: ``admissions`` are the
    tasks ``admit_producer`` ran in."""
    websockets = pytest.importorskip("websockets")
    import gateway.platforms.webhook_ingress as ingress
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.descriptor import CapabilityDescriptor
    from gateway.relay.media import RelayMediaClient
    from gateway.relay.ws_transport import WebSocketRelayTransport
    from gateway.run import GatewayRunner
    from gateway.session_authority import SessionAuthority, initialize_session_authority

    if not schedule:
        monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)  # rows stay queued
    outgoing, ready, admissions = [], asyncio.Queue(), []
    descriptor = CapabilityDescriptor(1, "telegram", "Fixture", 4096, False, True, False, "plain", "chars")
    admit = ingress.admit_producer

    async def observed(adapter, event):
        admissions.append(asyncio.current_task())
        return await admit(adapter, event)

    monkeypatch.setattr(ingress, "admit_producer", observed)

    async def connector(ws):
        await ws.recv()  # hello
        await ws.send(json.dumps({"type": "descriptor", "descriptor": json.loads(descriptor.to_json())}) + "\n")
        await ready.put(ws)
        async for line in ws:
            frame = json.loads(line)
            outgoing.append(frame)
            if frame["type"] == "outbound":
                await ws.send(json.dumps({"type": "outbound_result", "requestId": frame["requestId"],
                                          "result": {"success": True, "message_id": "sent"}}) + "\n")

    async with websockets.serve(connector, "127.0.0.1", 0) as relay:
        # A short outbound timeout bounds a send the reader cannot answer.
        transport = WebSocketRelayTransport(
            f"ws://127.0.0.1:{relay.sockets[0].getsockname()[1]}/relay", "telegram", "fixture-bot",
            gateway_id="fixture-gateway", upgrade_secret="fixture-secret", reconnect=True,
            reconnect_backoff_s=.05, outbound_timeout_s=3)
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
        authority = await initialize_session_authority(runner, profile_id="default", instance_id="relay-reader")
        adapter = RelayAdapter(PlatformConfig(enabled=True), descriptor, transport)
        if media is not None:
            adapter._media_client = RelayMediaClient(f"http://127.0.0.1:{media.server_port}", None, None)
        adapter.gateway_runner = runner
        runner.adapters[Platform.RELAY] = adapter
        runner._wire_adapter_handlers(adapter)
        try:
            assert await adapter.connect()
            yield adapter, await asyncio.wait_for(ready.get(), 5), outgoing, authority, admissions
        finally:
            await adapter.disconnect()
            close_stores_under(authority.persistence.scope.profile_dir)


@asynccontextmanager
async def _media_server():
    from tests.gateway.test_native_media_redelivery import _Media

    media = ThreadingHTTPServer(("127.0.0.1", 0), _Media)
    threading.Thread(target=media.serve_forever, daemon=True).start()
    try:
        yield media, f"http://127.0.0.1:{media.server_port}/photo.png"
    finally:
        media.shutdown()
        media.server_close()


def _acked(outgoing):
    return [frame["bufferId"] for frame in outgoing if frame.get("type") == "inbound_ack"]


@pytest.mark.asyncio
@pytest.mark.parametrize("during", ["preparation", "hook"])
async def test_relay_answers_a_question_opened_during_admission(tmp_path, monkeypatch, during):
    from approval import clarify_gateway as clarify
    from tests.waiting import async_wait_until

    async def hook(event, gateway, **_kwargs):
        key = gateway._session_key_for_source(event.source)
        clarify.register("relay-late", key, "Which?", ["a", "b"])

    if during == "hook":
        _hook(hook)
    else:
        from gateway import session_envelope
        prepare = session_envelope.prepare_native

        async def open_question(runner, event):
            if not clarify.get_pending("relay-late"):
                await hook(event, runner)
            return await prepare(runner, event)

        monkeypatch.setattr(session_envelope, "prepare_native", open_question)
    async with _relay(tmp_path, monkeypatch) as (_, ws, outgoing, authority, _tasks):
        event = _inbound("late-" + during, text="2")
        await ws.send(json.dumps({"type": "inbound", "event": event, "bufferId": "late"}) + "\n")
        await async_wait_until(lambda: _acked(outgoing), timeout=10, what="answer acknowledged")
        assert clarify.wait_for_response("relay-late", 0.01) == "b"
        assert not raw_holder(authority.persistence)._read_all("SELECT 1 FROM session_admissions")


@pytest.mark.asyncio
@pytest.mark.parametrize("with_hook", [False, True])
async def test_stop_fences_relay_input_in_preparation_and_waiting_in_the_lane(tmp_path, monkeypatch, with_hook):
    from gateway import session_envelope
    from tests.waiting import async_wait_until

    seen = []

    async def record(event, **_kwargs):
        seen.append(event.message_id)

    if with_hook:
        _hook(record)
    preparing, release = asyncio.Event(), asyncio.Event()
    prepare = session_envelope.prepare_native

    async def hold_first(runner, event):
        if event.message_id == "first":
            preparing.set()
            await release.wait()
        return await prepare(runner, event)

    monkeypatch.setattr(session_envelope, "prepare_native", hold_first)
    async with _relay(tmp_path, monkeypatch) as (_, ws, outgoing, authority, _tasks):
        async def send(mid, text):
            event = _inbound(mid, chat_id=f"stop-{with_hook}", text=text)
            await ws.send(json.dumps({"type": "inbound", "event": event, "bufferId": mid}) + "\n")

        await send("first", "old")
        await asyncio.wait_for(preparing.wait(), 10)
        await send("second", "also old")
        await send("stop", "/stop")
        try:
            await async_wait_until(lambda: authority._route_epochs, timeout=10, what="stop fenced chat")
        finally:
            release.set()
        await async_wait_until(lambda: {"first", "second"} <= set(_acked(outgoing)), timeout=10,
                               what="both stopped messages acknowledged")
        await send("first", "old")  # a lost ACK: redelivery must not revive the stopped input
        await send("third", "fresh")
        await async_wait_until(lambda: "third" in _acked(outgoing), timeout=10, what="fresh input admitted")
        rows = raw_holder(authority.persistence)._read_all("SELECT request_id FROM session_admissions")
        assert [row["request_id"] for row in rows] == ["third"]
        assert _acked(outgoing).count("first") == 2
        assert not {"first", "second"}.intersection(seen)


@pytest.mark.asyncio
async def test_relay_message_read_after_stop_survives_fence_during_prepare(tmp_path, monkeypatch):
    from gateway import session_envelope
    from gateway.run import GatewayRunner
    from tests.waiting import async_wait_until

    preparing, fenced = asyncio.Event(), asyncio.Event()
    stop, prepare = GatewayRunner._hm_stop_owner_turn, session_envelope.prepare_native

    async def hold_stop(self, key, **kwargs):
        await asyncio.wait_for(preparing.wait(), 10)
        await stop(self, key, **kwargs)
        fenced.set()

    async def hold_prepare(runner, event):
        preparing.set()
        await asyncio.wait_for(fenced.wait(), 10)
        return await prepare(runner, event)

    monkeypatch.setattr(GatewayRunner, "_hm_stop_owner_turn", hold_stop)
    monkeypatch.setattr(session_envelope, "prepare_native", hold_prepare)
    async with _relay(tmp_path, monkeypatch) as (_, ws, outgoing, authority, _tasks):
        for mid, text in (("command", "/stop"), ("after", "fresh")):
            event = _inbound(mid, chat_id="after-stop", text=text)
            await ws.send(json.dumps({"type": "inbound", "event": event, "bufferId": mid}) + "\n")
        await async_wait_until(lambda: "after" in _acked(outgoing), timeout=15, what="fresh input acknowledged")
        assert fenced.is_set() and authority._route_epochs
        rows = raw_holder(authority.persistence)._read_all("SELECT request_id, status FROM session_admissions")
        assert [(row["request_id"], row["status"]) for row in rows] == [("after", "queued")]


@pytest.mark.asyncio
@pytest.mark.parametrize("command, later", [("/stop", False), ("/new", False), ("/stop", True), ("/new", True), (None, False)])
async def test_relay_voice_read_order_during_busy_transcription(tmp_path, monkeypatch, command, later):
    """Both orders reach STT before the command fences. Only a later voice gets a new turn."""
    from gateway.relay.ws_transport import _event_from_wire
    from gateway.run_inbound_transcription import transcript_note
    from gateway.session_authority import admission_row
    from gateway.session_envelope import restore_native
    from tests.gateway.test_authority_busy_preempt_parity import _RunningAgent
    from tests.waiting import async_wait_until

    clip = tmp_path / 'question.ogg'
    clip.write_bytes(b'OggS')
    started, fenced = asyncio.Event(), asyncio.Event()
    calls = []
    async with _relay(tmp_path, monkeypatch) as (adapter, ws, outgoing, authority, _tasks):
        runner = authority.runner
        stop = runner._hm_stop_owner_turn
        access = runner._slash_access_reply

        async def hold_acceptance(*args):
            # The reader has seen the command but the gateway hasn't accepted it yet.
            await asyncio.wait_for(started.wait(), 10)
            return await access(*args)

        async def observe_stop(key, **kwargs):
            await stop(key, **kwargs)
            fenced.set()

        async def transcribe(path, *_):
            calls.append(path)
            started.set()
            if command:
                await asyncio.wait_for(fenced.wait(), 10)
            return 'payroll', transcript_note('payroll', path)

        async def localize(event):
            if event.media_urls:
                event.media_urls = [str(clip)]

        monkeypatch.setattr(adapter, '_localize_inbound_media', localize)
        monkeypatch.setattr(runner, '_slash_access_reply', hold_acceptance)
        monkeypatch.setattr(runner, '_hm_stop_owner_turn', observe_stop)
        monkeypatch.setattr(runner, '_read_user_config', lambda: {'approvals': {'destructive_slash_confirm': False}})
        monkeypatch.setattr(runner, '_effective_busy_input_mode', lambda source: 'steer')
        monkeypatch.setattr(runner, '_transcribe_one_clip', transcribe)
        monkeypatch.setattr(runner, '_should_echo_stt_transcripts', lambda: True)
        chat = f'voice-{command}-{later}'
        voice = _inbound('voice', chat, text='', message_type='voice', media_urls=['clip'],
                         media=[{'url': 'clip', 'mime': 'audio/ogg'}])
        key = runner._session_key_for_source(_event_from_wire(voice).source)
        runner._session_state(key).turn.agent = agent = _RunningAgent()
        frames = [voice]
        if command:
            frames.insert(0 if later else 1, _inbound('control', chat, text=command))
        for frame in frames:
            await ws.send(json.dumps({'type': 'inbound', 'event': frame, 'bufferId': frame['message_id']}) + '\n')
        await async_wait_until(lambda: 'voice' in _acked(outgoing), timeout=15)
        assert started.is_set() and (not command or fenced.is_set())
        assert len(agent.steers) == (0 if command else 1)
        rows = [row for sid in authority.sessions for row in authority.persistence.admissions.list(session_id=sid)]
        assert [(row.request_id, row.status) for row in rows] == ([('voice', 'queued')] if later else [])
        if later:
            restored = restore_native(admission_row(rows[0])['payload'], runner)
            text = await runner._prepare_inbound_message_text(event=restored, source=restored.source, history=[])
            assert 'payroll' in text and '[User sent audio:' in text
        assert len(calls) == 1
        assert sum('payroll' in str(frame) for frame in outgoing) == (1 if later or not command else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize('later', [False, True])
async def test_relay_interrupt_lookup_honors_reader_order(tmp_path, monkeypatch, later):
    from gateway.platforms.webhook_ingress import admit_producer
    from gateway.relay.ws_transport import _event_from_wire
    from gateway.session_authority import route_order
    from gateway.session_ingress_context import relay_callback
    from persistence import AuthorityRefusal
    from tests.gateway.test_authority_busy_preempt_parity import _RunningAgent

    async with _relay(tmp_path, monkeypatch) as (adapter, _, _, authority, _tasks):
        runner = authority.runner
        event = _event_from_wire(_inbound('interrupt', f'lookup-{later}'))
        key = runner._session_key_for_source(event.source)
        runner._session_state(key).turn.agent = agent = _RunningAgent()
        monkeypatch.setattr(runner, '_effective_busy_input_mode', lambda source: 'interrupt')
        monkeypatch.setattr(runner, '_effective_busy_text_mode', lambda source: 'interrupt')
        first, second = next(route_order), next(route_order)

        async def lookup(_key):
            await runner._hm_stop_owner_turn(key, arrival=first if later else second)
            return False

        monkeypatch.setattr(runner, '_session_has_compression_in_flight', lookup)
        with relay_callback(adapter._transport, event, arrival=second if later else first):
            if later:
                assert (await admit_producer(adapter, event)).status == 'queued'
            else:
                with pytest.raises(AuthorityRefusal) as exc:
                    await admit_producer(adapter, event)
                assert exc.value.reason == 'stale_generation'
        assert not agent.interrupts
        rows = [row for sid in authority.sessions for row in authority.persistence.admissions.list(session_id=sid)]
        assert [row.request_id for row in rows] == (['interrupt'] if later else [])


@pytest.mark.asyncio
async def test_rewritten_relay_stop_keeps_its_read_order(tmp_path, monkeypatch):
    from gateway.relay.ws_transport import _event_from_wire
    from gateway.session_ingress_context import relay_callback
    from gateway.session_authority import route_order

    async def rewrite(**_kwargs):
        return {"action": "rewrite", "text": "/stop"}

    _hook(rewrite)
    async with _relay(tmp_path, monkeypatch) as (adapter, _, _, authority, _tasks):
        event = _event_from_wire(_inbound("command", text="/stop now"))
        with relay_callback(adapter._transport, event):
            later = next(route_order)
            rewritten = await authority.runner._hm_pre_gateway_dispatch_hook(event, event.source)
            assert rewritten.text == "/stop"
            key = authority.runner._session_key_for_source(event.source)
            await authority.runner._hm_stop_owner_turn(key, arrival=getattr(rewritten, "_relay_arrival", None))
            authority.check_relay_arrival(key, later)


@pytest.mark.asyncio
@pytest.mark.parametrize('command', ['/stop', '/new'])
async def test_relay_stop_only_cancels_rows_read_before_it(tmp_path, monkeypatch, command):
    from gateway.relay.ws_transport import _event_from_wire
    from gateway.run import GatewayRunner
    from tests.waiting import async_wait_until

    stopped = asyncio.Event()
    stop = GatewayRunner._hm_stop_owner_turn

    async def hold_stop(self, key, **kwargs):
        await async_wait_until(lambda: "fresh" in _acked(outgoing), timeout=10, what="later input committed")
        await stop(self, key, **kwargs)
        stopped.set()

    monkeypatch.setattr(GatewayRunner, "_hm_stop_owner_turn", hold_stop)
    async with _relay(tmp_path, monkeypatch) as (_, ws, outgoing, authority, _tasks):
        monkeypatch.setattr(authority.runner, '_read_user_config', lambda: {'approvals': {'destructive_slash_confirm': False}})
        for mid, text in (("old", "first"), ("command", command), ("fresh", "next")):
            event = _inbound(mid, chat_id="queued-stop", text=text)
            await ws.send(json.dumps({"type": "inbound", "event": event, "bufferId": mid}) + "\n")
            if mid == "old":
                await async_wait_until(lambda: "old" in _acked(outgoing), timeout=10, what="existing session")
        await asyncio.wait_for(stopped.wait(), 15)
        await async_wait_until(lambda: any(f.get('action', {}).get('reply_to') == 'command' for f in outgoing),
                               timeout=15, what='command reply')
        key = authority.runner._session_key_for_source(_event_from_wire(event).source)
        rows = raw_holder(authority.persistence)._read_all(
            "SELECT request_id, target_session_id FROM session_admissions WHERE status = 'queued'")
        assert [(row['request_id'], row['target_session_id']) for row in rows] == [
            ('fresh', authority.runner.session_store.peek_session_id(key))]


@pytest.mark.asyncio
@pytest.mark.parametrize('busy', [False, True])
async def test_relay_reset_only_runs_later_input_in_fresh_session(tmp_path, monkeypatch, busy):
    from gateway.relay.ws_transport import _event_from_wire
    from gateway.run import _AGENT_PENDING_SENTINEL
    from tests.waiting import async_wait_until

    async with _relay(tmp_path, monkeypatch, schedule=True) as (_, ws, outgoing, authority, _tasks):
        runner = authority.runner
        monkeypatch.setattr(runner, '_read_user_config', lambda: {'approvals': {'destructive_slash_confirm': False}})
        command = _inbound('new', 'rotating-chat', text='/new')
        source = _event_from_wire(command).source
        key = runner._session_key_for_source(source)
        old = authority.register(source)
        if busy:
            runner._session_state(key).turn.agent = _AGENT_PENDING_SENTINEL
        executed = []
        attempted = asyncio.Event()
        gate = authority.sessions[old.session_id].claim_gate
        acquire = gate.acquire

        async def observe_claim():
            if gate.locked():
                attempted.set()
            return await acquire()

        async def execute(_authority, ref, row):
            executed.append((ref.session_id, row['request_id']))
            attempted.set()

        async def during_reset(*_args):
            event = _inbound('later', 'rotating-chat', text='Weather?')
            await ws.send(json.dumps({'type': 'inbound', 'event': event, 'bufferId': 'later'}) + '\n')
            await async_wait_until(lambda: 'later' in _acked(outgoing), timeout=10)
            # Give the real drain a chance to claim before allowing the route to rotate.
            await asyncio.wait_for(attempted.wait(), 10)

        monkeypatch.setattr(gate, 'acquire', observe_claim)
        monkeypatch.setattr('gateway.session_ingress.execute_admission', execute)
        monkeypatch.setattr(runner, '_cleanup_old_agent_for_reset', during_reset)
        await ws.send(json.dumps({'type': 'inbound', 'event': command, 'bufferId': 'new'}) + '\n')
        await async_wait_until(lambda: any(f.get('action', {}).get('reply_to') == 'new' for f in outgoing), timeout=15)
        await async_wait_until(lambda: executed and all(not s.task or s.task.done() for s in authority.sessions.values()), timeout=10)
        fresh = runner.session_store.peek_session_id(key)
        assert fresh != old.session_id and executed == [(fresh, 'later')]


@pytest.mark.asyncio
@pytest.mark.parametrize('command', ['/new', '/stop'])
async def test_relay_followup_cannot_steer_a_turn_being_stopped(tmp_path, monkeypatch, command):
    from gateway.relay.ws_transport import _event_from_wire
    from tests.gateway.test_authority_busy_preempt_parity import _RunningAgent
    from tests.waiting import async_wait_until

    async with _relay(tmp_path, monkeypatch, schedule=True) as (_, ws, outgoing, authority, _tasks):
        runner = authority.runner
        monkeypatch.setattr(runner, '_effective_busy_input_mode', lambda source: 'steer')
        chat = f'stopping-{command}'
        control = _inbound('end', chat, text=command)
        source = _event_from_wire(control).source
        key = runner._session_key_for_source(source)
        old = authority.register(source)
        runner._session_state(key).turn.agent = agent = _RunningAgent()
        executed = []
        stop = runner._hm_stop_owner_turn

        async def execute(_authority, ref, row):
            executed.append((ref.session_id, row['request_id'], runner._is_session_running(key)))

        async def hold_after_fence(*args, **kwargs):
            await stop(*args, **kwargs)
            later = _inbound('later', chat, text='Weather?')
            await ws.send(json.dumps({'type': 'inbound', 'event': later, 'bufferId': 'later'}) + '\n')
            await async_wait_until(lambda: 'later' in _acked(outgoing), timeout=10)

        monkeypatch.setattr('gateway.session_ingress.execute_admission', execute)
        monkeypatch.setattr(runner, '_hm_stop_owner_turn', hold_after_fence)
        await ws.send(json.dumps({'type': 'inbound', 'event': control, 'bufferId': 'end'}) + '\n')
        await async_wait_until(lambda: any(f.get('action', {}).get('reply_to') == 'end' for f in outgoing), timeout=15)
        assert 'later' in _acked(outgoing) and not agent.steers
        await async_wait_until(lambda: executed and all(not s.task or s.task.done() for s in authority.sessions.values()), timeout=10)
        current = runner.session_store.peek_session_id(key)
        assert (current != old.session_id) == (command == '/new')
        assert executed == [(current, 'later', False)]


@pytest.mark.asyncio
async def test_muted_relay_delivery_during_reset_stays_consumed_after_unmute(tmp_path, monkeypatch):
    from gateway import chat_mute
    from gateway.relay.ws_transport import _event_from_wire
    from tests.waiting import async_wait_until

    monkeypatch.setattr(chat_mute, 'get_process_hermes_home', lambda: tmp_path)
    async with _relay(tmp_path, monkeypatch) as (_, ws, outgoing, authority, _tasks):
        runner = authority.runner
        monkeypatch.setattr(runner, '_read_user_config', lambda: {'approvals': {'destructive_slash_confirm': False}})
        control = _inbound('new', 'muted-chat', text='/new')
        source = _event_from_wire(control).source
        authority.register(source)
        key = runner._voice_key_for_source(source)

        async def send(event):
            await ws.send(json.dumps({'type': 'inbound', 'event': event, 'bufferId': event['message_id']}) + '\n')

        muted = _inbound('muted', 'muted-chat')

        async def during_reset(*_args):
            await send(muted)
            await async_wait_until(lambda: 'muted' in _acked(outgoing), timeout=10)

        monkeypatch.setattr(runner, '_cleanup_old_agent_for_reset', during_reset)
        chat_mute.set_chat_mute(key)
        await send(control)
        await async_wait_until(lambda: any(f.get('action', {}).get('reply_to') == 'new' for f in outgoing), timeout=15)
        assert chat_mute.clear_chat_mute(key)
        await send(muted)  # lost ACK; same provider message, new receive time
        await send(_inbound('fresh', 'muted-chat'))
        await async_wait_until(lambda: 'fresh' in _acked(outgoing), timeout=10)
        assert _acked(outgoing).count('muted') == 2
        rows = raw_holder(authority.persistence)._read_all('SELECT request_id FROM session_admissions')
        assert [row['request_id'] for row in rows] == ['fresh']


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['_cleanup_old_agent_for_reset', '_fire_session_reset_hooks'])
async def test_first_relay_reset_keeps_message_admitted_during_hooks(tmp_path, monkeypatch, phase):
    from gateway.relay.ws_transport import _event_from_wire
    from tests.waiting import async_wait_until

    async with _relay(tmp_path, monkeypatch) as (_, ws, outgoing, authority, _tasks):
        runner = authority.runner
        monkeypatch.setattr(runner, '_read_user_config', lambda: {'approvals': {'destructive_slash_confirm': False}})

        async def during_reset(*_args):
            event = _inbound('later', 'new-chat', text='Weather?')
            await ws.send(json.dumps({'type': 'inbound', 'event': event, 'bufferId': 'later'}) + '\n')
            await async_wait_until(lambda: 'later' in _acked(outgoing), timeout=10)

        monkeypatch.setattr(runner, phase, during_reset)
        command = _inbound('new', 'new-chat', text='/new')
        await ws.send(json.dumps({'type': 'inbound', 'event': command, 'bufferId': 'new'}) + '\n')
        await async_wait_until(lambda: any(f.get('action', {}).get('reply_to') == 'new' for f in outgoing), timeout=15)
        key = runner._session_key_for_source(_event_from_wire(command).source)
        rows = authority.persistence.admissions.list(session_id=runner.session_store.peek_session_id(key))
        assert [(row.request_id, row.status) for row in rows] == [('later', 'queued')]


@pytest.mark.asyncio
async def test_passthrough_read_before_stop_but_decoded_after_is_fenced(tmp_path, monkeypatch):
    from gateway.relay.ws_transport import WebSocketRelayTransport, _event_from_wire
    from gateway.session_ingress_context import relay_passthrough_event

    async with _relay(tmp_path, monkeypatch) as (adapter, _, _, authority, _tasks):
        transport = adapter._transport
        assert isinstance(transport, WebSocketRelayTransport)
        read, decode = asyncio.Event(), asyncio.Event()
        wire = _inbound("delayed")

        async def delayed(forward, _buffer_id):
            read.set()
            await decode.wait()
            event = _event_from_wire(wire)
            with relay_passthrough_event(transport, forward, event):
                task = await adapter._on_inbound(event)
                assert task is not None
                await task

        transport.set_passthrough_handler(delayed)
        handling = asyncio.create_task(transport._on_passthrough_forward({"forward": {}}))
        await asyncio.wait_for(read.wait(), 5)
        authority.fence_route(authority.runner._session_key_for_source(_event_from_wire(wire).source))
        decode.set()
        await asyncio.wait_for(handling, 10)
        assert not raw_holder(authority.persistence)._read_all("SELECT 1 FROM session_admissions")


@pytest.mark.asyncio
async def test_a_hook_that_sends_a_reply_gets_its_outbound_result_and_the_ack_follows_the_commit(
        tmp_path, monkeypatch):
    from tests.waiting import async_wait_until

    sent = []

    async def hook(event, gateway, **_kwargs):
        sent.append(await gateway.adapters[Platform.RELAY].send(event.source.chat_id, "one moment"))

    _hook(hook)
    async with _relay(tmp_path, monkeypatch) as (_adapter, ws, outgoing, authority, _admissions):
        await ws.send(json.dumps({"type": "inbound", "event": _inbound("r1"), "bufferId": "buf-1"}) + "\n")
        await async_wait_until(lambda: _acked(outgoing), timeout=20, what="buf-1 acknowledged")
        rows = raw_holder(authority.persistence)._read_all("SELECT request_id FROM session_admissions")
    assert [result.success for result in sent] == [True], "the hook's send never got its outbound_result"
    assert [row["request_id"] for row in rows] == ["r1"]
    kinds = [frame["type"] for frame in outgoing]
    assert kinds.index("outbound") < kinds.index("inbound_ack")


@pytest.mark.asyncio
async def test_a_hook_waiting_for_another_chat_does_not_block_it_and_one_chat_still_admits_in_order(
        tmp_path, monkeypatch):
    """The hook for chat A's first message waits for chat B's message: B's hook runs meanwhile, A's
    second message waits for A's first, and A's rows commit in arrival order."""
    from tests.waiting import async_wait_until

    fired, b_arrived = [], asyncio.Event()

    async def hook(event, **_kwargs):
        fired.append(event.message_id)
        if event.message_id == "a1":
            await b_arrived.wait()
        if event.message_id == "b1":
            b_arrived.set()

    async def deliver(buffer_id, message_id, chat_id):
        event = _inbound(message_id, chat_id)
        await ws.send(json.dumps({"type": "inbound", "event": event, "bufferId": buffer_id}) + "\n")

    _hook(hook)
    async with _relay(tmp_path, monkeypatch) as (adapter, ws, outgoing, authority, _admissions):
        assert getattr(adapter, "_admission_lanes", None) == {}  # declared adapter state, not added lazily
        await deliver("buf-1", "a1", "chat-a")
        await deliver("buf-2", "a2", "chat-a")
        # B is sent once A's first hook waits for it: sent together, B's lane may reach the hook first.
        await async_wait_until(lambda: fired, timeout=20, what="chat A's first hook")
        assert fired == ["a1"]
        await deliver("buf-3", "b1", "chat-b")
        await async_wait_until(lambda: len(_acked(outgoing)) == 3, timeout=20, what="all three acknowledged")
        rows = raw_holder(authority.persistence)._read_all("SELECT request_id FROM session_admissions ORDER BY rowid")
        assert adapter._admission_lanes == {}  # each chat's lane is dropped once its last admission is done
    assert fired == ["a1", "b1", "a2"]
    assert [row["request_id"] for row in rows if row["request_id"].startswith("a")] == ["a1", "a2"]


@pytest.mark.asyncio
async def test_an_admission_cancelled_while_the_hook_waits_releases_its_prepared_media(tmp_path, monkeypatch):
    """A relay disconnect or shutdown cancels the admission while the hook waits: no admission owns
    the copy preparing it made, so it is released, and the cancellation still propagates."""
    from gateway.session_ingress_media import _media_root
    from tests.waiting import async_wait_until

    entered = asyncio.Event()

    async def hook(**_kwargs):
        entered.set()
        await asyncio.Event().wait()  # never answers

    _hook(hook)
    async with _media_server() as (media, url), _relay(tmp_path, monkeypatch, media) as (
            _adapter, ws, outgoing, authority, admissions):
        event = _inbound("r1", message_type="photo", media_urls=[url], media=[{"url": url, "mime": "image/png"}])
        await ws.send(json.dumps({"type": "inbound", "event": event, "bufferId": "buf-1"}) + "\n")
        await asyncio.wait_for(entered.wait(), 20)
        copied = sorted(_media_root().rglob("*.png"))
        [admission] = admissions
        admission.cancel()
        await asyncio.wait([admission])
        await async_wait_until(lambda: not list(_media_root().rglob("*.png")), timeout=10,
                               what="the prepared copy released")
        rows = raw_holder(authority.persistence)._read_all("SELECT 1 FROM session_admissions")
    assert copied and admission.cancelled()
    assert (rows, _acked(outgoing)) == ([], [])


@pytest.mark.asyncio
async def test_an_admission_cancelled_after_its_write_began_keeps_the_media_the_write_commits(
        tmp_path, monkeypatch):
    """Cancelled once the shielded admission write is running, the write still commits: the bytes it
    commits stay on disk."""
    from gateway.session_authority import SessionAuthority
    from tests.waiting import async_wait_until

    writing, proceed = threading.Event(), threading.Event()
    write = SessionAuthority._admit_native_write

    def held_write(self, **kwargs):
        writing.set()
        proceed.wait(20)
        return write(self, **kwargs)

    monkeypatch.setattr(SessionAuthority, "_admit_native_write", held_write)
    _hook(lambda **_kwargs: None)
    async with _media_server() as (media, url), _relay(tmp_path, monkeypatch, media) as (
            _adapter, ws, outgoing, authority, admissions):
        event = _inbound("r1", message_type="photo", media_urls=[url], media=[{"url": url, "mime": "image/png"}])
        await ws.send(json.dumps({"type": "inbound", "event": event, "bufferId": "buf-1"}) + "\n")
        assert await asyncio.to_thread(writing.wait, 20), "the admission write never began"
        [admission] = admissions
        admission.cancel()
        await asyncio.wait([admission])
        proceed.set()
        rows = await async_wait_until(
            lambda: raw_holder(authority.persistence)._read_all("SELECT payload_json FROM session_admissions"), timeout=20,
            what="the shielded write committed")
    [reference] = json.loads(rows[0]["payload_json"])["native_text_v1"]["media"]
    assert admission.cancelled() and _acked(outgoing) == []
    assert Path(reference["path"]).is_file(), "a cancellation deleted media its admission committed"
