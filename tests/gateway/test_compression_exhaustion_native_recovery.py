"""Paused native FIFO and adapter queues survive failed recovery (#110835)."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.platforms.event import MessageEvent
from gateway.session_contract import SessionRef
from gateway.session_results import execution_result
from hermes_constants import get_hermes_home
from tests.gateway import test_native_fifo_context_exhaustion as fifo

native_fifo = fifo.native


async def paused(native, monkeypatch):
    get_hermes_home().joinpath("config.yaml").write_text("compression: {exhaustion_action: pause}")
    admitted = [await fifo._admit(native, text) for text in ("A", "B", "C")]
    executed = []

    async def turn(event, source, key, generation):
        executed.append(event.text)
        result = {"failed": True, "compression_exhausted": True} if event.text == "A" else {"final_response": "ok"}
        execution_result.get()["result"] = result
        entry = native.runner.session_store.lookup_by_session_key(key)
        reply, _ = await native.runner._hmwa_compression_exhaustion_reset(result, "ok", entry, key, source, event)
        return reply

    monkeypatch.setattr(native.runner, "_handle_message_with_agent", turn)
    await native.authority._drain(admitted[0][1].ref)
    return admitted, executed


@pytest.mark.asyncio
async def test_failed_first_selected_reset_parks_native_fifo_and_adapter(native_fifo, monkeypatch):
    from gateway.session_compression_pause import is_paused

    native = native_fifo
    runner, authority = native.runner, native.authority
    store = runner.session_store
    get_hermes_home().joinpath("config.yaml").write_text("compression: {exhaustion_action: reset}")
    admitted = [await fifo._admit(native, text) for text in ("A", "B", "C")]
    old = admitted[0][1].ref
    key = runner._session_key_for_source(native.source)
    entry = store.lookup_by_session_key(key)
    assert entry is not None and store.set_manual_fallback(entry, old.session_id, True)
    held = MessageEvent(text="accepted follow-up", source=native.source, message_id="held")
    # Removing a synthetic goal head can leave a real message only in overflow.
    runner._session_state(key).conversation.queued_events.append(held)
    result = {"failed": True, "compression_exhausted": True}
    assert await runner._run_agent_drain_pending(result, native.adapter, native.source, key) == (None, None)
    assert native.adapter._pending_messages[key] is held
    executed = []

    async def turn(event, source, key, generation):
        executed.append(event.text)
        result = {"failed": True, "compression_exhausted": True} if event.text == "A" else {"final_response": "ok"}
        captured = execution_result.get()
        assert captured is not None
        captured["result"] = result
        reply, _ = await runner._hmwa_compression_exhaustion_reset(
            result, "ok", store.lookup_by_session_key(key), key, source, event)
        return reply

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    with monkeypatch.context() as down:
        down.setattr(type(store._routing_persistence.routing), "replace_routing_entries",
                    Mock(side_effect=OSError("primary unavailable")))
        await authority._drain(old)
        await authority._drain(old)
        assert executed == ["A"] and is_paused(store.lookup_by_session_key(key))
        assert native.adapter._pending_messages[key] is held
        rows = authority.persistence.admissions.list(session_id=old.session_id)
        assert [(r.request_id, r.status) for r in rows] == [("B", "queued"), ("C", "queued")]
    monkeypatch.setattr(native.adapter, "_start_session_processing", Mock())
    await runner._handle_reset_command(MessageEvent(text="/new", source=native.source))
    fresh = store.lookup_by_session_key(key)
    assert fresh is not None and fresh.session_id != old.session_id
    assert not is_paused(fresh) and "manual_fallback_index" not in fresh.metadata
    await authority._drain(SessionRef(authority.profile_id, fresh.session_id))
    assert executed == ["A", "B", "C"]


@pytest.mark.asyncio
async def test_paused_fifo_does_not_claim_followers(native_fifo, monkeypatch):
    native = native_fifo
    admitted, executed = await paused(native, monkeypatch)
    assert executed == ["A"]
    rows = native.authority.persistence.admissions.list(session_id=admitted[0][1].ref.session_id)
    assert [(r.request_id, r.status) for r in rows] == [("B", "queued"), ("C", "queued")]
    await native.authority._drain(admitted[0][1].ref)  # a later wake cannot consume them either
    assert executed == ["A"]


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["new", "reset-policy", "restart"])
async def test_successful_recovery_rehomes_fifo_in_order(native_fifo, monkeypatch, recovery):
    native = native_fifo
    admitted, executed = await paused(native, monkeypatch)
    assert executed == ["A"]
    key = native.runner._session_key_for_source(native.source)
    if recovery == "restart":
        from gateway.run_runtime import recover_profile_native_sessions
        from gateway.session_authority import initialize_session_authority

        previous = native.runner
        previous.session_store.close_all_db_handles()
        boot = native.runner = type(previous)(previous.config)
        boot.adapters = previous.adapters
        native.authority = await initialize_session_authority(
            boot, profile_id=str(get_hermes_home()), instance_id="cold")
        boot._wire_adapter_handlers(native.adapter)
        boot._handle_message_with_agent = previous._handle_message_with_agent
        sid = admitted[0][1].ref.session_id
        assert (await recover_profile_native_sessions(boot, native.authority))[sid] == "ready"
        await native.authority._drain(SessionRef(native.authority.profile_id, sid))
        assert executed == ["A"]
    if recovery in ("new", "restart"):
        await native.runner._handle_reset_command(MessageEvent(text="/new", source=native.source))
    else:
        get_hermes_home().joinpath("config.yaml").write_text("compression: {exhaustion_action: reset}")
        # Enter the real inbound gate, but stop before D is admitted/waits on the parked scheduler.
        native.runner._hm_authority_admission = AsyncMock(return_value=(True, "accepted"))
        await native.runner._handle_message(MessageEvent(text="D", source=native.source))
        del native.runner._hm_authority_admission
    entry = native.runner.session_store.lookup_by_session_key(key)
    assert entry.session_id != admitted[0][1].ref.session_id
    _, d = await fifo._admit(native, "D")
    await native.authority._drain(SessionRef(native.authority.profile_id, entry.session_id))
    assert executed == ["A", "B", "C", "D"]
    rows = native.authority.persistence.admissions.list(session_id=entry.session_id, pending_only=False)
    assert [r.admission_id for r in rows] == [admitted[1][1].admission_id, admitted[2][1].admission_id, d.admission_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/new", "/retry", "/compress --preview", "/resume missing"])
async def test_failed_or_refused_commands_keep_fifo_and_adapter_input(native_fifo, monkeypatch, command):
    native = native_fifo
    admitted, executed = await paused(native, monkeypatch)
    assert executed == ["A"]
    runner, adapter = native.runner, native.adapter
    key = runner._session_key_for_source(native.source)
    held = MessageEvent(text="accepted follow-up", source=native.source, message_id="held")
    adapter._pending_messages[key] = held
    routing = runner.session_store._routing_persistence.routing
    monkeypatch.setattr(type(routing), "replace_routing_entries", Mock(side_effect=OSError("primary unavailable")))
    event = MessageEvent(text=command, source=native.source)
    await runner._handle_message(event)
    assert adapter._pending_messages[key] is held
    assert runner.session_store.peek_session_id(key) == admitted[0][1].ref.session_id
    rows = native.authority.persistence.admissions.list(session_id=admitted[0][1].ref.session_id)
    assert [(r.request_id, r.status) for r in rows] == [("B", "queued"), ("C", "queued")]
    assert not getattr(event, "_interrupt_accepted", False)


@pytest.mark.asyncio
async def test_adapter_command_settlement_keeps_paused_pending(native_fifo, monkeypatch):
    native = native_fifo
    _admitted, executed = await paused(native, monkeypatch)
    assert executed == ["A"]
    adapter, runner = native.adapter, native.runner
    key = runner._session_key_for_source(native.source)
    held = MessageEvent(text="follow-up", source=native.source)
    adapter._pending_messages[key] = held
    adapter._active_sessions[key] = guard = asyncio.Event()
    monkeypatch.setattr(adapter, "_start_session_processing", Mock())
    await adapter._drain_pending_after_session_command(key, guard)
    adapter._start_session_processing.assert_not_called()
    assert adapter._pending_messages[key] is held
    assert key not in adapter._active_sessions


@pytest.mark.asyncio
async def test_retry_refuses_before_read_or_rewrite(native_fifo, monkeypatch):
    native = native_fifo
    entry = native.runner.session_store.get_or_create_session(native.source)
    native.runner.session_store.set_session_metadata(entry.session_key, "compression_paused", True)
    monkeypatch.setattr(native.runner.session_store, "load_transcript", Mock(side_effect=AssertionError("read")))
    reply = await native.runner._handle_retry_command(MessageEvent(text="/retry", source=native.source))
    assert "/compress" in reply


@pytest.mark.asyncio
async def test_committed_compaction_route_failure_tells_truth(native_fifo, monkeypatch):
    from agent.compaction.modes.manual import parse_compress_args
    native = native_fifo
    runner = native.runner
    entry = runner.session_store.get_or_create_session(native.source)
    runner.session_store.set_session_metadata(entry.session_key, "compression_paused", True)
    agent = SimpleNamespace(session_id=entry.session_id, context_compressor=SimpleNamespace(),
                            _last_compaction_in_place=True)
    monkeypatch.setattr(runner, "_resolve_session_agent_runtime", lambda **k: ("fixture", {"api_key": "fixture"}))
    monkeypatch.setattr(runner, "_build_manual_compression_agent", AsyncMock(return_value=agent))
    monkeypatch.setattr(runner, "_cleanup_agent_resources_off_loop", AsyncMock())
    monkeypatch.setattr(runner, "_persist_manual_compression", AsyncMock(side_effect=OSError("route")))
    monkeypatch.setattr("agent.compaction.modes.manual.compress_now", lambda *a, **k:
                        SimpleNamespace(status="compressed", committed=True, after_messages=[],
                                        summary={"headline": "Compressed", "token_line": "smaller", "note": None}))
    reply = await runner._run_manual_compression(native.source, entry, [], parse_compress_args(""))
    assert "committed" in reply.lower() and "/new" in reply and "unchanged" not in reply.lower()
    assert entry.metadata["compression_paused"] is True


@pytest.mark.asyncio
async def test_pause_notice_never_drives_goal_but_finalizes_loop(native_fifo, monkeypatch):
    native = native_fifo
    runner = native.runner
    entry = runner.session_store.get_or_create_session(native.source)
    runner.session_store.set_session_metadata(entry.session_key, "compression_paused", True)
    goal, loop = AsyncMock(), AsyncMock()
    monkeypatch.setattr(runner, "_post_turn_goal_continuation", goal)
    monkeypatch.setattr(runner, "_post_turn_loop_completion", loop)
    await runner._run_post_turn_hooks(agent_result="Paused: /compress", source=native.source, is_internal=False)
    goal.assert_not_called()
    assert loop.await_args.kwargs["final_response"] == ""


@pytest.mark.asyncio
async def test_exhausted_pause_does_not_promote_adapter_overflow(native_fifo, monkeypatch):
    native = native_fifo
    get_hermes_home().joinpath("config.yaml").write_text("compression: {exhaustion_action: pause}")
    native.runner._run_generations = {}
    event = MessageEvent(text="accepted overflow", source=native.source)
    key = native.runner._session_key_for_source(native.source)
    native.runner._session_state(key).conversation.queued_events.append(event)
    result = {"compression_exhausted": True, "failed": True}
    pending, text = await native.runner._run_agent_drain_pending(
        result, native.adapter, native.source, native.runner._session_key_for_source(native.source))
    assert (pending, text) == (None, None)
    assert native.runner._overflow_queue(key) == [event]


@pytest.mark.asyncio
async def test_paused_result_keeps_literal_steer_ahead_of_accepted_input(native_fifo):
    native = native_fifo
    get_hermes_home().joinpath("config.yaml").write_text("compression: {exhaustion_action: pause}")
    key = native.runner._session_key_for_source(native.source)
    slot, tail = [MessageEvent(text=text, source=native.source) for text in ("slot", "tail")]
    native.adapter._pending_messages[key] = slot
    native.runner._session_state(key).conversation.queued_events.append(tail)
    result = {"compression_exhausted": True, "failed": True, "pending_steer": "/new"}
    assert await native.runner._run_agent_drain_pending(result, native.adapter, native.source, key) == (None, None)
    head = native.adapter._pending_messages[key]
    assert head.text == "/new" and not head.allow_gateway_control
    assert native.runner._overflow_queue(key) == [slot, tail]


@pytest.mark.asyncio
async def test_paused_recovery_releases_orphaned_overflow(native_fifo, monkeypatch):
    native = native_fifo
    await paused(native, monkeypatch)
    key = native.runner._session_key_for_source(native.source)
    first, second = [MessageEvent(text=text, source=native.source) for text in ("first", "second")]
    native.runner._session_state(key).conversation.queued_events.extend([first, second])
    start = Mock()
    monkeypatch.setattr(native.adapter, "_start_session_processing", start)
    await native.runner._handle_reset_command(MessageEvent(text="/new", source=native.source))
    start.assert_called_once_with(first, key)
    assert native.adapter._pending_messages[key] is second
    assert not native.runner._overflow_queue(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [False, True])
async def test_resume_only_authorized_different_target_rehomes(native_fifo, monkeypatch, allowed):
    from tests.fixtures.storage_seed import seed_session, seed_messages
    native = native_fifo
    admitted, executed = await paused(native, monkeypatch)
    runner, db = native.runner, native.authority.persistence
    old = admitted[0][1].ref.session_id
    target = "authorized-recovery-target"
    seed_session(db, target, native.source.platform.value, user_id=native.source.user_id if allowed else "stranger",
                 chat_id=native.source.chat_id, chat_type="dm", thread_id=native.source.thread_id)
    seed_messages(db, target, {"role": "user", "content": "earlier"})
    reply = await runner._handle_resume_command(MessageEvent(text="/resume " + target, source=native.source))
    entry = runner.session_store.lookup_by_session_key(native.runner._session_key_for_source(native.source))
    if allowed:
        assert "Resumed" in reply
        assert entry.session_id == target and not entry.metadata.get("compression_paused")
        assert [r.request_id for r in db.admissions.list(session_id=target)] == ["B", "C"]
        await native.authority._drain(SessionRef(native.authority.profile_id, target))
        assert executed == ["A", "B", "C"]
    else:
        assert entry.session_id == old and entry.metadata["compression_paused"] is True
        assert [r.request_id for r in db.admissions.list(session_id=old, pending_only=True)] == ["B", "C"]
        assert executed == ["A"]


@pytest.mark.asyncio
@pytest.mark.parametrize("committed,fail_clear", [(False, False), (True, False), (True, True)])
async def test_compress_releases_only_after_transcript_and_route_commit(native_fifo, monkeypatch, committed, fail_clear):
    from unittest.mock import MagicMock
    from tests.fixtures.storage_seed import seed_messages
    from agent.compaction.modes.manual import CompressResult, CompressRequest
    from persistence.conversation.messages import NewMessage
    native = native_fifo
    admitted, executed = await paused(native, monkeypatch)
    runner, db = native.runner, native.authority.persistence
    entry = runner.session_store.lookup_by_session_key(native.runner._session_key_for_source(native.source))
    sid = entry.session_id
    history = [{"role": "user", "content": "old request"}, {"role": "assistant", "content": "old reply"}]
    seed_messages(db, sid, *history)
    compressed = [{"role": "assistant", "content": "summary", "_compressed_summary": True}]
    agent = SimpleNamespace(session_id=sid, _last_compaction_in_place=committed, context_compressor=None)
    def compress(*args, **kwargs):
        if committed:
            db.messages.compact(sid, [NewMessage.from_live(m) for m in compressed])
        return CompressResult(status="compressed", before_messages=history,
            after_messages=compressed if committed else history, before_tokens=20, after_tokens=5,
            request=CompressRequest(), summary={"headline": "Compressed", "token_line": "smaller",
                                                "note": None, "noop": not committed})
    monkeypatch.setattr("agent.compaction.modes.manual.compress_now", compress)
    runner._build_manual_compression_agent = AsyncMock(return_value=agent)
    runner._resolve_session_agent_runtime = Mock(return_value=("fixture", {"api_key": "fixture-key"}))
    runner._resolve_session_reasoning_config = Mock(return_value=None)
    runner._cleanup_agent_resources_off_loop = AsyncMock()
    runner._evict_cached_agent = MagicMock()
    if fail_clear:
        monkeypatch.setattr(runner.session_store._routing_persistence.routing, "replace_routing_entries", lambda *a, **k: (_ for _ in ()).throw(OSError("route offline")))
    reply = await runner._run_manual_compression(native.source, entry, history, CompressRequest())
    entry = runner.session_store.lookup_by_session_key(native.runner._session_key_for_source(native.source))
    if committed and not fail_clear:
        runner._evict_cached_agent.assert_called_once_with(entry.session_key)
        assert not entry.metadata.get("compression_paused")
        await native.authority._drain(admitted[0][1].ref)
        assert executed == ["A", "B", "C"]
    else:
        runner._evict_cached_agent.assert_not_called()
        assert entry.metadata["compression_paused"] is True
        assert executed == ["A"]
        assert [r.request_id for r in db.admissions.list(session_id=sid, pending_only=True)] == ["B", "C"]
    if fail_clear:
        assert "committed" in reply and "paused" in reply
        assert runner.session_store.load_transcript(sid)[0]["content"] == "summary"


@pytest.mark.asyncio
async def test_paused_relay_applies_explicit_reset_before_admission(native_fifo, monkeypatch):
    from gateway.platforms.webhook_ingress import admit_producer
    from gateway.session_ingress_context import relay_callback

    native = native_fifo
    admitted, executed = await paused(native, monkeypatch)
    old = admitted[0][1].ref.session_id
    get_hermes_home().joinpath("config.yaml").write_text("compression: {exhaustion_action: reset}")
    # Exercise the relay producer path with the fixture's registered transport and no socket.
    event = MessageEvent(text="D", source=native.source, message_id="D")
    with relay_callback(native.adapter, event):
        receipt = await admit_producer(native.adapter, event)
    key = native.runner._session_key_for_source(event.source)
    sid = native.runner.session_store.peek_session_id(key)
    assert receipt and receipt.ref.session_id == sid
    assert sid and sid != old
    rows = native.authority.persistence.admissions.list(session_id=sid)
    assert [row.request_id for row in rows] == ["B", "C", "D"]
    assert executed == ["A"]


@pytest.mark.asyncio
async def test_paused_relay_emergency_stop_preempts_explicit_reset(native_fifo, monkeypatch):
    from collections import OrderedDict
    from gateway.platforms.webhook_ingress import admit_producer
    from gateway.session_ingress_context import relay_callback

    native = native_fifo
    admitted, executed = await paused(native, monkeypatch)
    sid = admitted[0][1].ref.session_id
    key = native.runner._session_key_for_source(native.source)
    get_hermes_home().joinpath("config.yaml").write_text("compression: {exhaustion_action: reset}")
    monkeypatch.setattr("gateway.session_ingress_live_turn._consumed", OrderedDict())
    monkeypatch.setattr("agent.estop.paused_reply", lambda: "Emergency stop active")
    event = MessageEvent(text="more", source=native.source, message_id="stopped-relay")
    with relay_callback(native.adapter, event):
        receipt = await admit_producer(native.adapter, event)
    entry = native.runner.session_store.lookup_by_session_key(key)
    assert entry.session_id == sid and entry.metadata["compression_paused"]
    assert receipt is None and getattr(event, "_consumer_reply", None) == "Emergency stop active"
    assert [r.request_id for r in native.authority.persistence.admissions.list(session_id=sid)] == ["B", "C"]
    assert executed == ["A"]


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["current", "absent", "parent", "parent-success", "unrelated"])
@pytest.mark.parametrize("split", [True, False])
async def test_paused_resume_telegram_binding(native_fifo, monkeypatch, tmp_path, request, binding, split):
    from gateway.config import Platform, PlatformConfig
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.test_command_bypass_active_session import _StubAdapter

    native = native_fifo
    runner, db = native.runner, native.authority.persistence
    if split:
        routing = open_persistence(profile_scope(home=tmp_path / "routing"))
        request.addfinalizer(routing.close)
        monkeypatch.setattr(type(runner.session_store), "_routing_persistence", routing)
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "42")
    adapter = _StubAdapter(PlatformConfig(enabled=True, typing_indicator=False), Platform.TELEGRAM)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42", thread_id="7")
    lane = dict(chat_id=source.chat_id, thread_id=source.thread_id)
    db.routing.enable_topic_mode(chat_id=source.chat_id, user_id=source.user_id)
    old = runner.session_store.get_or_create_session(source)
    key = old.session_key
    parent = old.session_id
    bound_id = parent
    if binding == "unrelated":
        bound_id = seed_session(db, "other", "telegram", user_id=source.user_id)
    if binding != "absent":
        db.routing.bind_topic(**lane, user_id=source.user_id, session_id=bound_id,
                              session_key=key, managed_mode="restored")
    seed_session(db, "earlier", "telegram", **lane, user_id=source.user_id, chat_type="dm", session_key=key)
    await fifo._admit(native, "held", MessageEvent(text="held", source=source, message_id="held"))
    assert runner.session_store.set_session_metadata(key, "compression_paused", True)
    if binding.startswith("parent"):
        from persistence import SessionId
        from persistence.conversation.lineage import CompressionChild
        from persistence.conversation.messages import NewMessage

        db.lineage.publish_compression_child(
            parent, CompressionChild(SessionId("child"), "telegram"),
            [NewMessage.from_live({"role": "user", "content": "retained"})], require_compression_lease=False)
        assert runner.session_store.get_or_create_session(source).session_id == "child"
        assert db.routing.get_topic_binding(**lane).session_id == parent
    command = MessageEvent(text="/resume earlier", source=source)
    if binding == "parent-success":
        assert "Resumed" in await runner._handle_resume_command(command)
        assert runner.session_store.peek_session_id(key) == db.routing.get_topic_binding(**lane).session_id == "earlier"
        assert [r.request_id for r in db.admissions.list(session_id="earlier")] == ["held"]
        return
    move = Mock(side_effect=OSError("queue write failed"))
    monkeypatch.setattr(type(db.admissions), "rehome_queued", move)
    reply = await runner._handle_resume_command(command)
    if binding == "unrelated":
        move.assert_not_called()
    else:
        move.assert_called_once()
    assert "failed" in reply.lower()
    assert runner.session_store.lookup_by_session_key(key).metadata["compression_paused"] is True
    assert runner.session_store.peek_session_id(key) == old.session_id
    assert db.sessions.get(old.session_id).end_reason is None
    assert [r.request_id for r in db.admissions.list(session_id=parent)] == ["held"]
    assert db.routing.is_topic_mode_enabled(chat_id=source.chat_id, user_id=source.user_id)
    saved = db.routing.get_topic_binding(**lane)
    if binding != "absent":
        assert (saved.session_id, saved.managed_mode) == (bound_id, "restored")
    else:
        assert saved is None


@pytest.mark.asyncio
async def test_failed_fifo_move_keeps_paused_route_and_input(native_fifo, monkeypatch):
    native = native_fifo
    admitted, executed = await paused(native, monkeypatch)
    runner, db = native.runner, native.authority.persistence
    key = runner._session_key_for_source(native.source)
    old = admitted[0][1].ref.session_id
    monkeypatch.setattr(type(db.admissions), "rehome_queued", Mock(side_effect=OSError("queue write failed")))
    reply = await runner._handle_reset_command(MessageEvent(text="/new", source=native.source))
    entry = runner.session_store.lookup_by_session_key(key)
    assert "failed" in reply.lower()
    assert entry.session_id == old and entry.metadata["compression_paused"] is True
    assert [(r.request_id, r.status) for r in db.admissions.list(session_id=old)] == [("B", "queued"), ("C", "queued")]
    assert executed == ["A"]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["committed", "publication-failed", "noop", "summary-failed", "route-failed"])
async def test_local_compress_pause_follows_primary_commit_across_cold_restore(tmp_path, monkeypatch, outcome):
    import json
    from agent.compaction.context_compressor import ContextCompressor
    from approval.gate import clear_session
    from gateway import run, session_mutations
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_compression_pause import set_pause
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from persistence.core.errors import AuthorityRefusal, PersistenceError
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_messages

    monkeypatch.setattr(run, "_load_gateway_config", lambda: {
        "platform_toolsets": {"cli": []}, "compression": {"in_place": True}})
    summaries = []

    def compress(self, messages, **kwargs):
        summaries.append(messages)
        if outcome == "summary-failed":
            raise RuntimeError("summary unavailable")
        if outcome == "noop":
            return messages
        return [{"role": "assistant", "content": "summary", "_compressed_summary": True}]

    monkeypatch.setattr(ContextCompressor, "compress", compress)

    def make_runner():
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        return SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
            _evict_cached_agent=lambda route: None,
            _resolve_session_agent_runtime=lambda **k: ("frozen", {}))

    first, second = make_runner(), None
    authority = await initialize_session_authority(first, profile_id=str(tmp_path), instance_id="first")
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)
    actor = SessionActor("owner", str(tmp_path), frozenset({"session:create", "session:read", "session:control"}), "socket")
    ref = create_local_session(authority, actor, {"source": "cli", "cwd": str(tmp_path),
        "model": "frozen", "toolsets": [], "request_id": "paused-compress"})
    route = authority.sessions[ref.session_id].route
    db = authority.persistence
    history = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]
    seed_messages(db, ref.session_id, *history)
    assert set_pause(first.session_store, route, ref.session_id, True)
    first.session_store.set_session_metadata(route, "unrelated", "keep")
    before = db.sessions.get(ref.session_id)
    params = {"session_id": ref.session_id, "request_id": "compress", "operation": "compress", "payload": {},
              "expected_revision": before.runtime_revision, "expected_generation": before.runtime_generation}
    committed = outcome in {"committed", "publication-failed"}
    try:
        if outcome == "route-failed":
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "CREATE TRIGGER fail_pause_clear BEFORE UPDATE ON gateway_routing "
                "WHEN json_extract(OLD.entry_json, '$.metadata.compression_paused') = 1 "
                "AND json_extract(NEW.entry_json, '$.metadata.compression_paused') IS NOT 1 "
                "BEGIN SELECT RAISE(ABORT, 'pause clear unavailable'); END"))
        if outcome == "publication-failed":
            with monkeypatch.context() as interrupted:
                interrupted.setattr(session_mutations, "_project_committed",
                    Mock(side_effect=AuthorityRefusal("storage_unavailable")))
                with pytest.raises(AuthorityRefusal, match="storage_unavailable"):
                    await session_mutations.mutate_session(authority, actor, ref, params)
            # Publication is secondary: the primary already committed both transcript and route.
            durable = db.routing.load_routing_entries(routing_scope=first.session_store._routing_scope())
            assert not json.loads(durable[route])["metadata"].get("compression_paused")
        if outcome in {"summary-failed", "route-failed"}:
            with pytest.raises((RuntimeError, PersistenceError)):
                await session_mutations.mutate_session(authority, actor, ref, params)
        else:
            result = await session_mutations.mutate_session(authority, actor, ref, params)
            if committed:
                assert result["target_session_id"] == ref.session_id  # an in-place commit
                assert not first.session_store.lookup_by_session_key(route).metadata.get("compression_paused")
            else:
                assert result["status"] == "noop"
        assert len(summaries) == 1, "an exact retry must not summarize again"
        assert db.runtime.has_mutation_receipt(actor.subject, ref.session_id, "compress") is committed
        assert [m.content for m in db.messages.read_conversation(ref.session_id)] == (
            ["summary"] if committed else ["question", "answer"])
        if not committed:
            assert first.session_store.lookup_by_session_key(route).metadata["compression_paused"] is True
            after = db.sessions.get(ref.session_id)
            assert (after.runtime_revision, after.runtime_generation) == (before.runtime_revision, before.runtime_generation)
        first.session_store.close_all_db_handles()
        second = make_runner()
        cold = await initialize_session_authority(second, profile_id=str(tmp_path), instance_id="second")
        assert ref.session_id in cold.sessions
        restored = second.session_store.lookup_by_session_key(route)
        assert restored.session_id == ref.session_id
        assert bool(restored.metadata.get("compression_paused")) is (not committed)
        assert restored.metadata["unrelated"] == "keep"
    finally:
        clear_session(route)
        first.session_store.close_all_db_handles()
        if second is not None:
            second.session_store.close_all_db_handles()
