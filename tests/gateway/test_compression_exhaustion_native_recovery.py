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
async def test_paused_fifo_does_not_claim_followers(native_fifo, monkeypatch):
    native = native_fifo
    admitted, executed = await paused(native, monkeypatch)
    assert executed == ["A"]
    rows = native.authority.persistence.admissions.list(session_id=admitted[0][1].ref.session_id)
    assert [(r.request_id, r.status) for r in rows] == [("B", "queued"), ("C", "queued")]
    await native.authority._drain(admitted[0][1].ref)  # a later wake cannot consume them either
    assert executed == ["A"]


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["new", "reset-policy"])
async def test_successful_recovery_rehomes_fifo_in_order(native_fifo, monkeypatch, recovery):
    native = native_fifo
    admitted, executed = await paused(native, monkeypatch)
    assert executed == ["A"]
    key = native.runner._session_key_for_source(native.source)
    if recovery == "new":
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
    from agent.conversation_compression_manual import parse_compress_args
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
    monkeypatch.setattr("agent.conversation_compression_manual.compress_now", lambda *a, **k:
                        SimpleNamespace(status="compressed", committed=True, after_messages=[], summary={}))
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
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock
    from tests.fixtures.storage_seed import seed_messages
    from agent.conversation_compression_manual import CompressResult, CompressRequest
    from persistence.conversation.messages import NewMessage
    native = native_fifo
    admitted, executed = await paused(native, monkeypatch)
    runner, db = native.runner, native.authority.persistence
    entry = runner.session_store.lookup_by_session_key(native.runner._session_key_for_source(native.source))
    sid = entry.session_id
    history = [{"role": "user", "content": "old request"}, {"role": "assistant", "content": "old reply"}]
    seed_messages(db, sid, *history)
    compressed = [{"role": "assistant", "content": "summary", "_compressed_summary": True}]
    agent = SimpleNamespace(session_id=sid, _last_compression_committed=committed,
                            _last_compress_aborted=False, _last_summary_error=None,
                            _last_aux_model_failure_model=None, context_compressor=None)
    def compress(*args, **kwargs):
        if committed:
            db.messages.compact(sid, [NewMessage.from_live(m) for m in compressed])
        return CompressResult(status="compressed", before_messages=history,
            after_messages=compressed if committed else history, before_tokens=20, after_tokens=5,
            request=CompressRequest(), summary={"headline": "Compressed", "token_line": "smaller",
                                                "note": None, "noop": not committed})
    monkeypatch.setattr("agent.conversation_compression_manual.compress_now", compress)
    runner._build_manual_compression_agent = AsyncMock(return_value=agent)
    runner._resolve_session_agent_runtime = Mock(return_value=("fixture", {"api_key": "fixture-key"}))
    runner._resolve_session_reasoning_config = Mock(return_value=None)
    runner._cleanup_agent_resources_off_loop = AsyncMock()
    runner._evict_cached_agent = MagicMock()
    if fail_clear:
        monkeypatch.setattr(runner.session_store._routing_persistence.routing, "replace_routing_entries", lambda data: (_ for _ in ()).throw(OSError("route offline")))
    reply = await runner._run_manual_compression(native.source, entry, history, CompressRequest())
    entry = runner.session_store.lookup_by_session_key(native.runner._session_key_for_source(native.source))
    if committed and not fail_clear:
        assert not entry.metadata.get("compression_paused")
        await native.authority._drain(admitted[0][1].ref)
        assert executed == ["A", "B", "C"]
    else:
        assert entry.metadata["compression_paused"] is True
        assert executed == ["A"]
        assert [r.request_id for r in db.admissions.list(session_id=sid, pending_only=True)] == ["B", "C"]
    if fail_clear:
        assert "committed" in reply and "paused" in reply
        assert runner.session_store.load_transcript(sid)[0]["content"] == "summary"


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
    from agent.context_compressor import ContextCompressor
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

    monkeypatch.setattr(ContextCompressor, "__init__", lambda *a, **k: None)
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
