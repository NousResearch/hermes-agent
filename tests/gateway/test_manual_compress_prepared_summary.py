"""A messaging ``/compress`` splices the summary the cached live agent prepared (``compression.prepare_ahead``).

The gateway compacts on a throwaway agent and then evicts the cached live one. The live agent's prepared
summary (completed, or still running and fitting the window) must feed that compaction under the usual
splice rules, instead of a second summary being written while eviction saves the first away.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from agent.compaction.modes import prepared as pc
from agent.compaction.modes.manual import CompressRequest
from gateway.run import GatewayRunner
from tests.agent.test_prepared_compaction import _compressor, _messages, _summary_row


@pytest.mark.asyncio
@pytest.mark.parametrize("idle", [False, True], ids=["manual", "idle"])
async def test_a_chat_that_ends_after_a_compaction_is_ended_once_for_the_engine(tmp_path, idle):
    """The compaction evicts the live agent, so /new finds none: the helper's close is the engine's only end call."""
    from tests.agent.test_context_engine_host_binding import _agent, _ProbeEngine, _SUMMARY
    from tests.gateway.test_background_idle_compaction import BIG_HISTORY, KEY, _idle_agent, _source

    engine = _ProbeEngine(_SUMMARY)
    helper = _agent(engine, home=tmp_path, platform="telegram")
    entry = SimpleNamespace(session_id=helper.session_id, origin=_source())
    runner = object.__new__(GatewayRunner)
    runner.session_store = SimpleNamespace(persistence=helper.persistence)
    runner._session_key_for_source = lambda source: KEY
    runner._resolve_session_agent_runtime = lambda **kw: ("test/model", {"api_key": "fixture"})
    runner._resolve_session_reasoning_config = lambda **kw: None
    runner._run_in_executor_with_context = runner._run_housekeeping_in_executor = asyncio.to_thread
    runner._persist_manual_compression = AsyncMock(return_value=True)
    with (
        patch("run_agent.AIAgent", return_value=helper),
        patch("gateway.slash_commands_session.publish_compacted_context", return_value=None),
    ):
        if idle:
            await runner._compact_idle_session(KEY, entry, _idle_agent(entry.session_id), BIG_HISTORY)
        else:
            await runner._run_manual_compression(entry.origin, entry, BIG_HISTORY, CompressRequest())
        await runner._cleanup_old_agent_for_reset(KEY)

    runner._persist_manual_compression.assert_awaited_once()
    assert "compression" in engine.events
    assert engine.ended == [helper.session_id]


def _manual_compress(live, tmp_cc, msgs):
    def _compress(messages, system_message, **kwargs):
        return tmp_cc.compress(messages, current_tokens=tmp_cc.threshold_tokens + 1, force=kwargs["force"]), ""

    tmp_agent = SimpleNamespace(context_compressor=tmp_cc, _compress_context=_compress, session_id="S1",
                                _cached_system_prompt="", tools=None, _compression_skipped_due_to_lock=None,
                                _pending_context_engine_compression_notification=None, compression_summary=None)

    async def _build_agent(*_args):
        return tmp_agent

    async def _in_executor(fn):
        return await asyncio.to_thread(fn)

    async def _persist(_agent, _entry, _source, compressed, **_kw):
        persisted.append(compressed)
        return True

    async def _cleanup(agent, **_kwargs):
        pc.release_for_agent(agent)  # what close() does with prepared state

    persisted: list = []
    gateway = SimpleNamespace(
        _session_key_for_source=lambda _source: "tg:1",
        _resolve_session_agent_runtime=lambda **_kw: ("m", {"api_key": "k"}),
        _resolve_session_reasoning_config=lambda **_kw: None, _build_manual_compression_agent=_build_agent,
        _cached_agent_for=lambda _key, **_kw: live, _run_in_executor_with_context=_in_executor,
        _persist_manual_compression=_persist, _evict_cached_agent=lambda _key: pc.release_for_agent(live),
        _cleanup_agent_resources_off_loop=_cleanup,
    )
    with patch("gateway.slash_commands_session.publish_compacted_context", return_value=None):
        outcome = asyncio.run(GatewayRunner._run_manual_compression_outcome(
            gateway, SimpleNamespace(platform=None), SimpleNamespace(session_id="S1"), msgs, CompressRequest(),
        ))
    assert outcome.status == "compressed", outcome.text
    return persisted[0]


@pytest.mark.parametrize("pass_state", ["completed", "running"])
def test_messaging_compress_splices_the_live_agents_prepared_summary(pass_state):
    live_cc, tmp_cc = _compressor(), _compressor()
    live_cc.last_prompt_tokens = 19500
    # platform / _delegate_depth / _persist_disabled: init defaults the real AIAgent always carries.
    live = SimpleNamespace(context_compressor=live_cc, compression_enabled=True, api_mode="chat_completions",
                           session_id="S1", platform=None, _delegate_depth=0, _persist_disabled=False)
    msgs = _messages(30)[1:]  # a gateway transcript carries no system row
    if pass_state == "running":
        live_cc.gate = threading.Event()
    real_await, waited = pc.PreparedCompaction._await, []

    def _await(self, pending):  # the pass finishes only once the compaction waits on it
        waited.append(pending)
        live_cc.gate.set()
        return real_await(self, pending)

    events = []
    with (
        patch.object(pc, "_record", side_effect=lambda event, **dims: events.append((event, dims.get("reason")))),
        patch.object(pc.PreparedCompaction, "_await", _await),
    ):
        thread = pc.maybe_prepare(live, msgs, origin="turn-end")
        if pass_state == "completed":
            thread.join(5.0)
        compressed = _manual_compress(live, tmp_cc, msgs)
        thread.join(5.0)

    assert len(waited) == (pass_state == "running")
    assert tmp_cc.calls == []  # no second summary written
    assert [c["worker"] for c in live_cc.calls] == [True]
    assert "Summary v1" in _summary_row(compressed)["content"]
    assert ("used", None) in events and not any(event in {"saved", "discarded"} for event, _ in events)
