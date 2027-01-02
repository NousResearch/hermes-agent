"""Gateway hygiene splices the summary the cached live agent prepared (``compression.prepare_ahead``).

Hygiene compacts on a detached agent and then evicts the cached live one. The live agent's prepared
summary (completed, or still running and fitting the window) must feed that compaction under the usual
splice rules, instead of a second summary being written inline while eviction discards the first.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.modes import prepared as pc
from gateway.run import GatewayRunner
from tests.agent.test_prepared_compaction import _compressor, _messages, _summary_row


def _run_hygiene(live, hygiene_cc, msgs) -> list:
    def _compress(messages, system_message, **_kwargs):
        return hygiene_cc.compress(messages, current_tokens=hygiene_cc.threshold_tokens + 1), system_message

    hygiene_agent = SimpleNamespace(context_compressor=hygiene_cc, _compress_context=_compress)

    async def _build_agent(*_args):
        return hygiene_agent, hygiene_cc._persistence

    async def _wait_for_summary(attempt, *_args):
        return (await attempt.future)[0]

    async def _apply_result(attempt, hs, compressed, *_args, **_kwargs):
        attempt.history = compressed

    async def _cleanup(agent, **_kwargs):
        pc.release_for_agent(agent)  # what close() does with prepared state

    gateway = SimpleNamespace(
        _agent_cache={"tg:1": (live, 0.0)}, _agent_cache_lock=None,
        _hmwa_hygiene_build_agent=_build_agent, _hmwa_hygiene_wait_for_summary=_wait_for_summary,
        _hmwa_hygiene_apply_result=_apply_result, _track_deferred_agent_worker=lambda *_a: None,
        # The eviction's soft release discards whatever the live agent still holds.
        _evict_cached_agent=lambda _key: pc.release_for_agent(live), _cleanup_agent_resources_off_loop=_cleanup,
    )
    attempt = GatewayRunner._HygieneAttempt(agent=None, meta=None)
    asyncio.run(GatewayRunner._hmwa_hygiene_detached_attempt(
        gateway, attempt, SimpleNamespace(total_ceiling_seconds=60.0), SimpleNamespace(approx_tokens=19500),
        msgs, msgs, "m", {}, None, SimpleNamespace(session_id=hygiene_cc._session_id), "tg:1", "qk", 0,
    ))
    return attempt.history


@pytest.mark.parametrize("pass_state", ["completed", "running"])
def test_hygiene_splices_the_live_agents_prepared_summary(pass_state):
    live_cc, hygiene_cc = _compressor(), _compressor()
    live_cc.last_prompt_tokens = 19500
    # platform / _delegate_depth / _persist_disabled: init defaults the real AIAgent always carries.
    live = SimpleNamespace(context_compressor=live_cc, compression_enabled=True, api_mode="chat_completions",
                           platform=None, _delegate_depth=0, _persist_disabled=False)
    msgs = _messages(30)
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
        compressed = _run_hygiene(live, hygiene_cc, msgs)
        thread.join(5.0)

    assert len(waited) == (pass_state == "running")

    assert hygiene_cc.calls == []  # no second summary written inline
    assert [c["worker"] for c in live_cc.calls] == [True]
    assert "Summary v1" in _summary_row(compressed)["content"]
    assert ("used", None) in events
    assert ("discarded", "agent_released") not in events
