"""The detached hygiene compressor projects its compaction lifecycle to local viewers.

Regression for #177891: session hygiene auto-compression runs in a detached ``AIAgent`` with no
turn of its own, so without a projection the Desktop/TUI viewer saw nothing while the compressor
held the session's compression lock for minutes.
"""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace

import pytest

from agent.compaction.conversation_compression import COMPACTION_DONE_STATUS, COMPACTION_STATUS
from gateway.config import Platform
from gateway.run import GatewayRunner


class _EventStream:
    def __init__(self) -> None:
        self.frames: list[tuple[str, dict]] = []

    def publish(self, session_id, payload, *, event_type="message.complete", execution=None):
        self.frames.append((event_type, payload))
        return True


class _Authority:
    def __init__(self, *chat_ids: str) -> None:
        self.sessions = {cid: SimpleNamespace(event_stream=_EventStream()) for cid in chat_ids}


def _agent(outcome: str = "in_place") -> SimpleNamespace:
    """A compressor stub ending as *outcome*: ``in_place``/``rotated`` commit, ``aborted``/``raised`` do not."""
    def _compress_context(messages, system_message, **_kwargs):
        agent.status_callback("lifecycle", COMPACTION_STATUS)
        agent.status_callback("warn", "⚠ Compression aborted: invalid api key sk-1234")
        if outcome == "raised":
            raise RuntimeError("summary call failed")
        agent._last_compaction_in_place = outcome == "in_place"
        if outcome == "rotated":
            agent.session_id = "s2"
        if outcome != "aborted":  # as the real compressor: only a commit announces the end
            agent.status_callback("compacted", COMPACTION_DONE_STATUS)
        return messages, system_message

    agent = SimpleNamespace(
        session_id="s1", _last_compaction_in_place=False,
        context_compressor=None, _compress_context=_compress_context,
        _end_session_on_close=True, _print_fn=None, status_callback=None,
    )
    return agent


async def _run_detached(agent, source, monkeypatch):
    authority = _Authority("local-1")
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda runner: authority)
    history = [{"role": "user", "content": "hi"}]

    async def build_agent(*_args):
        return agent, None

    async def wait_for_summary(attempt, *_args):
        return await attempt.future

    async def nothing(*_args, **_kwargs):
        return None

    gateway = SimpleNamespace(
        _hmwa_hygiene_build_agent=build_agent, _hmwa_hygiene_wait_for_summary=wait_for_summary,
        _hmwa_hygiene_on_unwind=lambda *_a, **_k: None,
        _hmwa_hygiene_apply_result=nothing, _track_deferred_agent_worker=lambda *_a: None,
        _evict_cached_agent=lambda _key: None, _cleanup_agent_resources_off_loop=nothing,
        _agent_cache={}, _agent_cache_lock=None,
    )
    attempt = GatewayRunner._HygieneAttempt(agent=None, meta=None)
    with contextlib.suppress(RuntimeError):  # the ``raised`` outcome
        await GatewayRunner._hmwa_hygiene_detached_attempt(
            gateway, attempt, SimpleNamespace(total_ceiling_seconds=60.0),
            SimpleNamespace(approx_tokens=100_000, warn_token_threshold=200_000),
            history, history, "test/model", {}, source,
            SimpleNamespace(session_id="s1"), "agent:main:local", "qk", 0,
        )
    await asyncio.wait([attempt.future])
    await asyncio.sleep(0)  # let the done-callback publish its terminal frame
    return authority.sessions["local-1"].event_stream.frames


@pytest.mark.parametrize("outcome, end", [
    ("in_place", COMPACTION_DONE_STATUS), ("rotated", COMPACTION_DONE_STATUS), ("aborted", "ready"), ("raised", "ready"),
])
def test_a_local_viewer_sees_the_compaction_start_and_end_once(outcome, end, monkeypatch):
    """Whatever the outcome, and "complete" only for a commit; the provider's error text stays out."""
    source = SimpleNamespace(platform=Platform.LOCAL, chat_id="local-1")
    frames = asyncio.run(_run_detached(_agent(outcome), source, monkeypatch))
    assert frames == [("status.update", {"kind": "compacting", "text": str(COMPACTION_STATUS)}),
                      ("status.update", {"kind": "compacted", "text": end})]


def test_a_messaging_chat_gets_no_viewer_frames(monkeypatch):
    source = SimpleNamespace(platform=Platform.TELEGRAM, chat_id="local-1")
    assert asyncio.run(_run_detached(_agent(), source, monkeypatch)) == []
