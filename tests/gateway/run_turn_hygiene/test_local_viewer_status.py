"""The detached hygiene compressor projects its compaction lifecycle to local viewers.

Regression for #177891: session hygiene auto-compression runs in a detached ``AIAgent`` with no
turn of its own, so without a projection the Desktop/TUI viewer saw nothing while the compressor
held the session's compression lock for minutes. These tests pin the projection: status.update
frames (compacting/ready) and a notice that is cleared when the worker finishes, only for
Platform.LOCAL sources.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent.conversation_compression import (
    COMPACTION_DONE_STATUS, COMPACTION_STATUS, compaction_status_kind,
)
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


def test_local_emit_publishes_only_for_local_sessions(monkeypatch):
    authority = _Authority("local-1")
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda runner: authority)

    GatewayRunner._hmwa_hygiene_local_emit(
        SimpleNamespace(), SimpleNamespace(platform=Platform.LOCAL, chat_id="local-1"),
        "status.update", {"kind": "compacting", "text": "Compacting context"},
    )
    GatewayRunner._hmwa_hygiene_local_emit(
        SimpleNamespace(), SimpleNamespace(platform=Platform.TELEGRAM, chat_id="42"),
        "status.update", {"kind": "compacting", "text": "Compacting context"},
    )
    GatewayRunner._hmwa_hygiene_local_emit(
        SimpleNamespace(), SimpleNamespace(platform=Platform.LOCAL, chat_id="local-missing"),
        "status.update", {"kind": "compacting", "text": "Compacting context"},
    )

    [frame] = authority.sessions["local-1"].event_stream.frames
    assert frame == ("status.update", {"kind": "compacting", "text": "Compacting context"})


def _agent() -> SimpleNamespace:
    def _compress_context(messages, system_message, **_kwargs):
        return messages, system_message

    return SimpleNamespace(
        context_compressor=None, _compress_context=_compress_context,
        _end_session_on_close=True, _print_fn=None, status_callback=None,
    )


async def _run_detached(agent, source):
    frames: list[tuple[str, dict]] = []
    history = [{"role": "user", "content": "hi"}]

    async def build_agent(*_args):
        return agent, None

    async def wait_for_summary(attempt, *_args):
        return await attempt.future

    async def nothing(*_args, **_kwargs):
        return None

    gateway = SimpleNamespace(
        _hmwa_hygiene_build_agent=build_agent, _hmwa_hygiene_wait_for_summary=wait_for_summary,
        _hmwa_hygiene_apply_result=nothing, _track_deferred_agent_worker=lambda *_a: None,
        _evict_cached_agent=lambda _key: None, _cleanup_agent_resources_off_loop=nothing,
        _agent_cache={}, _agent_cache_lock=None,
        _hmwa_hygiene_local_emit=lambda _source, event_type, payload: frames.append((event_type, payload)),
    )
    attempt = GatewayRunner._HygieneAttempt(agent=None, meta=None)
    await GatewayRunner._hmwa_hygiene_detached_attempt(
        gateway, attempt, SimpleNamespace(total_ceiling_seconds=60.0),
        SimpleNamespace(approx_tokens=100_000, warn_token_threshold=200_000),
        history, history, "test/model", {}, source,
        SimpleNamespace(session_id="s1"), "agent:main:local", "qk", 0,
    )
    await attempt.future
    await asyncio.sleep(0)  # let the done-callback publish its terminal frames
    return frames


@pytest.mark.parametrize(
    "platform, expect_frames",
    [(Platform.LOCAL, True), (Platform.TELEGRAM, False)],
    ids=["local", "telegram"],
)
def test_detached_hygiene_projects_status_and_notice_to_local_viewers(platform, expect_frames):
    source = SimpleNamespace(platform=platform, chat_id="local-1")
    agent = _agent()
    frames = asyncio.run(_run_detached(agent, source))

    if not expect_frames:
        assert frames == []
        assert agent.status_callback is None
        return

    assert agent.status_callback is not None
    agent.status_callback("lifecycle", COMPACTION_STATUS)
    assert ("status.update", {"kind": compaction_status_kind("lifecycle", COMPACTION_STATUS),
                              "text": str(COMPACTION_STATUS)}) in frames

    events = [event_type for event_type, _payload in frames]
    assert events[0] == "notification.show"
    show = frames[0][1]
    assert show["kind"] == "ttl" and show["text"]
    assert show["key"] == show["id"] == "compaction.running.local-1"

    clear_at = events.index("notification.clear")
    assert frames[clear_at][1] == {"key": show["key"]}
    assert frames[clear_at + 1] == ("status.update", {"kind": "ready", "text": COMPACTION_DONE_STATUS})
