"""The detached hygiene compressor projects its compaction lifecycle to local viewers.

Regression for #177891: session hygiene auto-compression runs in a detached ``AIAgent`` with no
turn of its own, so without a projection the Desktop/TUI viewer saw nothing while the compressor
held the session's compression lock for minutes. These tests pin the projection: status.update
frames (compacting/ready) and a notice that is cleared when the worker finishes, only for
Platform.LOCAL sources.
"""

from __future__ import annotations

import asyncio
import contextlib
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


def _agent(outcome: str = "in_place") -> SimpleNamespace:
    """A compressor stub ending as *outcome*: ``in_place``/``rotated`` commit, ``aborted``/``raised`` do not."""
    def _compress_context(messages, system_message, **_kwargs):
        if outcome == "raised":
            raise RuntimeError("summary call failed")
        agent._last_compaction_in_place = outcome == "in_place"
        if outcome == "rotated":
            agent.session_id = "s2"
        return messages, system_message

    agent = SimpleNamespace(
        session_id="s1", _last_compaction_in_place=False,
        context_compressor=None, _compress_context=_compress_context,
        _end_session_on_close=True, _print_fn=None, status_callback=None,
    )
    return agent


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
        _hmwa_hygiene_on_unwind=lambda *_a, **_k: None,
        _hmwa_hygiene_apply_result=nothing, _track_deferred_agent_worker=lambda *_a: None,
        _evict_cached_agent=lambda _key: None, _cleanup_agent_resources_off_loop=nothing,
        _agent_cache={}, _agent_cache_lock=None,
        _hmwa_hygiene_local_emit=lambda _source, event_type, payload: frames.append((event_type, payload)),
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


@pytest.mark.parametrize(
    "outcome, text",
    [("in_place", COMPACTION_DONE_STATUS), ("rotated", COMPACTION_DONE_STATUS),
     ("aborted", "ready"), ("raised", "ready")],
)
def test_terminal_status_claims_completion_only_when_the_attempt_committed(outcome, text):
    source = SimpleNamespace(platform=Platform.LOCAL, chat_id="local-1")
    frames = asyncio.run(_run_detached(_agent(outcome), source))

    assert [event_type for event_type, _payload in frames].count("notification.clear") == 1
    assert frames[-1] == ("status.update", {"kind": "ready", "text": text})
