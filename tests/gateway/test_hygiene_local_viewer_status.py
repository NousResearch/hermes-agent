"""The detached hygiene compressor projects its compaction lifecycle to local viewers.

Regression for #177891: session hygiene auto-compression runs in a detached ``AIAgent`` with no
turn of its own, so without a projection the Desktop/TUI viewer saw nothing while the compressor
held the session's compression lock for minutes.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from types import SimpleNamespace

import pytest

from agent.compaction.conversation_compression import COMPACTION_DONE_STATUS, COMPACTION_STATUS
from gateway.config import Platform
from gateway.hygiene_viewer_status import HygieneViewerStatus, publish_background_summary
from gateway.run import GatewayRunner, HygieneTurnHoldExceeded


class _EventStream:
    def __init__(self) -> None:
        self.frames: list[tuple[str, dict]] = []

    def publish(self, session_id, payload, *, event_type="message.complete", execution=None):
        self.frames.append((event_type, payload))
        return True


class _Authority:
    def __init__(self, *chat_ids: str) -> None:
        self.sessions = {cid: SimpleNamespace(event_stream=_EventStream()) for cid in chat_ids}
        self.profile_id, self.background_summaries = "p", {}
        self.background: list[tuple[str, float | None]] = []

    def _publish_pending(self, ref):
        self.background.append((ref.session_id, self.background_summaries.get(ref.session_id)))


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


async def _run_past_the_turn_hold(outcome, monkeypatch, *, fenced=True):
    """The turn hold ends while the summary runs. Returns the status frames published up to then (``held``) and once
    the worker ended as *outcome* (``after``), with the background summaries the authority was told of."""
    authority = _Authority("local-1")
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda runner: authority)
    monkeypatch.setattr("gateway.run._record_hygiene_cooldown", lambda *_a, **_k: None)
    monkeypatch.setattr("gateway.run._reset_hygiene_failure_streak", lambda *_a, **_k: None)
    live = authority.sessions["local-1"]
    running, release = threading.Event(), threading.Event()
    agent = _agent(outcome)
    announce_and_finish = agent._compress_context

    def compress(messages, system_message, *, commit_fence, **kwargs):
        if fenced:
            commit_fence.mark_commit_watermark_fenced()
        agent.status_callback("lifecycle", COMPACTION_STATUS)
        running.set()
        assert release.wait(20)
        return announce_and_finish(messages, system_message, **kwargs)  # announces the start (again)

    agent._compress_context = compress

    async def build_agent(*_args):
        return agent, None

    async def hold_expires(*_args):
        assert await asyncio.to_thread(running.wait, 20)
        raise HygieneTurnHoldExceeded("turn hold")

    async def nothing(*_args, **_kwargs):
        return None

    def defer_cleanup(attempt, _context):
        attempt.cleanup_deferred = True

    async def cancel(attempt, context):
        defer_cleanup(attempt, context)

    gateway = SimpleNamespace(
        _hmwa_hygiene_build_agent=build_agent, _hmwa_hygiene_wait_for_summary=hold_expires,
        _hmwa_hygiene_defer_cleanup=defer_cleanup, _hmwa_hygiene_stamp=lambda *_a: None,
        _hmwa_hygiene_notify=nothing, _hmwa_hygiene_cancel_or_adopt=cancel,
        _track_deferred_agent_worker=lambda *_a: None, _evict_cached_agent=lambda _key: None,
        _agent_cache={}, _agent_cache_lock=None,
    )
    gateway._hmwa_hygiene_on_turn_hold = GatewayRunner._hmwa_hygiene_on_turn_hold.__get__(gateway)
    attempt = GatewayRunner._HygieneAttempt(agent=None, meta=None)
    history = [{"role": "user", "content": "hi"}]
    try:
        with pytest.raises(HygieneTurnHoldExceeded):
            await GatewayRunner._hmwa_hygiene_detached_attempt(
                gateway, attempt, SimpleNamespace(total_ceiling_seconds=60.0),
                SimpleNamespace(approx_tokens=100_000, warn_token_threshold=200_000),
                history, history, "test/model", {}, SimpleNamespace(platform=Platform.LOCAL, chat_id="local-1"),
                SimpleNamespace(session_id="s1"), "agent:main:local", "qk", 0,
            )
        held, background_held = list(live.event_stream.frames), list(authority.background)
    finally:
        release.set()
    await asyncio.wait([attempt.future])
    await asyncio.sleep(0)
    return SimpleNamespace(held=held, after=live.event_stream.frames[len(held):],
                           background_held=background_held, background=authority.background)


def _phases(frames):
    return [(payload["kind"], payload["text"]) for event, payload in frames if event == "status.update"]


@pytest.mark.parametrize("outcome", ["in_place", "rotated", "aborted", "raised"])
def test_a_summary_that_outlives_the_turn_hold_stays_visible_until_its_worker_ends(outcome, monkeypatch):
    """#181225: the turn goes on after the hold, and nothing told the viewer that the summary still runs."""
    before = time.time()
    run = asyncio.run(_run_past_the_turn_hold(outcome, monkeypatch))
    [(chat, since)] = run.background_held
    assert chat == "local-1" and before <= since <= time.time()
    assert run.background == [("local-1", since), ("local-1", None)]  # whatever the outcome


@pytest.mark.parametrize("outcome, end", [
    ("in_place", [("compacted", COMPACTION_DONE_STATUS)]), ("rotated", [("compacted", COMPACTION_DONE_STATUS)]),
    ("aborted", []), ("raised", []),
])
def test_the_turn_hold_ends_the_turns_own_summarizing_status(outcome, end, monkeypatch):
    """The turn no longer waits, so its status closes at the hold. The worker may not reopen it during the
    live turn, nor close a status it does not own; only a commit is still announced."""
    run = asyncio.run(_run_past_the_turn_hold(outcome, monkeypatch))
    assert _phases(run.held) == [("compacting", str(COMPACTION_STATUS)),
                                 ("compacted", "Context compaction continues in the background")]
    assert _phases(run.after) == end


@pytest.mark.parametrize("in_flight", [True, False])
def test_a_stop_during_the_commit_still_announces_it(in_flight, monkeypatch):
    """Stop revokes later commits; one already in progress lands, and viewers reload the history on its end."""
    authority = _Authority("local-1")
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda runner: authority)
    status = HygieneViewerStatus(None, SimpleNamespace(platform=Platform.LOCAL, chat_id="local-1"))
    status("lifecycle", COMPACTION_STATUS)
    status.release_turn(1.0, SimpleNamespace(
        commit_watermark_fenced=True, is_cancelled=True, commit_in_flight=in_flight))
    status("compacted", COMPACTION_DONE_STATUS)
    texts = [text for _kind, text in _phases(authority.sessions["local-1"].event_stream.frames)]
    assert (COMPACTION_DONE_STATUS in texts) is in_flight


def test_the_end_of_a_summary_does_not_reopen_a_chat_closed_meanwhile():
    authority = _Authority()
    for started_at in (1.0, None):
        publish_background_summary(authority, "gone", started_at)
    assert authority.background == [] and authority.background_summaries == {}


def test_a_summary_cancelled_at_the_turn_hold_is_not_shown_as_running(monkeypatch):
    """Without the watermark fence the hold discards the attempt: its worker may run on, its result is void."""
    run = asyncio.run(_run_past_the_turn_hold("aborted", monkeypatch, fenced=False))
    assert run.background == []
    assert _phases(run.held) == [("compacting", str(COMPACTION_STATUS)), ("compacted", "ready")]
    assert _phases(run.after) == []
