"""Compression leaves llama-server's prompt reading out of its total time limit.

The limit (600 s by default) stops a summary that trickles out a token at a time. On a laptop
GPU, reading a 158K-token conversation took a press reviewer's Spark about nine minutes before the
first summary token, so every compaction of a long session hit the limit and failed. llama-server
reports its reading as progress chunks; the reading they report pushes the deadline back, and the
limit applies to generation only. A server that reports without reading gets no extra time, and a
fence the host has closed stays closed.
"""

import concurrent.futures
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import auxiliary_client, conversation_compression, local_prompt_progress
from agent.compaction.persistence import fence as conversation_compression_fence
from agent.auxiliary_client import _ChatStreamAccumulator, _current_aux_stream_deadline
from agent.conversation_compression import CompressionCommitFence, _await_worker_within_budget
from agent.compaction.persistence.deadline import compression_deadline_scope, effective_ceiling
from agent.local_prompt_progress import PromptReadingClock, prompt_reading_hook


@pytest.fixture
def clock(monkeypatch):
    """One fake monotonic clock for the stream, the reading clock and the fence."""
    now = [1000.0]
    fake = SimpleNamespace(monotonic=lambda: now[0], time=time.time)
    for module in (auxiliary_client, local_prompt_progress, conversation_compression, conversation_compression_fence):
        monkeypatch.setattr(module, "time", fake)
    return now


def _progress(processed, time_ms=None):
    payload = {"total": 150_000, "cache": 0, "processed": processed}
    if time_ms is not None:
        payload["time_ms"] = time_ms
    return SimpleNamespace(model_extra={"prompt_progress": payload},
                           choices=[SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason=None)],
                           usage=None)


def _token(text):
    return SimpleNamespace(model_extra={}, choices=[SimpleNamespace(
        delta=SimpleNamespace(content=text, reasoning=None, reasoning_content=None, tool_calls=None),
        finish_reason=None)], usage=None)


def test_reading_time_pushes_back_the_shared_deadline(clock):
    fence = CompressionCommitFence(total_ceiling_seconds=60)
    with compression_deadline_scope(fence):
        reading = PromptReadingClock(clock[0])
        assert reading.tick({"processed": 0}) is True
        clock[0] += 45
        assert reading.tick({"processed": 40_000}) is True
        assert fence.deadline_monotonic == pytest.approx(1105.0)
        assert _current_aux_stream_deadline() == pytest.approx(1105.0)
    assert reading.seconds == pytest.approx(45.0)


def test_server_reading_time_bounds_each_stretch(clock):
    reading = PromptReadingClock(clock[0])
    clock[0] += 30  # queued behind another request, then the model loads
    reading.tick({"processed": 0, "time_ms": 0})
    clock[0] += 50
    reading.tick({"processed": 20_000, "time_ms": 40_000})
    assert reading.seconds == pytest.approx(40.0)


def test_progress_without_new_tokens_gets_no_time(clock):
    fence = CompressionCommitFence(total_ceiling_seconds=60)
    with compression_deadline_scope(fence):
        acc = _ChatStreamAccumulator(total_ceiling=60, host_deadline=_current_aux_stream_deadline)
        with patch.object(auxiliary_client, "_notify_aux_progress") as alive:
            clock[0] += 10
            acc.feed(_progress(5_000))
            for _ in range(2):  # a server stuck at the same count
                clock[0] += 20
                acc.feed(_progress(5_000))
            clock[0] += 20
            with pytest.raises(TimeoutError, match="timed out"):  # the limit still runs
                acc.feed(_progress(5_000))
        assert alive.call_count == 1
        assert fence.deadline_monotonic == pytest.approx(1070.0)  # only the first 10 s of reading


def test_a_closed_fence_stays_closed(clock):
    cancelled = CompressionCommitFence(total_ceiling_seconds=60)
    assert cancelled.try_cancel_before_commit()
    assert cancelled.extend_deadline(30) is False
    assert cancelled.is_cancelled

    expired = CompressionCommitFence(total_ceiling_seconds=60)
    clock[0] += 61
    assert expired.is_cancelled
    assert expired.extend_deadline(120) is False  # a chunk landing after the deadline
    assert expired.is_cancelled

    committing = CompressionCommitFence(total_ceiling_seconds=60)
    assert committing.begin_commit()
    assert committing.extend_deadline(30) is False  # the commit owns the fence; nothing to extend
    committing.finish_commit()
    assert committing.deadline_monotonic == pytest.approx(clock[0] + 60)


def test_stream_outlives_a_ceiling_shorter_than_its_prompt_reading(clock):
    fence = CompressionCommitFence(total_ceiling_seconds=60)
    with compression_deadline_scope(fence):
        acc = _ChatStreamAccumulator(total_ceiling=60, host_deadline=_current_aux_stream_deadline)
        for processed in (0, 50_000, 100_000, 150_000):  # 50 s between batches, 200 s of reading
            clock[0] += 50
            acc.feed(_progress(processed))
        clock[0] += 20
        assert acc.feed(_token("summary")) is True
        assert not fence.deadline_exceeded
        clock[0] += 45  # 65 s of generation: over the ceiling
        with pytest.raises(TimeoutError, match="timed out"):
            acc.feed(_token(" more"))


def test_reading_hook_is_scoped_to_its_block(clock):
    heard = []
    with prompt_reading_hook(heard.append):
        reading = PromptReadingClock(clock[0])
        reading.tick({"processed": 0})
        clock[0] += 3
        reading.tick({"processed": 100})
    outside = PromptReadingClock(clock[0])
    outside.tick({"processed": 0})
    clock[0] += 3
    outside.tick({"processed": 100})
    assert heard == [0.0, pytest.approx(3.0)]


def test_hosts_apply_the_moved_deadline(clock):
    fence = CompressionCommitFence(total_ceiling_seconds=60)
    wait_started = clock[0]
    assert effective_ceiling(fence, 60, wait_started) == pytest.approx(60)
    fence.extend_deadline(90)
    assert effective_ceiling(fence, 60, wait_started) == pytest.approx(150)


def test_host_keeps_waiting_while_the_deadline_moves():
    fence = CompressionCommitFence(total_ceiling_seconds=2.0)
    wait_started = time.monotonic()
    future = concurrent.futures.Future()
    # Reading already pushed the deadline to 6 s; the summary lands at 3 s, past the 2 s ceiling.
    fence.extend_deadline(4.0)
    fence.touch_progress()
    threading.Timer(3.0, lambda: future.set_result(("summary", ""))).start()
    settled, result = _await_worker_within_budget(future, fence, idle=10.0, ceiling=2.0, wait_started=wait_started)
    assert settled and result == ("summary", "")

@pytest.mark.parametrize("host", ["127.0.0.1", "192.168.1.2"])
def test_only_loopback_compression_pauses_budgets_during_suspend(clock, monkeypatch, host):
    from agent import sleep_clock

    awake = [10.0]
    monkeypatch.setattr(sleep_clock, "awake_seconds", lambda: awake[0])
    fence = CompressionCommitFence(total_ceiling_seconds=600)

    def chunks():
        clock[0] += 3600
        if host == "127.0.0.1":
            assert not fence.deadline_exceeded
            assert fence.seconds_since_progress() == 0
        yield _token("first")
        clock[0] += 3610
        awake[0] += 10
        yield _progress(100)
        yield _token("last")

    client = SimpleNamespace(base_url=f"http://{host}:8080/v1", chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **kw: chunks())))
    with compression_deadline_scope(fence):
        def request():
            return auxiliary_client._create_with_progress_once(
                client, {"model": "test", "timeout": 300}, task="compression", force_stream=True)

        if host != "127.0.0.1":
            with pytest.raises(TimeoutError):
                request()
            assert fence.deadline_exceeded
            return
        assert request().choices[0].message.content == "firstlast"
    # Prompt reading and suspend must not both credit the same interval.
    assert fence.deadline_monotonic == pytest.approx(clock[0] + 600)
    clock[0] += 601
    assert fence.deadline_exceeded


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["retry", "fallback"])
async def test_async_compression_recovery_keeps_loopback_sleep_credit(clock, monkeypatch, route):
    from agent import sleep_clock

    awake = [10.0]
    monkeypatch.setattr(sleep_clock, "awake_seconds", lambda: awake[0])
    fence = CompressionCommitFence(total_ceiling_seconds=600)

    async def chunks():
        clock[0] += 3610
        awake[0] += 10
        yield _token("summary")

    async def create(**kwargs):
        assert kwargs["stream"]
        return chunks()

    client = SimpleNamespace(base_url="http://localhost:8080/v1", chat=SimpleNamespace(
        completions=SimpleNamespace(create=create)))
    messages = [{"role": "user", "content": "summarize"}]
    with (
        compression_deadline_scope(fence), auxiliary_client.aux_progress_hook(fence.touch_progress),
        auxiliary_client._relay_aux_call_scope((), {"task": "compression"}),
        patch.object(auxiliary_client, "_mark_provider_unhealthy"),
    ):
        if route == "retry":
            response = await auxiliary_client._relay_async_completion(
                client, {"model": "test", "messages": messages, "timeout": 300}, provider="custom")
        else:
            response = await auxiliary_client._call_fallback_candidate_async(
                client, "test", "custom", task="compression", messages=messages, temperature=None,
                max_tokens=None, tools=None, effective_timeout=300, effective_extra_body={},
                reasoning_config=None, classify_as="custom")
    assert response is not None
    assert response.choices[0].message.content == "summary"
    assert fence.deadline_monotonic == pytest.approx(clock[0] + 590)
