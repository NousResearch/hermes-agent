"""Hypothesis property tests for the compression host-timeout module (zero mocks)."""

from __future__ import annotations

import concurrent.futures
import functools
import threading
import time
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import agent.compaction.conversation_compression as facade
from agent.compaction.persistence import locks as timeout_mod
from agent.compaction.persistence.locks import (
    CompressionCommitFence,
    STALL_INTERRUPTED_FAILURE_CLASS,
    _await_in_flight_commit,
    _cancel_or_join_worker,
    _join_cancelled_worker,
    _run_pinned_compression_retry,
    _stall_source_fingerprint,
    compression_attempt_stalled,
    context_compression_timed_out,
    mark_context_compression_timed_out,
    reset_context_compression_timeout_outcome,
    run_compress_context_with_progress_timeout,
)


@functools.cache
def _built_in_compressor():
    """A real ``ContextCompressor`` (its summary model is read only off an engine exposing ``EngineSizing``)."""
    from agent.compaction.context_compressor import ContextCompressor

    return ContextCompressor("main-model", config_context_length=200_000, quiet_mode=True)


class _Clock:
    """A settable monotonic clock for a real fence."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class _SlotAgent:
    """An agent double without ``__dict__``: the timeout outcome falls back to the attribute mirror."""

    __slots__ = ("_last_compression_timed_out",)


def test_facade_reexports_the_moved_names():
    for name in (
        "run_compress_context_with_progress_timeout", "compression_attempt_stalled", "_await_worker_within_budget",
        "_retry_compression_on_fallback_chain", "resolve_compression_fallback_route", "_get_compress_timeout_executor",
        "context_compression_timed_out", "mark_context_compression_timed_out", "STALL_INTERRUPTED_FAILURE_CLASS",
    ):
        assert getattr(facade, name) is getattr(timeout_mod, name)
    assert facade._COMPRESS_EXECUTOR_MAX_WORKERS == timeout_mod._COMPRESS_EXECUTOR_MAX_WORKERS


@given(
    idle=st.floats(min_value=2.0, max_value=10_000.0, allow_nan=False),
    margin=st.floats(min_value=1.0, max_value=10_000.0, allow_nan=False),
    stalled=st.booleans(),
)
def test_unfenced_attempt_is_stalled_exactly_past_the_idle_window(idle, margin, stalled):
    elapsed = idle + margin if stalled else max(idle - margin, 0.0) * 0.5
    started_at = time.monotonic() - elapsed
    assert compression_attempt_stalled(commit_fence=None, started_at=started_at, idle_timeout_seconds=idle) is stalled


@given(idle=st.one_of(st.floats(max_value=0.0, allow_nan=False), st.text(max_size=8).filter(lambda s: not _is_float(s))))
def test_non_positive_or_unparseable_idle_never_counts_as_a_stall(idle):
    assert compression_attempt_stalled(commit_fence=None, started_at=0.0, idle_timeout_seconds=idle) is False


def _is_float(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


@given(
    idle=st.floats(min_value=0.5, max_value=3600.0, allow_nan=False),
    silence=st.floats(min_value=0.0, max_value=7200.0, allow_nan=False),
)
def test_fenced_attempt_stalls_on_silence_since_last_progress(idle, silence):
    clock = _Clock()
    fence = CompressionCommitFence(monotonic=clock)
    fence.touch_progress()
    clock.now += silence
    # Started long ago: the fence's last progress, not the attempt start, decides.
    stalled = compression_attempt_stalled(commit_fence=fence, started_at=0.0, idle_timeout_seconds=idle)
    assert stalled is (fence.seconds_since_progress() >= idle)


@given(
    messages=st.one_of(st.none(), st.lists(st.just({"role": "user"}), max_size=30)),
    tokens=st.one_of(st.none(), st.integers(min_value=0, max_value=10**7)),
    model=st.text(alphabet="abcxyz-/.0123456789", max_size=20),
)
def test_stall_fingerprint_names_source_size_and_strategy(messages, tokens, model):
    compressor = _built_in_compressor()
    compressor.summary_model = model or None
    agent = SimpleNamespace(context_compressor=compressor, model="main-model")
    fingerprint = _stall_source_fingerprint(agent, messages, tokens)
    n = len(messages) if isinstance(messages, list) else 0
    assert fingerprint == f"msgs={n}:tokens={tokens or 0}:model={model or 'main-model'}"
    assert STALL_INTERRUPTED_FAILURE_CLASS == "stall_interrupted"


@given(outcome=st.sampled_from(["value", "error", "cancelled"]), grace=st.one_of(st.floats(0, 1), st.text(max_size=4)))
def test_settled_or_never_started_worker_always_joins(outcome, grace):
    future: concurrent.futures.Future = concurrent.futures.Future()
    if outcome == "value":
        future.set_result(([], "prompt"))
    elif outcome == "error":
        future.set_exception(RuntimeError("worker failed"))
    else:
        future.cancel()
    assert _join_cancelled_worker(future, grace) is True


@given(grace=st.one_of(st.floats(max_value=0.0, allow_nan=False), st.just("bogus"), st.none()))
def test_running_worker_with_no_grace_is_reported_orphaned(grace):
    future: concurrent.futures.Future = concurrent.futures.Future()
    future.set_running_or_notify_cancel()
    assert _join_cancelled_worker(future, grace) is False


@given(result=st.tuples(st.lists(st.integers(), max_size=5), st.text(max_size=10)))
def test_settled_commit_returns_the_worker_result(result):
    future: concurrent.futures.Future = concurrent.futures.Future()
    future.set_result(result)
    assert _await_in_flight_commit(future, ceiling=1.0, wait_started=time.monotonic(), on_commit_overrun=None) == result


def test_cancel_wins_before_commit_and_yields_to_an_admitted_commit():
    fresh = CompressionCommitFence()
    assert _cancel_or_join_worker(fresh) is True and fresh.is_cancelled
    committing = CompressionCommitFence()
    assert committing.begin_commit() is True
    try:
        assert _cancel_or_join_worker(committing) is False
    finally:
        committing.finish_commit()


@given(writes=st.lists(st.booleans(), min_size=1, max_size=12))
def test_timeout_outcome_reads_this_threads_last_write(writes):
    agent = SimpleNamespace()
    for timed_out in writes:
        (mark_context_compression_timed_out if timed_out else reset_context_compression_timeout_outcome)(agent)
    assert context_compression_timed_out(agent) is writes[-1]
    assert agent._last_compression_timed_out is writes[-1]

    seen: dict[str, bool] = {}

    def other_thread():
        seen["before"] = context_compression_timed_out(agent)
        mark_context_compression_timed_out(agent)

    worker = threading.Thread(target=other_thread)
    worker.start()
    worker.join()
    # Another thread's write never leaks into this thread's outcome.
    assert seen["before"] is False
    assert context_compression_timed_out(agent) is writes[-1]


@given(writes=st.lists(st.booleans(), min_size=1, max_size=6))
def test_timeout_outcome_falls_back_to_the_mirror_without_vars(writes):
    agent = _SlotAgent()
    for timed_out in writes:
        (mark_context_compression_timed_out if timed_out else reset_context_compression_timeout_outcome)(agent)
    assert context_compression_timed_out(agent) is writes[-1]


@given(idle=st.floats(max_value=0.0, allow_nan=False))
def test_progress_timeout_refuses_a_disabled_idle_budget(idle):
    with pytest.raises(ValueError):
        run_compress_context_with_progress_timeout(
            worker=lambda fence: ([], ""), messages=[], system_prompt_fallback="", idle_timeout_seconds=idle,
            total_ceiling_seconds=10.0,
        )


@settings(max_examples=15, deadline=None)
@given(contents=st.lists(st.text(max_size=20), max_size=6), prompt=st.text(max_size=20))
def test_progress_timeout_hands_back_a_settled_worker_result_and_frees_its_slot(contents, prompt):
    messages = [{"role": "user", "content": text} for text in contents]
    compressed = [{"role": "user", "content": "summary"}]
    result = run_compress_context_with_progress_timeout(
        worker=lambda fence: (compressed, prompt), messages=messages, system_prompt_fallback="fallback",
        idle_timeout_seconds=30.0, total_ceiling_seconds=60.0, stall_fallback=False,
    )
    assert result == (compressed, prompt)
    deadline = time.monotonic() + 5
    while facade._compress_admitted_count and time.monotonic() < deadline:
        time.sleep(0.01)
    assert facade._compress_admitted_count == 0


@given(overdue=st.floats(min_value=0.001, max_value=1000.0, allow_nan=False))
def test_summary_route_retry_is_skipped_once_the_shared_budget_is_spent(overdue):
    ran: list[bool] = []
    route = {"label": "fallback_chain[0](p)", "model": "m", "timeout": None}
    recovered = _run_pinned_compression_retry(
        route, worker=lambda fence: (ran.append(True), ([], ""))[1], messages=[], system_prompt_fallback="",
        idle_timeout_seconds=5.0, total_ceiling_seconds=10.0, precommit_deadline_monotonic=time.monotonic() - overdue,
        on_commit_overrun=None, on_timeout_cause=None, telemetry_agent=None, new_fence=None,
    )
    assert recovered is None and ran == []
