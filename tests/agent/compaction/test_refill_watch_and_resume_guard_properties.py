"""Zero-mock properties and regressions for the compaction guard lifecycle (#175334, #175918).

* **#175334**: an in-place compaction commit is not a session boundary. It flushes memory but never
  runs the context engine's session-end reset, so the rapid-refill watch (``RefillWatch``) and the
  ineffective-compaction strikes survive it; only a real boundary (``commit_memory_session``) wipes
  them. Checked on a real ``AIAgent`` and end to end through real in-place commits.
* **#175918**: a provider-proven overflow is never refused by the tripped ineffective breaker: the
  guard spends the breaker's probation probe on it (one strike dropped), so a resumed session whose
  breaker was left tripped compacts instead of ending ``compression_exhausted`` (the gateway's
  auto-reset). Elective passes keep honouring the breaker and keep the full attempt cap.
* The rapid-refill pause holds only requests that still fit: a crossing at or past the whole window
  lifts it, including a pause that crossing itself would trip, since a provider that truncates silently
  would never reject the request and start recovery.
* After an in-place commit the compressor drops its cached previous summary, so a pass that follows
  another writer's compaction summarises from that writer's newer handoff, not a stale copy.

No ``unittest.mock`` and no monkeypatching: the agent runs against a local chat-completions server
whose replies are scripted from the request itself (usage = a fixed prompt floor + bytes/4 of the
messages, a context-length 400 above the window), with real SQLite persistence and the real tools.
"""

from __future__ import annotations

import dataclasses
import json
import math
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.compaction.attempt import (
    LARGE_INPUT_FRACTION,
    MARGINAL_HEADROOM_FRACTION,
    RAPID_REFILL_CALLS,
    RAPID_REFILL_STRIKES,
    RefillWatch,
)
from agent.compaction.guard import (
    INEFFECTIVE_BREAKER_STRIKES,
    GuardSnapshot,
    Trigger,
    block_reason,
    evaluate_local,
)
from agent.compaction.policy import CompactionPolicy
from agent.compaction.session import CompactionSession

_SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_AGENT_SETTINGS = settings(
    max_examples=25, deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

_SUMMARY_TEXT = "## Goal\nKeep working on the records.\n## Progress\nRecords were reviewed.\n" + "detail " * 40


# -- a scripted provider on loopback ------------------------------------------------------------------


@dataclass
class LoopbackProvider:
    """Chat-completions server. Usage is reactive (``floor`` + bytes/4 of the request's messages); a
    prompt above ``window`` is rejected with the provider's context-length 400. Summary requests (the
    compaction summariser's prompt) get a fixed summary. ``tool_paths`` answers that many main requests
    with a ``read_file`` call each."""

    floor: int
    window: int | None = None
    tool_paths: list[str] = field(default_factory=list)
    prompts: list[Any] = field(default_factory=list)
    events: list[str] = field(default_factory=list)  # "summary" / "overflow" / "reply", in arrival order
    summary_requests: list[str] = field(default_factory=list)  # each summariser request, lower-cased
    summaries: int = 0
    overflows: int = 0

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def _send(self, code: int, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                if "messages" not in body:
                    self.send_error(404)
                    return
                provider._answer(self, body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def _answer(self, handler: Any, body: dict) -> None:
        text = json.dumps(body["messages"]).lower()
        with self._lock:
            # The compaction summariser's own request (its fixed instruction), never a chat turn.
            if "tools" not in body and "summarization agent creating a context checkpoint" in text:
                self.summaries += 1
                self.events.append("summary")
                self.summary_requests.append(text)
                prompt = 500
                message = {"role": "assistant", "content": f"SUMMARY-{self.summaries} marker.\n" + _SUMMARY_TEXT}
            else:
                prompt = self.floor + len(json.dumps(body["messages"])) // 4
                if self.window is not None and prompt > self.window:
                    self.overflows += 1
                    self.prompts.append("overflow")
                    self.events.append("overflow")
                    handler._send(400, {"error": {
                        "message": f"This model's maximum context length is {self.window} tokens. "
                                   "However, your messages resulted in more tokens.",
                        "type": "invalid_request_error", "code": "context_length_exceeded"}})
                    return
                self.prompts.append(prompt)
                self.events.append("reply")
                message = {"role": "assistant", "content": "ok"}
                if self.tool_paths and "tools" in body:  # main turn requests only, never a title request
                    path = self.tool_paths.pop(0)
                    message = {"role": "assistant", "content": None, "tool_calls": [{
                        "id": f"call_{len(self.prompts)}", "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}]}
        usage = {"prompt_tokens": prompt, "completion_tokens": 5, "total_tokens": prompt + 5}
        model = body.get("model", "m")
        if body.get("stream") is not True:
            handler._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": model,
                                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                                "usage": usage})
            return
        delta = dict(message)
        if "tool_calls" in delta:
            delta["tool_calls"] = [{**call, "index": i} for i, call in enumerate(delta["tool_calls"])]
        handler.send_response(200)
        handler.send_header("content-type", "text/event-stream")
        handler.end_headers()
        for chunk in (
            {"id": "m", "object": "chat.completion.chunk", "model": model,
             "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {"id": "m", "object": "chat.completion.chunk", "model": model,
             "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if "tool_calls" in delta else "stop"}],
             "usage": usage},
        ):
            handler.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        handler.wfile.write(b"data: [DONE]\n\n")
        handler.wfile.flush()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def provider_factory() -> Iterator[Any]:
    made: list[LoopbackProvider] = []

    def make(**kwargs: Any) -> LoopbackProvider:
        made.append(LoopbackProvider(**kwargs))
        return made[-1]

    yield make
    for p in made:
        p.close()


def _store(tmp_path: Path, sid: str, *, rows: int, chars: int) -> tuple[Any, list[dict]]:
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    db = open_persistence(profile_scope(home=tmp_path / "state"), eager=True)
    db.sessions.create(NewSession(session_id=sid, source="cli"))
    for i in range(rows):
        db.messages.append(sid, NewMessage(role="user" if i % 2 == 0 else "assistant",
                                           content=f"record {i} " + "x" * chars))
    return db, [m.as_openai_message() for m in db.messages.read_conversation(sid)]


def _agent(provider: LoopbackProvider, db: Any, sid: str, *, window: int, threshold: int,
           toolsets: list[str] | None = None, max_iterations: int = 4, prepare_ahead: bool = True) -> Any:
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url=provider.base_url, provider="custom", model="loopback-model",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=toolsets or [],
        max_iterations=max_iterations, session_id=sid, persistence=db,
    )
    agent.compression_enabled = True
    if not prepare_ahead:  # compression.prepare_ahead: false — summaries run inline, in one fixed order
        agent.context_compressor.prepared_compaction = None
    agent.context_compressor.context_length = window
    agent.context_compressor.threshold_tokens = threshold
    return agent


# -- #175918: the guard never refuses a provider-proven overflow ---------------------------------------

_CLOCK = st.floats(min_value=0.0, max_value=1e9, allow_nan=False, allow_infinity=False)


@st.composite
def _tripped_snapshots(draw: Any) -> tuple[GuardSnapshot, float, float]:
    now_mono, now_wall = draw(_CLOCK), draw(_CLOCK)
    window = draw(st.floats(min_value=1.0, max_value=3_600.0))
    snap = GuardSnapshot(
        summary_failure_cooldown_until=now_mono + draw(st.floats(min_value=-600.0, max_value=600.0)),
        structural_no_op_backoff_until=now_mono - draw(st.floats(min_value=0.0, max_value=600.0)),
        ineffective_count=draw(st.integers(INEFFECTIVE_BREAKER_STRIKES, INEFFECTIVE_BREAKER_STRIKES + 6)),
        anti_thrash_recovery_deadline=draw(st.one_of(st.just(0.0), st.floats(min_value=0.0, max_value=2e9))),
        anti_thrash_recovery_seconds=window,
        refill_tripped=draw(st.booleans()),
    )
    return snap, now_mono, now_wall


@_SETTINGS
@given(case=_tripped_snapshots())
def test_overflow_takes_the_probation_probe_whatever_the_breaker_clock(case: tuple[GuardSnapshot, float, float]) -> None:
    snap, now_mono, now_wall = case
    decision = evaluate_local(snap, now_monotonic=now_mono, now_wall=now_wall, ignore_cooldown=True)
    assert decision.allow and decision.reason is None and decision.probe_released
    # One strike dropped and the clock disarmed: a probe that proves ineffective again re-trips it.
    assert decision.new_ineffective_count == INEFFECTIVE_BREAKER_STRIKES - 1
    assert decision.new_recovery_deadline == 0.0
    assert block_reason(snap, now_monotonic=now_mono, ignore_cooldown=True) is None


@_SETTINGS
@given(case=_tripped_snapshots(), ahead=st.floats(min_value=1.0, max_value=3_600.0))
def test_elective_passes_still_honour_the_tripped_breaker(case: tuple[GuardSnapshot, float, float], ahead: float) -> None:
    snap, now_mono, now_wall = case
    snap = GuardSnapshot(
        summary_failure_cooldown_until=0.0, structural_no_op_backoff_until=0.0,
        ineffective_count=snap.ineffective_count,
        anti_thrash_recovery_deadline=now_wall + min(ahead, snap.anti_thrash_recovery_seconds),
        anti_thrash_recovery_seconds=snap.anti_thrash_recovery_seconds, refill_tripped=False,
    )
    decision = evaluate_local(snap, now_monotonic=now_mono, now_wall=now_wall)
    assert not decision.allow and decision.reason == "ineffective"
    assert block_reason(snap, now_monotonic=now_mono) == "ineffective"


@_SETTINGS
@given(case=_tripped_snapshots(), backoff=st.floats(min_value=1.0, max_value=600.0))
def test_structural_backoff_still_holds_an_overflow(case: tuple[GuardSnapshot, float, float], backoff: float) -> None:
    snap, now_mono, now_wall = case
    snap = dataclasses.replace(snap, structural_no_op_backoff_until=now_mono + backoff)
    decision = evaluate_local(snap, now_monotonic=now_mono, now_wall=now_wall, ignore_cooldown=True)
    assert not decision.allow and decision.reason.startswith("structural_backoff:")


@_SETTINGS
@given(strikes=st.integers(INEFFECTIVE_BREAKER_STRIKES, INEFFECTIVE_BREAKER_STRIKES + 4), now=_CLOCK)
def test_session_owner_applies_the_probe_then_elective_sees_one_strike(strikes: int, now: float) -> None:
    session = CompactionSession(CompactionPolicy.from_config(None, 128_000))
    session.guard_snapshot = GuardSnapshot(ineffective_count=strikes)
    assert session.evaluate_guard(Trigger.OVERFLOW, now_monotonic=now, now_wall=now).allow
    assert session.guard_snapshot.ineffective_count == INEFFECTIVE_BREAKER_STRIKES - 1
    # Not tripped any more: the next elective pass is admitted, and its verdict can re-trip the breaker.
    assert session.evaluate_guard(Trigger.PRE_API, now_monotonic=now, now_wall=now).allow


# -- the rapid-refill pause never holds a request past the whole window ----------------------------------


def _tripped_watch(threshold: int) -> RefillWatch:
    watch = RefillWatch()
    for _ in range(RAPID_REFILL_STRIKES):
        watch.note_cleared(threshold - threshold // 50, threshold)
        watch.note_reading(threshold - threshold // 60, threshold)
        watch.note_over_threshold(threshold + threshold // 100, threshold)
    assert watch.tripped
    return watch


@_SETTINGS
@given(threshold=st.integers(10_000, 500_000), extra=st.integers(0, 400_000), spare=st.integers(1, 400_000))
def test_refill_pause_lifts_only_past_the_whole_window(threshold: int, extra: int, spare: int) -> None:
    window = threshold + spare
    held = _tripped_watch(threshold)
    held.note_over_threshold(min(window - 1, threshold + extra), threshold, window)
    assert held.tripped  # still fits the window: the pause holds
    lifted = _tripped_watch(threshold)
    lifted.note_over_threshold(window + extra, threshold, window)
    assert not lifted.tripped and lifted.strikes == 0


@dataclass(frozen=True)
class _RefillRun:
    """Marginal compactions, each refilled by a small, quick crossing; the last crossing is ``final``."""

    threshold: int
    window: int
    clears: list[int]  # post-compaction readings, each marginal (under the threshold by < 10%)
    readings: list[list[int]]  # calls between each clear and its crossing (<= RAPID_REFILL_CALLS)
    crossings: list[int]  # each over the threshold by a small (non-large-input) step


def _largest_int_below(bound: float) -> int:
    return math.ceil(bound) - 1


@st.composite
def _strike_runs(draw: Any) -> _RefillRun:
    """``RAPID_REFILL_STRIKES`` scored refills whose last crossing lands at or past the whole window.
    The window is close above the threshold (within one non-large step of a marginal clear), which is
    the only shape where a small refill step can reach it."""
    threshold = draw(st.integers(10_000, 2_000_000))
    margin = _largest_int_below(threshold * MARGINAL_HEADROOM_FRACTION)  # still a marginal clear
    step = _largest_int_below(threshold * LARGE_INPUT_FRACTION)  # still refill pressure, not new input
    clears, readings, crossings = [], [], []
    top_clear = threshold - 1
    window = draw(st.integers(threshold + 1, top_clear + step))
    for i in range(RAPID_REFILL_STRIKES):
        last = i == RAPID_REFILL_STRIKES - 1
        # the final clear must leave the window within one small step
        clear = draw(st.integers(max(threshold - margin, window - step) if last else threshold - margin, top_clear))
        calls = sorted(draw(st.lists(st.integers(clear, threshold - 1), max_size=RAPID_REFILL_CALLS)))
        base = calls[-1] if calls else clear
        cross = draw(st.integers(max(window if last else threshold, base), base + step))
        clears.append(clear)
        readings.append(calls)
        crossings.append(cross)
    return _RefillRun(threshold, window, clears, readings, crossings)


def _replay(run: _RefillRun, final: int | None = None) -> RefillWatch:
    watch = RefillWatch()
    for i, (clear, calls, cross) in enumerate(zip(run.clears, run.readings, run.crossings)):
        watch.note_cleared(clear, run.threshold)
        for reading in calls:
            watch.note_reading(reading, run.threshold)
        if final is not None and i == len(run.crossings) - 1:
            cross = final
        watch.note_over_threshold(cross, run.threshold, run.window)
    return watch


@_SETTINGS
@given(run=_strike_runs())
def test_strike_that_lands_past_the_window_never_arms_the_pause(run: _RefillRun) -> None:
    """The crossing that books the trip-making strike is itself at or past the whole window: the
    request can no longer be sent as is, so the watch must not leave a fresh pause armed for it."""
    assert run.crossings[-1] >= run.window
    watch = _replay(run)
    assert not watch.tripped and watch.strikes == 0
    # Control: the same history one token inside the window (still sendable) does trip the pause, so
    # the generator really reaches the trip-making strike.
    held = _replay(run, final=run.window - 1)
    assert held.tripped and held.strikes == RAPID_REFILL_STRIKES


# Shares of the threshold, weighted toward the marginal band and small refill steps where strikes are booked.
_MARGINAL = st.floats(min_value=0.905, max_value=0.9999)
_UNDER = st.one_of(_MARGINAL, _MARGINAL, _MARGINAL, st.floats(min_value=0.3, max_value=0.9))
_SMALL_STEP = st.floats(min_value=1.0, max_value=1.14)
_OVER = st.one_of(_SMALL_STEP, _SMALL_STEP, _SMALL_STEP, st.floats(min_value=1.0, max_value=2.0))
# One compaction cycle as the compressor drives it: a verdict (cleared at a share, or not cleared), provider
# readings, then one or more threshold crossings (later ones find the watch already scored).
_CYCLES = st.lists(st.tuples(
    st.one_of(_UNDER, _UNDER, _UNDER, st.none()), st.lists(_UNDER, max_size=2), st.lists(_OVER, min_size=1, max_size=2),
), min_size=RAPID_REFILL_STRIKES, max_size=12)


@_SETTINGS
@given(threshold=st.integers(10_000, 2_000_000), spare=st.floats(min_value=0.001, max_value=0.12), cycles=_CYCLES)
def test_no_crossing_at_or_past_the_window_leaves_the_pause_tripped(
    threshold: int, spare: float, cycles: list[tuple[float | None, list[float], list[float]]],
) -> None:
    """Any run of compaction verdicts, readings and crossings: after a crossing at or past the whole
    window the pause is off (an earlier trip or a fresh one); inside the window it may hold."""
    window = threshold + max(1, int(threshold * spare))
    watch = RefillWatch()
    for cleared, readings, crossings in cycles:
        if cleared is None:
            watch.note_not_cleared()
        else:
            watch.note_cleared(min(int(threshold * cleared), threshold - 1), threshold)
        for share in readings:
            watch.note_reading(min(int(threshold * share), threshold - 1), threshold)
        for share in crossings:
            tokens = max(int(threshold * share), threshold)
            watch.note_over_threshold(tokens, threshold, window)
            if tokens >= window:
                assert not watch.tripped  # earlier strikes may stand; the pause never does


def test_compressor_admits_a_trip_making_crossing_past_the_window(tmp_path: Path) -> None:
    """Through the real compressor (``should_compress_info`` passes ``context_length``): two marginal
    refills, then a third whose small crossing is already past the window. That crossing must be
    admitted to compaction, not refused as ``rapid_refill``; the same crossing inside the window is."""
    window, threshold = 128_000, 120_000
    clear, inside, past = threshold - 1_000, threshold + 1_000, window + 500
    provider = LoopbackProvider(floor=1_000)
    db, _ = _store(tmp_path, "trip", rows=2, chars=10)
    agent = _agent(provider, db, "trip", window=window, threshold=threshold)
    try:
        cc = agent.context_compressor
        verdicts = []
        for final in (inside, past):
            cc._refill_watch.reset()
            for cross in (inside, inside, final):
                cc.record_completed_compaction()
                cc.update_from_response({"prompt_tokens": clear})
                cc.update_from_response({"prompt_tokens": cross})
                verdict = cc.should_compress_info(cross)
            verdicts.append((verdict, cc._refill_watch.tripped))
        assert verdicts == [((False, "rapid_refill"), True), ((True, None), False)]
    finally:
        agent.close()
        db.close()
        provider.close()


# -- #175334: flushing memory for a compaction keeps the guard latches; a session end wipes them -------


def _drive_marginal_refills(cc: Any, cycles: int) -> None:
    """Real RefillWatch bookkeeping: a completed compaction, a reading barely under the threshold,
    then a small step back over it (scored by the next threshold crossing)."""
    t = cc.threshold_tokens
    for _ in range(cycles):
        cc.record_completed_compaction()
        cc.update_from_response({"prompt_tokens": t - t // 50})
        cc.update_from_response({"prompt_tokens": t + t // 100})
        cc.should_compress(t + t // 100)


@_AGENT_SETTINGS
@given(refills=st.integers(0, RAPID_REFILL_STRIKES - 1), rejections=st.integers(0, 3))
def test_memory_flush_keeps_latches_and_session_end_wipes_them(refills: int, rejections: int) -> None:
    # Each example gets its own store and agent: no saved state crosses generated draws.
    with tempfile.TemporaryDirectory(prefix="refill-latches-") as home:
        provider = LoopbackProvider(floor=1_000)
        db, history = _store(Path(home), "latches", rows=4, chars=100)
        agent = _agent(provider, db, "latches", window=128_000, threshold=40_000)
        try:
            cc = agent.context_compressor
            _drive_marginal_refills(cc, refills)
            for _ in range(rejections):
                cc.record_rejected_compaction()
            watch, strikes, count = cc._refill_watch, cc._refill_watch.strikes, cc._ineffective_compression_count
            assert (strikes, count) == (refills, rejections)
            agent.flush_memory_session(history)
            assert cc._refill_watch is watch and watch.strikes == strikes
            assert cc._ineffective_compression_count == count
            agent.commit_memory_session(history)
            assert cc._refill_watch.strikes == 0 and not cc._refill_watch.tripped
            assert cc._ineffective_compression_count == 0
        finally:
            agent.close()
            db.close()
            provider.close()


# -- end to end through real compactions ---------------------------------------------------------------


def test_marginal_refills_trip_the_pause_through_real_in_place_commits(tmp_path: Path, provider_factory: Any) -> None:
    """#175334: every summary lands just under the threshold and refills within two calls. Three in a
    row must trip the rapid-refill pause; on the broken lifecycle each commit erased the strike."""
    provider = provider_factory(floor=20_000)
    db, history = _store(tmp_path, "refill", rows=16, chars=4_000)
    agent = _agent(provider, db, "refill", window=128_000, threshold=40_000)
    trip_turn, summaries_at_trip = None, 0
    for turn in range(14):
        result = agent.run_conversation(f"turn {turn}: continue " + "y" * 6_000, conversation_history=history)
        assert result.get("completed"), result.get("error")
        history = result["messages"]
        if trip_turn is None and agent.context_compressor._refill_watch.tripped:
            trip_turn, summaries_at_trip = turn, provider.summaries
    assert trip_turn is not None, f"no pause after {provider.summaries} summaries: {provider.prompts}"
    assert provider.summaries == summaries_at_trip, "an elective summary ran after the pause tripped"


def test_resumed_session_with_tripped_breaker_recovers_from_overflow(tmp_path: Path, provider_factory: Any) -> None:
    """#175918: a resumed session left with a tripped breaker and no usage anchor defers its rough
    preflight; the provider rejects the request; recovery compacts and the turn completes."""
    provider = provider_factory(floor=8_000, window=64_000)
    db, history = _store(tmp_path, "resume", rows=40, chars=6_000)
    db.lineage.set_compression_ineffective_count("resume", INEFFECTIVE_BREAKER_STRIKES)
    agent = _agent(provider, db, "resume", window=64_000, threshold=40_000)
    assert agent.context_compressor._ineffective_compression_count == INEFFECTIVE_BREAKER_STRIKES
    result = agent.run_conversation("continue the review", conversation_history=history)
    events = provider.events
    assert "overflow" in events and "summary" in events[events.index("overflow"):], events
    assert result.get("completed") and not result.get("compression_exhausted"), result.get("final_response")


def test_overflow_defers_while_another_compressor_owns_the_probe(tmp_path: Path, provider_factory: Any) -> None:
    provider = provider_factory(floor=8_000, window=64_000)
    db, history = _store(tmp_path, "busy", rows=40, chars=6_000)
    db.lineage.set_compression_ineffective_count("busy", INEFFECTIVE_BREAKER_STRIKES)
    claim = db.lineage.claim_compression_recovery_probe(
        "busy", now=time.time(), recovery_seconds=900, bypass_deadline=True,
    )
    agent = _agent(provider, db, "busy", window=64_000, threshold=40_000)
    result = agent.run_conversation("continue the review", conversation_history=history)
    assert "overflow" in provider.events and "summary" not in provider.events
    assert result.get("compression_deferred") and not result.get("compression_exhausted")
    assert db.lineage.get_compression_breaker_state("busy")["probe_token"] == claim["probe_token"]


def test_overflow_after_elective_passes_still_gets_a_recovery_pass(tmp_path: Path, provider_factory: Any) -> None:
    """#175918 (fresh session): tool results refill a session whose prompt floor keeps each summary over
    the threshold; after the elective passes, the provider rejects the next request. The rejection must
    be answered by a recovery pass, never by compression_exhausted with nothing tried."""
    files = []
    for k in range(3):
        f = tmp_path / f"big_{k}.txt"
        f.write_text("\n".join(f"file {k} line {i} " + "z" * 64 for i in range(40_000 // 78)))
        files.append(str(f))
    provider = provider_factory(floor=34_000, window=64_000)
    db, history = _store(tmp_path, "budget", rows=12, chars=6_000)
    agent = _agent(provider, db, "budget", window=64_000, threshold=40_000, toolsets=["file"], max_iterations=7,
                   prepare_ahead=False)
    first = agent.run_conversation("hello", conversation_history=history)
    provider.tool_paths[:] = files
    provider.events.clear()
    result = agent.run_conversation("read the big files and report", conversation_history=first["messages"])
    events = provider.events
    assert "overflow" in events, provider.prompts
    if result.get("compression_exhausted"):
        # Ending the turn this way is only allowed after a recovery pass ran and the request still did not fit.
        first_overflow = events.index("overflow")
        assert "summary" in events[first_overflow:] and events.count("overflow") >= 2, events
    else:
        assert result.get("completed"), (events, result.get("final_response"))


def test_pass_after_another_writer_summarises_from_its_newer_handoff(tmp_path: Path, provider_factory: Any) -> None:
    """Two agents on one session (separate store handles): A compacts, B compacts, A compacts again. A's
    third pass must carry B's summary forward; a summary cached in A since its own first pass must not
    replace it. Each summary the provider writes is numbered (SUMMARY-n)."""
    from persistence.conversation.messages import NewMessage
    from persistence_assembly import open_persistence, profile_scope

    provider = provider_factory(floor=1_000)
    db_a, _ = _store(tmp_path, "shared", rows=16, chars=4_000)
    db_b = open_persistence(profile_scope(home=tmp_path / "state"), eager=True)
    agent_a = _agent(provider, db_a, "shared", window=128_000, threshold=10_000, prepare_ahead=False)
    agent_b = _agent(provider, db_b, "shared", window=128_000, threshold=10_000, prepare_ahead=False)

    def grow(db: Any, start: int) -> None:
        for i in range(start, start + 12):
            db.messages.append("shared", NewMessage(role="user" if i % 2 == 0 else "assistant",
                                                    content=f"later record {i} " + "w" * 4_000))

    def compact(agent: Any, db: Any) -> None:
        rows = [m.as_openai_message() for m in db.messages.read_conversation("shared")]
        before = provider.summaries
        agent._compress_context(rows, "sys", approx_tokens=60_000, task_id="t", trigger="turn_start_threshold")
        assert provider.summaries == before + 1, provider.events

    try:
        compact(agent_a, db_a)
        grow(db_b, 100)
        compact(agent_b, db_b)
        grow(db_a, 200)
        compact(agent_a, db_a)
        third = provider.summary_requests[-1]
        assert "summary-2 marker" in third, "A's third pass lost B's newer summary"
        stored = json.dumps([m.as_openai_message() for m in db_a.messages.read_conversation("shared")])
        assert "SUMMARY-3 marker" in stored
    finally:
        agent_b.close()
        db_b.close()