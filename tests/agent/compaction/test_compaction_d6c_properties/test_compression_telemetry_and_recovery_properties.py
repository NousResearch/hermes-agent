"""Zero-mock Hypothesis properties: compression attempt telemetry, the repeated-compression warning and read-side recovery."""

# == Group D: compression attempt telemetry, repeated-compression warning, read-side recovery ==
#
# Replaces tests/agent/test_compression_attempt_telemetry.py, tests/agent/test_compression_count_warning.py and
# tests/agent/test_compression_read_side_recovery.py with zero-mock properties.
#
# Everything is real: ``AIAgent`` built against the loopback ``FakeLLMServer`` (routed by ``write_hermes_home``),
# its own ``ContextCompressor``, SQLite stores opened with ``open_persistence`` in a fresh ``TemporaryDirectory``
# per example, the shared-metrics store (collection switched on in the profile's ``config.yaml`` and drained with
# ``shutdown_runtimes``), and the attempt-telemetry log line read by a real ``logging.Handler``.
#
# Stand-ins, each at a process/network boundary:
# * ``FakeLLMServer`` answers the auxiliary summary call (scripted ``Text``; ``Error(404)`` for a real failed
#   summary; a responder that blocks until released for a stalled summary call).
# * A competing compression holder is a second real claim on the store's lock table; an "older build" rotation
#   is written with the store's own ``publish_compression_child``.
#
# Properties:
# 1. A committed attempt logs exactly one complete, content-free record (identity, trigger, budgets, aux call and
#    phase timings, ``summary_output_chars == len(published body)``) and counts exactly one shared metric.
# 2. ``summary_output_chars`` follows each published (augmented) body in characters, and resets to None with
#    ``fallback_used`` when the summary call fails.
# 3. The emitted summary size follows attempt publication: omitted for a rollback or when a newer attempt owns the
#    record, otherwise the body length (0 for empty, None for none).
# 4. Aux phase timings are copied verbatim and never carry prompt content.
# 5. A transcript whose compressible region is one atomic tool round is a structural no-op: unchanged, no summary
#    call, logged ``aborted/no_compressible_window`` and counted ``skipped`` once.
# 6. A generic caller verdict defers to this attempt's recorded failure class; a specific verdict or a previous
#    attempt's class does not.
# 7. An in-place commit under the progress-timeout runner keeps every seeded field (``in_place_committed``).
# 8. A call stopped at the cooldown gate or by a live competing lock leaves the running attempt's record alone and
#    logs its own; only the lock sit-out sets the skip flag.
# 9. An attempt unwinding after a newer one started logs its own id, session and trigger.
# 10. From the second compaction on, every compaction warns "compressed N times" once, as a ``warn`` status that
#     is never compaction progress, and stores it for late replay; earlier ones never warn.
# 11. Read-side recovery of a session an older build rotated: a turn adopts the live continuation's transcript,
#     compaction under the lease adopts it without summarizing, a closed parent without a continuation sits out,
#     an orphan is reopened unless a compression lease is live, and an open session is left alone.

import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from hypothesis import Phase, given, settings
from hypothesis import strategies as st

from agent.auxiliary_client import _reset_aux_unhealthy_cache
from agent.compaction.conversation_compression import (
    CompressionCommitFence,
    _emit_aborted_attempt_telemetry,
    compaction_status_kind,
    compress_context,
    recover_rotated_compression_session,
    run_compress_context_with_progress_timeout,
)
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.ui.telemetry import _emit_compression_attempt_telemetry
from hermes_cli.observability.relay_shared_metrics import shutdown_runtimes
from hermes_cli.observability.shared_metrics import SharedMetricsStore
from hermes_cli.observability.shared_metrics_contract import COMPRESSION_METRIC
from persistence import CompressionClosed
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text, write_hermes_home
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

_d_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_d_TELEMETRY_LOGGER = "agent.compaction.conversation_compression"
_d_TELEMETRY_PREFIX = "context compression attempt telemetry: "
_d_SECRET = "TOPSECRETTRANSCRIPT"
_d_PHASE_KEYS = ("queue_wait_ms", "prompt_build_ms", "time_to_first_progress_ms", "summary_generation_ms", "commit_ms")


@pytest.fixture(scope="module")
def d_llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


# -- harness ---------------------------------------------------------------------------------------------------


@contextmanager
def _d_profile(llm: FakeLLMServer, *, metrics: bool = False) -> Iterator[Path]:
    """Route the profile to the loopback and reset per-example loopback/aux state.

    With ``metrics`` the example gets a fresh profile home with shared metrics switched on, so it also gets its
    own shared-metrics runtime and store (counts are then exactly this example's)."""
    outer = os.environ["HERMES_HOME"]
    with tempfile.TemporaryDirectory(prefix="d6c-d-home-", dir=outer) as tmp:
        home = Path(tmp) if metrics else Path(outer)
        write_hermes_home(home, llm.base_url)
        if metrics:
            cfg = home / "config.yaml"
            cfg.write_text(cfg.read_text(encoding="utf-8").replace("    enabled: false", "    enabled: true"),
                           encoding="utf-8")
        os.environ["HERMES_HOME"] = str(home)
        llm.reset()
        _reset_aux_unhealthy_cache()
        try:
            yield home
        finally:
            if metrics:
                shutdown_runtimes()
            os.environ["HERMES_HOME"] = outer


class _d_TelemetryTap(logging.Handler):
    """A real handler collecting the attempt-telemetry JSON payloads."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.payloads: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if _d_TELEMETRY_PREFIX in message:
            self.payloads.append(json.loads(message.split(_d_TELEMETRY_PREFIX, 1)[1]))


@contextmanager
def _d_tap() -> Iterator[_d_TelemetryTap]:
    logger = logging.getLogger(_d_TELEMETRY_LOGGER)
    tap, level = _d_TelemetryTap(), logger.level
    logger.addHandler(tap)
    logger.setLevel(logging.INFO)
    try:
        yield tap
    finally:
        logger.removeHandler(tap)
        logger.setLevel(level)


def _d_new_agent(llm: FakeLLMServer, session_id: str, store: Any = None) -> Any:
    return AIAgent(
        base_url=llm.base_url, api_key="sk-fake-d", provider="custom", model="fake-model", quiet_mode=True,
        skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"], session_id=session_id,
        persistence=store,
    )


def _d_compressor(llm: FakeLLMServer) -> ContextCompressor:
    """A standalone real compressor whose summary calls go to the loopback."""
    compressor = ContextCompressor(
        model="fake-model", provider="custom", base_url=llm.base_url, api_key="sk-fake-d", threshold_percent=0.50,
        quiet_mode=True, config_context_length=100_000,
    )
    compressor.tail_token_budget = 10
    return compressor


@contextmanager
def _d_store() -> Iterator[Any]:
    with tempfile.TemporaryDirectory(prefix="d6c-d-store-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            yield store
        finally:
            store.close()


def _d_metric_counts() -> dict[tuple[tuple[str, str], ...], int]:
    """Drain the shared-metrics subscriber, then read the profile store's compression counters."""
    shutdown_runtimes()
    return {
        tuple(sorted(row["dimensions"].items())): row["value"]
        for row in SharedMetricsStore().counter_snapshot() if row["metric_name"] == COMPRESSION_METRIC
    }


def _d_metric_rows() -> list[dict[str, str]]:
    """Every compression count the (fresh) profile recorded, one entry per increment."""
    return [dict(dims) for dims, value in sorted(_d_metric_counts().items()) for _ in range(value)]


_d_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=3, max_size=40)


@st.composite
def _d_transcripts(draw: st.DrawFn, min_pairs: int = 8, max_pairs: int = 12) -> list[dict[str, Any]]:
    """A system prompt plus completed exchanges, each row carrying the secret sentinel and a file path."""
    pairs = draw(st.lists(st.tuples(_d_WORD, _d_WORD), min_size=min_pairs, max_size=max_pairs))
    rows: list[dict[str, Any]] = [{"role": "system", "content": "system prompt"}]
    for i, (ask, answer) in enumerate(pairs):
        rows.append({"role": "user", "content": f"user message {i} {ask} {_d_SECRET} inspect agent/example.py"})
        rows.append({"role": "assistant", "content": f"assistant reply {i} {answer} {_d_SECRET}"})
    return rows


# A summary body with a marker that must never reach telemetry; non-ASCII so chars != utf-8 bytes.
_d_SUMMARIES = st.builds(
    lambda word, tail: f"SUMMARYMARK {word} {tail}",
    _d_WORD, st.sampled_from(["摘要🙂é", "日本語", "naïve café", "∑ résumé"]),
)


# -- 1. committed attempt: complete, content-free record, one shared metric ------------------------------------


@pytest.mark.parametrize("force", [False, True], ids=["auto", "manual"])
@settings(max_examples=1, deadline=None, phases=_d_PHASES)
@given(messages=_d_transcripts(), summary=_d_SUMMARIES,
       fill=st.integers(min_value=96_000, max_value=115_199))
def test_d_committed_attempt_logs_one_complete_content_free_record_and_one_metric(
    d_llm, messages, summary, force, fill,
):
    with _d_profile(d_llm, metrics=True):
        agent = _d_new_agent(d_llm, "session-telemetry-d")
        compressor = agent.context_compressor
        compressor.tail_token_budget = 10
        d_llm.push_aux(Text(summary))
        try:
            with _d_tap() as tap:
                compressed, prompt = compress_context(agent, messages, "system prompt", approx_tokens=fill, force=force)
            body = compressor._previous_summary
        finally:
            agent.close()

        assert isinstance(prompt, str) and len(compressed) < len(messages)
        [payload] = tap.payloads
        trigger = "manual" if force else "auto"
        assert payload["event"] == "compression_attempt" and payload["attempt_id"]
        assert (payload["session_id"], payload["trigger_source"], payload["main_model"]) == (
            "session-telemetry-d", trigger, "fake-model")
        assert payload["main_context_limit"] == compressor.context_length
        assert payload["current_estimated_tokens"] == fill
        assert payload["effective_threshold"] == compressor.threshold_tokens
        assert None not in (payload["protected_head_tokens"], payload["protected_tail_tokens"],
                            payload["middle_window_tokens"], payload["aux_prompt_tokens"])
        assert payload["chunking"] is False and payload["chunk_count"] in {0, 1}
        assert (payload["commit_status"], payload["split_status"], payload["fallback_used"]) == (
            "committed", "not_applicable", False)
        assert all(isinstance(payload[k], int) for k in ("total_duration_ms", "aux_call_duration_ms", *_d_PHASE_KEYS))
        assert payload["summary_output_chars"] == len(body)
        assert payload["aux_output_reservation"] is None
        assert payload["aux_provider"] and payload["aux_model"]
        raw = json.dumps(payload, ensure_ascii=False)
        for content in (_d_SECRET, "SUMMARYMARK", "user message", "assistant reply", summary):
            assert content not in raw
        assert _d_metric_rows() == [
            {"trigger": trigger, "outcome": "success", "context_fill_bucket": "75_to_90", "failure_class": "none"}]


# -- 2. summary_output_chars across consecutive compactions ----------------------------------------------------

_d_FAIL = "<summary call fails>"


@settings(max_examples=2, deadline=None, phases=_d_PHASES)
@given(published=st.lists(_d_SUMMARIES, min_size=1, max_size=3), base=_d_transcripts(min_pairs=8, max_pairs=9))
def test_d_summary_output_chars_tracks_each_published_body_and_resets_on_failure(d_llm, published, base):
    # A failed summary arms the compressor's failure cooldown, so the failing call is always the last step.
    steps = [*published, _d_FAIL]
    with _d_profile(d_llm):
        compressor = _d_compressor(d_llm)
        compressor._session_id = "telemetry-sequence-d"
        messages = list(base)
        try:
            for raw in steps:
                d_llm.reset()
                if raw == _d_FAIL:
                    d_llm.set_aux_responder(lambda _req: Error(404, "model not found"))
                else:
                    d_llm.push_aux(Text(raw))
                messages = compressor.compress(messages, force=True)
                telemetry = compressor._last_compression_telemetry
                if raw == _d_FAIL:
                    assert compressor._last_summary_fallback_used
                    assert telemetry["summary_output_chars"] is None
                else:
                    # The published body is the aux text augmented with anchors and a recovery hint.
                    body = compressor._previous_summary
                    assert raw in body and "agent/example.py" in body and "session_search(" in body
                    assert any(compressor._with_summary_prefix(body) in str(m["content"]) for m in messages)
                    assert telemetry["summary_output_chars"] == len(body) != len(body.encode("utf-8"))
                    assert raw not in json.dumps(telemetry, ensure_ascii=False)
                messages.extend(base[1:])
        finally:
            d_llm.set_aux_responder(None)


# -- 3. summary size follows attempt publication ---------------------------------------------------------------

# Every (status, history rewritten) cell x newer-attempt x body kind; Hypothesis draws the body texts.
_d_PUBLICATION_CELLS = [
    (status, rewritten, newer, kind)
    for status, rewritten in (("aborted", False), ("aborted", True), ("committed", True))
    for newer in (False, True) for kind in ("none", "empty", "text")
]


@settings(max_examples=2, deadline=None, phases=_d_PHASES)
@given(texts=st.lists(st.text(min_size=1, max_size=60), min_size=len(_d_PUBLICATION_CELLS),
                      max_size=len(_d_PUBLICATION_CELLS)))
def test_d_emitted_summary_size_follows_attempt_publication(d_llm, texts):
    with _d_profile(d_llm):
        agent = _d_new_agent(d_llm, "publication-d")
        compressor = agent.context_compressor
        try:
            for (status, rewritten, newer, kind), text in zip(_d_PUBLICATION_CELLS, texts, strict=True):
                body = {"none": None, "empty": "", "text": text}[kind]
                attempt = compressor._begin_compression_telemetry(current_tokens=75_000)
                seed = {"attempt_id": attempt["attempt_id"], "session_id": attempt["session_id"]}
                if body is not None:
                    compressor._record_summary_success(body)
                if newer:
                    compressor._begin_compression_telemetry(current_tokens=75_000)
                    compressor._record_summary_success("newer body")
                with _d_tap() as tap:
                    _emit_compression_attempt_telemetry(
                        agent, started_at=time.monotonic(), commit_status=status,
                        split_status="failed_not_indexed" if status == "aborted" and rewritten else "not_applicable",
                        attempt_seed=seed, history_rewritten=rewritten,
                    )
                [payload] = tap.payloads
                assert payload["attempt_id"] == seed["attempt_id"]
                published = not newer and rewritten
                expected = (None if body is None else len(body)) if published else "omitted"
                assert payload.get("summary_output_chars", "omitted") == expected
        finally:
            agent.close()


# -- 4. aux phase timings ----------------------------------------------------------------------------------------


@settings(max_examples=25, deadline=None, phases=_d_PHASES)
@given(
    timings=st.fixed_dictionaries({k: st.integers(min_value=0, max_value=10**6) for k in _d_PHASE_KEYS}),
    max_tokens=st.integers(min_value=1, max_value=10_000), duration=st.integers(min_value=0, max_value=10**6),
    secret=_d_WORD,
)
def test_d_aux_phase_timings_are_copied_verbatim_without_content(d_llm, timings, max_tokens, duration, secret):
    compressor = _d_compressor(d_llm)
    compressor._begin_compression_telemetry(current_tokens=75_000)
    compressor._record_aux_compression_call(
        prompt_messages=[{"role": "user", "content": f"{_d_SECRET} {secret}"}], max_tokens=max_tokens,
        duration_ms=duration, aux_provider="ollama", aux_model="qwen3:8b", phase_timings=dict(timings),
    )
    payload = compressor._last_compression_telemetry
    assert {k: payload[k] for k in _d_PHASE_KEYS} == timings
    assert _d_SECRET not in json.dumps(payload)


# -- 5. structural no-op ---------------------------------------------------------------------------------------


@settings(max_examples=2, deadline=None, phases=_d_PHASES)
@given(calls=st.integers(min_value=8, max_value=14), ask=_d_WORD, results=st.lists(_d_WORD, min_size=14, max_size=14),
       fill=st.integers(min_value=96_000, max_value=115_199))
def test_d_one_atomic_tool_round_is_a_counted_skipped_structural_no_op(d_llm, calls, ask, results, fill):
    with _d_profile(d_llm, metrics=True):
        ids = [f"call_{j}" for j in range(calls)]
        messages = [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": f"do it: {ask}"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": i, "type": "function", "function": {"name": "todo", "arguments": "{}"}} for i in ids]},
            *[{"role": "tool", "tool_call_id": i, "content": results[j]} for j, i in enumerate(ids)],
        ]
        agent = _d_new_agent(d_llm, "no-op-d")
        try:
            with _d_tap() as tap:
                compressed, _prompt = compress_context(agent, messages, "system prompt", approx_tokens=fill)
        finally:
            agent.close()
        assert compressed == messages and d_llm.aux_requests() == []
        [payload] = tap.payloads
        assert (payload["commit_status"], payload["failure_class"]) == ("aborted", "no_compressible_window")
        assert [(m["outcome"], m["failure_class"]) for m in _d_metric_rows()] == [
            ("skipped", "no_compressible_window")]


# -- 6. caller verdicts vs the recorded failure class ----------------------------------------------------------

_d_GENERIC_VERDICTS = ("no_progress", "summary_generation_aborted")
_d_SPECIFIC_VERDICTS = ("attempt_superseded",)


_d_RECORDED_CLASSES = (None, "summary_auth_failure", "no_compressible_window", "summary_generation_failed")


@settings(max_examples=2, deadline=None, phases=_d_PHASES)
@given(order=st.permutations([
    (recorded, caller, same) for recorded in _d_RECORDED_CLASSES
    for caller in _d_GENERIC_VERDICTS + _d_SPECIFIC_VERDICTS for same in (False, True)
]))
def test_d_generic_caller_verdicts_defer_to_this_attempts_recorded_class(d_llm, order):
    with _d_profile(d_llm):
        agent = _d_new_agent(d_llm, "session-verdict-d")
        try:
            for recorded, caller, same_attempt in order:
                agent._compression_attempt_id = "this-attempt"
                agent.context_compressor._last_compression_telemetry = {
                    "failure_class": recorded, "attempt_id": "this-attempt" if same_attempt else "previous-attempt"}
                with _d_tap() as tap:
                    _emit_aborted_attempt_telemetry(agent, time.monotonic(), caller)
                [payload] = tap.payloads
                defers = caller in _d_GENERIC_VERDICTS and recorded is not None and same_attempt
                assert payload["failure_class"] == (recorded if defers else caller)
        finally:
            agent.close()


# -- 7. in-place commit keeps seeded fields --------------------------------------------------------------------


@settings(max_examples=1, deadline=None, phases=_d_PHASES)
@given(turns=st.integers(min_value=24, max_value=34), stored=st.integers(min_value=4, max_value=10))
def test_d_in_place_commit_under_the_timeout_runner_keeps_seeded_fields(d_llm, turns, stored):
    with _d_profile(d_llm):
        sid = "20260920_234956_0c74e527"
        messages = [{"role": ("user", "assistant")[i % 2], "content": f"turn message {i} padding " * 20}
                    for i in range(turns)]
        with _d_store() as store:
            seed_session(store, sid, "cli", model="fake-model")
            seed_messages(store, sid, *[{"role": ("user", "assistant")[i % 2], "content": f"msg {i}"} for i in range(stored)])
            agent = _d_new_agent(d_llm, sid, store)
            agent.compression_in_place = True
            d_llm.push_aux(Text("SUMMARY"))
            try:
                with _d_tap() as tap:
                    run_compress_context_with_progress_timeout(
                        worker=lambda fence: compress_context(
                            agent, messages, "system prompt", approx_tokens=75_000, force=True, commit_fence=fence),
                        messages=messages, system_prompt_fallback="system prompt", idle_timeout_seconds=30,
                        total_ceiling_seconds=120, fence=CompressionCommitFence(), telemetry_agent=agent,
                        stall_fallback=False,
                    )
            finally:
                agent.close()
        [payload] = tap.payloads
        assert (payload["commit_status"], payload["split_status"]) == ("committed", "in_place_committed")
        assert payload["trigger_source"] == "manual" and payload["main_model"] == "fake-model"
        assert None not in (payload["middle_window_tokens"], payload["protected_head_tokens"],
                            payload["protected_tail_tokens"])


# -- 8. a call that does not run keeps the running attempt's record --------------------------------------------


@pytest.mark.parametrize("gate", ["cooldown", "lock"])
@settings(max_examples=1, deadline=None, phases=_d_PHASES)
@given(count=st.integers(min_value=4, max_value=20), word=_d_WORD)
def test_d_a_call_that_does_not_run_keeps_the_running_attempts_record(d_llm, gate, count, word):
    with _d_profile(d_llm):
        running = {"event": "compression_attempt", "attempt_id": "running-attempt", "method": "llm_summary"}
        running_seed = {"attempt_id": "running-attempt"}
        messages = [{"role": ("user", "assistant")[i % 2], "content": f"m{i} {word}"} for i in range(count)]
        with _d_store() as store:
            if gate == "lock":
                seed_session(store, "S", "cli")
                assert store.coordination.try_acquire_compression_lock(session_id="S", holder="winner", ttl_seconds=60)
            agent = _d_new_agent(d_llm, "S", store if gate == "lock" else None)
            compressor = agent.context_compressor
            compressor._last_compression_telemetry = compressor._active_compression_telemetry = running
            compressor._compression_telemetry_seed = running_seed
            if gate == "cooldown":
                compressor._summary_failure_cooldown_until = time.monotonic() + 600
            try:
                with _d_tap() as tap:
                    if gate == "lock":
                        returned, _ = agent._compress_context(messages, "sys", force=True)
                    else:
                        returned, _ = compress_context(agent, messages, "sys", approx_tokens=80_000)
                skipped = agent._compression_skipped_due_to_lock
                kept = (compressor._last_compression_telemetry, compressor._active_compression_telemetry,
                        compressor._compression_telemetry_seed)
            finally:
                agent.close()
            if gate == "lock":
                assert store.coordination.get_compression_lock_holder(session_id="S") == "winner"
        assert kept[0] is running and kept[1] is running and kept[2] == running_seed
        assert returned == messages and d_llm.aux_requests() == []
        assert bool(skipped) is (gate == "lock")
        [payload] = tap.payloads
        assert payload["attempt_id"] != "running-attempt"
        assert payload["failure_class"] == ("lock_contended" if gate == "lock" else "blocked:cooldown")


# -- 9. a late-unwinding attempt keeps its own identity --------------------------------------------------------


@settings(max_examples=1, deadline=None, phases=_d_PHASES)
@given(triggers=st.permutations(["pre_api", "post_tool", "preflight"]).map(lambda p: p[:2]),
       sessions=st.lists(st.from_regex(r"session-[a-z]{3}", fullmatch=True), min_size=2, max_size=2, unique=True))
def test_d_a_late_unwinding_attempt_logs_its_own_identity(d_llm, triggers, sessions):
    with _d_profile(d_llm):
        agent = _d_new_agent(d_llm, sessions[0])
        agent.context_compressor.tail_token_budget = 10
        stalled, release = threading.Event(), threading.Event()
        calls: list[int] = []

        def responder(_req):
            calls.append(1)
            if len(calls) == 1:
                stalled.set()
                release.wait(10)
            return Text("SANITIZED SUMMARY")

        d_llm.set_aux_responder(responder)
        messages = [{"role": "system", "content": "system prompt"}] + [
            {"role": ("user", "assistant")[i % 2], "content": f"message {i}"} for i in range(20)]
        first = threading.Thread(target=compress_context, args=(agent, messages, "system prompt"),
                                 kwargs={"approx_tokens": 80_000, "trigger": triggers[0]})
        try:
            with _d_tap() as tap:
                first.start()
                assert stalled.wait(10)
                agent.session_id = sessions[1]
                compress_context(agent, messages, "system prompt", approx_tokens=80_000, trigger=triggers[1])
                release.set()
                first.join(10)
                assert not first.is_alive()
        finally:
            release.set()
            d_llm.set_aux_responder(None)
            agent.close()
        by_trigger = {p["trigger_source"]: p for p in tap.payloads}
        assert len(tap.payloads) == 2 and set(by_trigger) == set(triggers)
        assert by_trigger[triggers[0]]["session_id"] == sessions[0]
        assert by_trigger[triggers[1]]["session_id"] == sessions[1]
        assert by_trigger[triggers[0]]["attempt_id"] != by_trigger[triggers[1]]["attempt_id"]


# -- 10. repeated-compression warning --------------------------------------------------------------------------


@settings(max_examples=1, deadline=None, phases=_d_PHASES)
@given(rounds=st.just(3), base=_d_transcripts(min_pairs=8, max_pairs=9))
def test_d_repeated_compression_warning_reaches_status_callback_from_the_second_compaction(d_llm, rounds, base):
    with _d_profile(d_llm):
        agent = _d_new_agent(d_llm, "PARENT_36908")
        agent.context_compressor.tail_token_budget = 10
        emitted: list[tuple[str, Any]] = []
        agent.status_callback = lambda kind, message=None: emitted.append((kind, message))
        messages = list(base)
        try:
            for n in range(1, rounds + 1):
                emitted.clear()
                d_llm.push_aux(Text(f"summary round {n}"))
                messages, _ = agent._compress_context(messages, "sys", approx_tokens=120_000)
                assert agent.context_compressor.compression_count == n
                warned = [(k, m) for k, m in emitted if "compressed" in str(m).lower() and "times" in str(m).lower()]
                stored = agent._compression_warning
                if n < 2:
                    assert warned == [] and not stored
                else:
                    assert [(k, f"compressed {n} times" in str(m).lower()) for k, m in warned] == [("warn", True)]
                    assert [compaction_status_kind(k, m) for k, m in warned] == ["warn"]
                    assert f"compressed {n} times" in stored.lower()
                messages = messages + base[1:]
        finally:
            agent.close()


# -- 11. read-side recovery of sessions an older build rotated -------------------------------------------------

_d_PARENT, _d_CHILD = "OLD_BUILD_PARENT", "OLD_BUILD_CHILD"


@st.composite
def _d_rows(draw: st.DrawFn, lo: int, hi: int, prefix: str) -> list[dict[str, Any]]:
    n = draw(st.integers(min_value=lo, max_value=hi))
    words = draw(st.lists(_d_WORD, min_size=n, max_size=n))
    return [{"role": ("user", "assistant")[i % 2], "content": f"{prefix} {i} {w} " + "x" * 400}
            for i, w in enumerate(words)]


def _d_rotate_like_an_older_build(store: Any, child_rows: list[dict[str, Any]]) -> None:
    holder = "older-build"
    assert store.coordination.try_acquire_compression_lock(session_id=_d_PARENT, holder=holder)
    try:
        store.lineage.publish_compression_child(
            _d_PARENT, CompressionChild(session_id=SessionId(_d_CHILD), source="cli", model="fake-model"),
            [NewMessage.from_live(m) for m in child_rows], compression_lock_holder=holder)
    finally:
        store.coordination.release_compression_lock(session_id=_d_PARENT, holder=holder)


_d_RECOVERY_CELLS = [
    pytest.param("rotated", "turn", id="rotated-turn-adopts"),
    pytest.param("rotated", "compact", id="rotated-compaction-adopts"),
    pytest.param("orphan", "turn", id="orphan-turn-reopens"),
    pytest.param("orphan", "compact", id="orphan-compaction-sits-out"),
    pytest.param("leased_orphan", "turn", id="leased-orphan-stays-closed"),
    pytest.param("open", "turn", id="open-left-alone"),
]


@pytest.mark.parametrize(("state", "op"), _d_RECOVERY_CELLS)
@settings(max_examples=1, deadline=None, phases=_d_PHASES)
@given(parent_rows=_d_rows(10, 14, "parent"),
       child_tail=st.lists(_d_WORD, min_size=1, max_size=3))
def test_d_read_side_recovery_of_a_rotated_session(d_llm, state, op, parent_rows, child_tail):
    with _d_profile(d_llm):
        child_rows = [{"role": "user", "content": "[CONTEXT COMPACTION] child summary"}] + [
            {"role": ("assistant", "user")[i % 2], "content": f"child tail {i} {w}"} for i, w in enumerate(child_tail)]
        with _d_store() as store:
            seed_session(store, _d_PARENT, "cli")
            seed_messages(store, _d_PARENT, *parent_rows)
            if state == "rotated":
                _d_rotate_like_an_older_build(store, child_rows)
            elif state in ("orphan", "leased_orphan"):
                store.sessions.end(_d_PARENT, "compression")
            if state == "leased_orphan":
                assert store.coordination.try_acquire_compression_lock(session_id=_d_PARENT, holder="publishing-worker")
            agent = _d_new_agent(d_llm, _d_PARENT, store)
            agent._session_db_created = True
            d_llm.push_aux(Text("[CONTEXT COMPACTION] must not be used"))
            try:
                if op == "turn":
                    recovered = recover_rotated_compression_session(agent)
                else:
                    held = conversation(store, _d_PARENT)
                    recovered, _prompt = compress_context(agent, held, approx_tokens=120_000, system_message="sys")
                session_after = agent.session_id
                count_after = agent.context_compressor.compression_count
                flushed = (agent._flushed_db_message_session_id, agent._last_flushed_db_idx) if (
                    state, op) == ("rotated", "turn") else None
                parent = store.sessions.get(_d_PARENT)  # read before close(): closing the agent ends its session
            finally:
                agent.close()

            assert len(conversation(store, _d_PARENT)) == len(parent_rows)  # the parent is never rewritten
            assert d_llm.aux_requests() == [] and count_after == 0  # recovery never summarizes
            if state == "rotated":
                assert session_after == _d_CHILD and recovered is not None
                assert [m["content"] for m in recovered] == [m["content"] for m in child_rows]
                assert parent.end_reason == "compression"
                if op == "turn":
                    assert flushed == (_d_CHILD, len(recovered))
                else:
                    assert not store.coordination.get_compression_lock_holder(session_id=_d_PARENT)
            elif op == "compact":  # orphan under compaction: sits out unchanged
                assert session_after == _d_PARENT and recovered == held
            else:
                assert recovered is None and session_after == _d_PARENT
                if state == "orphan":
                    assert parent.ended_at is None
                    seed_messages(store, _d_PARENT, {"role": "user", "content": "after recovery"})
                    assert conversation(store, _d_PARENT)[-1]["content"] == "after recovery"
                elif state == "leased_orphan":
                    assert parent.ended_at is not None
                    with pytest.raises(CompressionClosed):
                        seed_messages(store, _d_PARENT, {"role": "user", "content": "must stay closed"})
                else:
                    assert parent.ended_at is None
