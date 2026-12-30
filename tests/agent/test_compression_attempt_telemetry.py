import json
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.host_defaults import CompactionHostDefaults
from agent.compaction.conversation_compression import _emit_aborted_attempt_telemetry, compress_context
from agent.compaction.context_compressor import ContextCompressor
from tests.fakes.fake_llm_provider import Error, Text
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


class _TodoStore:
    def format_for_injection(self):
        return ""


class _Agent(CompactionHostDefaults):
    def __init__(self, compressor):
        self.context_compressor = compressor
        self.session_id = "session-telemetry-test"
        self.platform = "cli"
        self.model = "test/main-model"
        self.provider = "test-provider"
        self.tools = []
        self._compression_feasibility_checked = True
        self._compression_feasibility_route = None
        self.compression_in_place = False
        self._memory_manager = None
        self._session_db = None
        self._todo_store = _TodoStore()
        self._cached_system_prompt = None
        # Always set on a real AIAgent (agent_init); the rest come from CompactionHostDefaults like AIAgent's.
        self._hard_interrupt_requested = threading.Event()
        self.api_mode = "chat_completions"
        self.compression_checkpoint_required = False
        self._persist_disabled = False
        self._persist_user_message_idx = None

    def _emit_status(self, _message):
        pass

    def _emit_warning(self, _message):
        pass

    def _invalidate_system_prompt(self):
        self._cached_system_prompt = None

    def _build_system_prompt(self, system_message):
        return system_message

    def flush_memory_session(self, _messages):
        pass


def _messages(secret_text="TOPSECRET_TRANSCRIPT_TEXT"):
    msgs = [{"role": "system", "content": "system prompt"}]
    for idx in range(10):
        msgs.append({"role": "user", "content": f"user message {idx} {secret_text}"})
        msgs.append({"role": "assistant", "content": f"assistant reply {idx} {secret_text}"})
    return msgs


def _extract_telemetry(caplog):
    records = [
        record.getMessage()
        for record in caplog.records
        if "context compression attempt telemetry:" in record.getMessage()
    ]
    assert len(records) == 1
    return json.loads(records[0].split("context compression attempt telemetry: ", 1)[1])


def test_compression_attempt_telemetry_is_metadata_only(caplog):
    compressor = ContextCompressor(
        model="test/main-model",
        provider="test-provider",
        threshold_percent=0.50,
        quiet_mode=True,
        config_context_length=100_000,
    )
    compressor.tail_token_budget = 10
    agent = _Agent(compressor)

    # Bypass _call_summary_llm so aux phase timings stay None (tested by the next test).
    with patch.object(compressor, "_generate_summary", return_value="SANITIZED SUMMARY"):
        with caplog.at_level(logging.INFO, logger="agent.compaction.conversation_compression"):
            compressed, system_prompt = compress_context(
                agent,
                _messages(),
                "system prompt",
                approx_tokens=75_000,
                force=True,
            )

    assert system_prompt == "system prompt"
    assert compressed is not None
    payload = _extract_telemetry(caplog)

    assert payload["event"] == "compression_attempt"
    assert payload["attempt_id"]
    assert payload["session_id"] == "session-telemetry-test"
    assert payload["trigger_source"] == "manual"
    assert payload["main_model"] == "test/main-model"
    assert payload["main_context_limit"] == 100_000
    assert payload["current_estimated_tokens"] == 75_000
    assert payload["effective_threshold"] == compressor.threshold_tokens
    assert payload["protected_head_tokens"] is not None
    assert payload["protected_tail_tokens"] is not None
    assert payload["middle_window_tokens"] is not None
    assert payload["chunking"] is False
    assert payload["chunk_count"] in {0, 1}
    assert payload["commit_status"] == "committed"
    assert payload["split_status"] == "not_applicable"
    assert payload["result_estimated_tokens"] == compressor.last_compression_rough_tokens
    assert payload["fallback_used"] is False
    assert isinstance(payload["total_duration_ms"], int)
    assert isinstance(payload["commit_ms"], int)
    assert payload["queue_wait_ms"] is None
    assert payload["prompt_build_ms"] is None
    assert payload["time_to_first_progress_ms"] is None
    assert payload["summary_generation_ms"] is None

    raw_log = json.dumps(payload)
    assert "TOPSECRET_TRANSCRIPT_TEXT" not in raw_log
    assert "SANITIZED SUMMARY" not in raw_log
    assert "user message" not in raw_log
    assert "assistant reply" not in raw_log


@pytest.mark.parametrize(
    "first_route, status_code, expected_aux",
    [
        ({"provider": "aux-provider", "model": "aux-summary"}, None, ("aux-provider", "aux-summary")),
        ({"provider": "test-provider", "model": "test/main-model"}, 504, (None, None)),
        ({}, 504, (None, None)),
    ],
    ids=["auxiliary", "main", "unknown"],
)
def test_summary_failure_telemetry_keeps_the_first_call(caplog, first_route, status_code, expected_aux):
    compressor = ContextCompressor(
        model="test/main-model",
        provider="test-provider",
        summary_model_override="aux-summary",
        quiet_mode=True,
        config_context_length=100_000,
    )
    compressor.tail_token_budget = 10
    calls = []

    def _fail_summary(**kwargs):
        calls.append(kwargs["model"])
        if len(calls) == 1:
            kwargs["route_info"].update(first_route)
            error = TimeoutError("timed out: private-provider-message")
            if status_code is not None:
                error.status_code = status_code
        else:
            kwargs["route_info"].update(provider="test-provider", model="test/main-model")
            error = RuntimeError("retry rejected")
            error.status_code = 400
        raise error

    with patch("agent.compaction.context_compressor.call_llm", side_effect=_fail_summary):
        with caplog.at_level(logging.INFO, logger="agent.compaction.conversation_compression"):
            compress_context(_Agent(compressor), _messages(), "system prompt", approx_tokens=75_000, force=True)

    assert calls == ["aux-summary", "test/main-model"]
    payload = _extract_telemetry(caplog)
    assert (payload["failed_aux_provider"], payload["failed_aux_model"]) == expected_aux
    assert payload["failure_reason"] == "closed stream prematurely"
    assert payload["failure_error_type"] == "TimeoutError"
    assert payload["failure_status_code"] == status_code
    assert "private-provider-message" not in json.dumps(payload)


def test_aux_call_telemetry_records_durations_without_content(caplog, fake_llm):
    compressor = ContextCompressor(
        model="test/main-model",
        provider="custom",
        base_url=fake_llm.base_url,
        api_key="sk-fake-test",
        threshold_percent=0.50,
        quiet_mode=True,
        config_context_length=100_000,
    )
    compressor.tail_token_budget = 10
    agent = _Agent(compressor)
    fake_llm.push_aux(Text("SANITIZED SUMMARY"))

    with caplog.at_level(logging.INFO, logger="agent.compaction.conversation_compression"):
        compress_context(
            agent,
            _messages(),
            "system prompt",
            approx_tokens=75_000,
        )

    payload = _extract_telemetry(caplog)
    assert payload["aux_prompt_tokens"] is not None
    assert payload["summary_output_chars"] == len(compressor._previous_summary)
    # Current main intentionally omits max_tokens from the aux summary call
    # (the summary budget is prompt-level guidance only), so no output
    # reservation is recorded.
    assert payload["aux_output_reservation"] is None
    assert isinstance(payload["aux_call_duration_ms"], int)
    assert payload["aux_provider"]
    assert payload["aux_model"]

    raw_log = json.dumps(payload)
    assert "TOPSECRET_TRANSCRIPT_TEXT" not in raw_log
    assert "SANITIZED SUMMARY" not in raw_log


def test_summary_output_chars_tracks_each_augmented_body_then_resets(fake_llm):
    compressor = ContextCompressor(model="test", quiet_mode=True, config_context_length=100_000)
    compressor.tail_token_budget = 10
    compressor._session_id = "telemetry"
    messages = _messages("inspect agent/example.py")
    attempts = []
    for raw in ("First 摘要🙂é", "Second summary with more detail"):
        fake_llm.push_aux(Text(raw))
        messages = compressor.compress(messages, force=True)
        body = compressor._previous_summary
        assert raw in body and "agent/example.py" in body and "session_search(" in body
        assert any(compressor._with_summary_prefix(body) in m["content"] for m in messages)
        if raw.startswith("First"):
            assert len(body.encode("utf-8")) > len(body)
        attempts.append((compressor._last_compression_telemetry, len(body)))
        messages.extend(_messages()[1:])

    fake_llm.set_aux_responder(lambda _req: Error(404, "model not found"))
    compressor.compress(messages, force=True)
    assert compressor._last_summary_fallback_used
    assert compressor._last_compression_telemetry["summary_output_chars"] is None
    for telemetry, size in attempts:
        assert telemetry["summary_output_chars"] == size
        assert "摘要" not in json.dumps(telemetry, ensure_ascii=False)


@pytest.mark.parametrize(
    "status,rewritten,body,newer_attempt,expected",
    [
        ("aborted", False, "prepared", False, "omitted"),
        ("aborted", True, "prepared", False, 8),
        ("committed", True, "", False, 0),
        ("committed", True, None, False, None),
        ("committed", True, "prepared", True, "omitted"),
    ],
    ids=["rollback", "split-failure", "zero", "null", "owner-changed"],
)
def test_summary_output_size_follows_attempt_publication(caplog, status, rewritten, body, newer_attempt, expected):
    from agent.compaction.ui.telemetry import _emit_compression_attempt_telemetry

    compressor = ContextCompressor(model="test", quiet_mode=True, config_context_length=100_000)
    attempt = compressor._begin_compression_telemetry(current_tokens=75_000)
    seed = {"attempt_id": attempt["attempt_id"], "session_id": attempt["session_id"]}
    if body is not None:
        compressor._record_summary_success(body)
    if newer_attempt:
        compressor._begin_compression_telemetry(current_tokens=75_000)
        compressor._record_summary_success("newer body")
    with caplog.at_level(logging.INFO, logger="agent.compaction.conversation_compression"):
        _emit_compression_attempt_telemetry(
            _Agent(compressor), started_at=time.monotonic(), commit_status=status,
            split_status="failed_not_indexed" if status == "aborted" and rewritten else "not_applicable",
            attempt_seed=seed, history_rewritten=rewritten,
        )
    payload = _extract_telemetry(caplog)
    assert payload["attempt_id"] == seed["attempt_id"]
    assert payload.get("summary_output_chars", "omitted") == expected


def test_aux_call_telemetry_records_content_free_phase_timings():
    compressor = ContextCompressor(
        model="test/main-model",
        provider="test-provider",
        threshold_percent=0.50,
        quiet_mode=True,
        config_context_length=100_000,
    )
    compressor._begin_compression_telemetry(current_tokens=75_000)

    compressor._record_aux_compression_call(
        prompt_messages=[{"role": "user", "content": "TOPSECRET_TRANSCRIPT_TEXT"}],
        max_tokens=1400,
        duration_ms=22,
        aux_provider="ollama",
        aux_model="qwen3:8b",
        phase_timings={
            "queue_wait_ms": 3,
            "prompt_build_ms": 5,
            "time_to_first_progress_ms": 7,
            "summary_generation_ms": 19,
            "commit_ms": 11,
        },
    )

    payload = compressor._last_compression_telemetry
    assert payload is not None
    assert {key: payload[key] for key in (
        "queue_wait_ms",
        "prompt_build_ms",
        "time_to_first_progress_ms",
        "summary_generation_ms",
        "commit_ms",
    )} == {
        "queue_wait_ms": 3,
        "prompt_build_ms": 5,
        "time_to_first_progress_ms": 7,
        "summary_generation_ms": 19,
        "commit_ms": 11,
    }
    assert "TOPSECRET_TRANSCRIPT_TEXT" not in json.dumps(payload)


def test_automatic_compaction_counts_once_in_shared_metrics(monkeypatch, fake_llm):
    from hermes_cli.observability import shared_metrics_events
    from hermes_cli.observability.shared_metrics_fields import compression_fields

    calls = []
    monkeypatch.setattr(shared_metrics_events, "record_compression", lambda **kw: calls.append(kw))
    compressor = ContextCompressor(
        model="test/main-model",
        provider="custom",
        base_url=fake_llm.base_url,
        api_key="sk-fake-test",
        threshold_percent=0.50,
        quiet_mode=True,
        config_context_length=100_000,
    )
    compressor.tail_token_budget = 10
    agent = _Agent(compressor)
    fake_llm.push_aux(Text("SANITIZED SUMMARY"))

    compress_context(agent, _messages(), "system prompt", approx_tokens=80_000)

    assert [compression_fields(**kw) for kw in calls] == [
        {"trigger": "auto", "outcome": "success", "context_fill_bucket": "75_to_90", "failure_class": "none"}
    ]


def test_structural_no_op_is_counted_skipped_with_the_compressors_class(caplog, monkeypatch):
    """A transcript that fits inside the protected tail makes no summary call: the attempt log names
    ``no_compressible_window`` (not the caller's generic ``no_progress``) and the shared metric counts
    it ``skipped``, not ``failed`` (#131412)."""
    from hermes_cli.observability import shared_metrics_events
    from hermes_cli.observability.shared_metrics_fields import compression_fields

    recorded = []
    monkeypatch.setattr(shared_metrics_events, "record_compression", lambda **kw: recorded.append(kw))
    compressor = ContextCompressor(
        model="test/main-model",
        provider="test-provider",
        threshold_percent=0.50,
        quiet_mode=True,
        config_context_length=100_000,
    )
    agent = _Agent(compressor)
    messages = _messages()

    with patch.object(compressor, "_find_tail_cut_by_tokens", return_value=0):
        with caplog.at_level(logging.INFO, logger="agent.compaction.conversation_compression"):
            compressed, _ = compress_context(agent, messages, "system prompt", approx_tokens=75_000)

    assert compressed == messages
    payload = _extract_telemetry(caplog)
    assert (payload["commit_status"], payload["failure_class"]) == ("aborted", "no_compressible_window")
    assert [(f["outcome"], f["failure_class"]) for f in (compression_fields(**kw) for kw in recorded)] == [
        ("skipped", "no_compressible_window")
    ]


@pytest.mark.parametrize(
    ("recorded", "caller", "expected"),
    [
        # Nothing recorded: the caller's verdict is the only information there is.
        (None, "no_progress", "no_progress"),
        # Sibling generic verdict: a terminal summary failure keeps its documented class.
        ("summary_auth_failure", "summary_generation_aborted", "summary_auth_failure"),
        # A caller-side event the compressor cannot see still outranks a recorded class.
        ("no_compressible_window", "attempt_superseded", "attempt_superseded"),
        # A snapshot restore put the PREVIOUS attempt's telemetry back: its class is not this attempt's.
        (("no_compressible_window", "previous-attempt"), "no_progress", "no_progress"),
    ],
)
def test_generic_caller_verdicts_defer_to_the_recorded_failure_class(caplog, monkeypatch, recorded, caller, expected):
    from hermes_cli.observability import shared_metrics_events

    recorded, attempt_id = recorded if isinstance(recorded, tuple) else (recorded, "this-attempt")
    monkeypatch.setattr(shared_metrics_events, "finish_compression_attempt", lambda *_args, **_kwargs: None)
    compressor = ContextCompressor(model="gpt-test", config_context_length=100_000, quiet_mode=True)
    compressor._last_compression_telemetry = {"failure_class": recorded, "attempt_id": attempt_id}
    agent = SimpleNamespace(
        context_compressor=compressor, session_id="session-telemetry-test", _compression_attempt_id="this-attempt",
    )

    with caplog.at_level(logging.INFO, logger="agent.compaction.conversation_compression"):
        _emit_aborted_attempt_telemetry(agent, time.monotonic(), caller)

    assert _extract_telemetry(caplog)["failure_class"] == expected


def test_in_place_commit_preserves_seeded_telemetry_fields(caplog, tmp_path, fake_llm):
    """#118580: the memory-flush session-end inside the commit must not wipe attempt telemetry."""
    import contextlib

    from agent.compaction.conversation_compression import CompressionCommitFence, run_compress_context_with_progress_timeout
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    db = open_persistence(profile_scope(home=tmp_path))
    sid = "20260920_234956_0c74e527"
    seed_session(db, sid, "cli", model="fake-model")
    for idx in range(8):
        seed_messages(
            db, sid, {"role": "user" if idx % 2 == 0 else "assistant", "content": f"msg {idx}"},
        )
    agent = AIAgent(
        api_key="sk-fake-test",
        base_url=fake_llm.base_url,
        provider="custom",
        model="fake-model",
        quiet_mode=True,
        persistence=db,
        session_id=sid,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.compression_in_place = True
    agent._compression_feasibility_checked = True
    messages = [
        {"role": "user" if idx % 2 == 0 else "assistant",
         "content": f"turn message {idx} padding " * 20}
        for idx in range(30)
    ]

    def worker(fence):
        return compress_context(
            agent, messages, "system prompt",
            approx_tokens=75_000, force=True, commit_fence=fence,
        )

    fake_llm.push_aux(Text("SUMMARY"))
    try:
        with caplog.at_level(logging.INFO, logger="agent.compaction.conversation_compression"):
            run_compress_context_with_progress_timeout(
                worker=worker, messages=messages, system_prompt_fallback="system prompt",
                idle_timeout_seconds=30, total_ceiling_seconds=120, fence=CompressionCommitFence(),
                telemetry_agent=agent, stall_fallback=False,
            )
    finally:
        with contextlib.suppress(Exception):
            agent.close()
        with contextlib.suppress(Exception):
            db.close()

    payload = _extract_telemetry(caplog)
    assert payload["commit_status"] == "committed"
    assert payload["split_status"] == "in_place_committed"
    for key in (
        "trigger_source", "main_model", "middle_window_tokens",
        "protected_head_tokens", "protected_tail_tokens",
    ):
        assert key in payload, f"seeded field lost: {key}"
    assert payload["middle_window_tokens"] is not None


def test_an_overlapping_blocked_call_keeps_the_running_attempts_telemetry():
    """A call that stops at the automatic gate must not erase the record of an attempt still summarizing: the
    previous-attempt clear (#118580) happens only once an attempt owns the lease and dispatches its summary."""
    compressor = ContextCompressor(
        model="test/main-model",
        provider="test-provider",
        threshold_percent=0.50,
        quiet_mode=True,
        config_context_length=100_000,
    )
    running = {"event": "compression_attempt", "attempt_id": "running-attempt", "method": "llm_summary"}
    compressor._last_compression_telemetry = compressor._active_compression_telemetry = running
    compressor._compression_telemetry_seed = {"attempt_id": "running-attempt"}
    compressor._summary_failure_cooldown_until = time.monotonic() + 600
    agent = _Agent(compressor)

    with patch.object(type(compressor), "_refresh_durable_guards"):
        compress_context(agent, [{"role": "user", "content": "hi"}] * 4, "sys", approx_tokens=80_000)

    assert compressor._last_compression_telemetry is running
    assert compressor._active_compression_telemetry is running
    assert compressor._compression_telemetry_seed == {"attempt_id": "running-attempt"}


def test_a_lock_contended_call_keeps_the_running_attempts_telemetry(tmp_path, fake_llm):
    """The lock sit-out shares the gate's rule: the holder's record on a shared compressor must survive, and the
    contender logs its own ``lock_contended`` record from its seed."""
    from run_agent import AIAgent

    db = storage_handle(tmp_path)
    seed_session(db, "S", "cli")
    assert db.coordination.try_acquire_compression_lock(session_id="S", holder="winner", ttl_seconds=60)
    agent = AIAgent(
        api_key="sk-fake-test",
        base_url=fake_llm.base_url,
        provider="custom",
        model="fake-model",
        quiet_mode=True,
        persistence=db,
        session_id="S",
        skip_context_files=True,
        skip_memory=True,
    )
    compressor = agent.context_compressor
    running = {"event": "compression_attempt", "attempt_id": "running-attempt", "method": "llm_summary"}
    compressor._last_compression_telemetry = compressor._active_compression_telemetry = running
    try:
        agent._compress_context([{"role": "user", "content": f"m{i}"} for i in range(20)], "sys", force=True)
        assert agent._compression_skipped_due_to_lock
        assert compressor._last_compression_telemetry is running
        assert compressor._active_compression_telemetry is running
    finally:
        agent.close()


def test_late_unwinding_attempt_keeps_its_own_identity_after_a_newer_attempt_starts(caplog):
    """A stalled attempt that unwinds after its stall fallback began must log its own attempt id, session
    and trigger, not the newer attempt's (they overwrite the agent's current-attempt fields)."""
    import threading

    compressor = ContextCompressor(
        model="test/main-model",
        provider="test-provider",
        threshold_percent=0.50,
        quiet_mode=True,
        config_context_length=100_000,
    )
    compressor.tail_token_budget = 10
    agent = _Agent(compressor)
    agent.session_id = "session-A"
    stalled, release = threading.Event(), threading.Event()
    calls = []

    def _summary(*_args, **_kwargs):
        calls.append(None)
        if len(calls) == 1:
            stalled.set()
            release.wait(10)
        return "SANITIZED SUMMARY"

    with patch.object(compressor, "_generate_summary", side_effect=_summary):
        with caplog.at_level(logging.INFO, logger="agent.compaction.conversation_compression"):
            first = threading.Thread(
                target=compress_context, args=(agent, _messages(), "system prompt"),
                kwargs={"approx_tokens": 80_000, "trigger": "pre_api"},
            )
            first.start()
            assert stalled.wait(10)
            agent.session_id = "session-B"
            compress_context(agent, _messages(), "system prompt", approx_tokens=80_000, trigger="post_tool")
            release.set()
            first.join(10)

    records = [
        json.loads(record.getMessage().split("context compression attempt telemetry: ", 1)[1])
        for record in caplog.records
        if "context compression attempt telemetry:" in record.getMessage()
    ]
    by_trigger = {payload["trigger_source"]: payload for payload in records}
    assert len(records) == 2 and set(by_trigger) == {"pre_api", "post_tool"}
    assert by_trigger["pre_api"]["session_id"] == "session-A"
    assert by_trigger["post_tool"]["session_id"] == "session-B"
    assert by_trigger["pre_api"]["attempt_id"] != by_trigger["post_tool"]["attempt_id"]
