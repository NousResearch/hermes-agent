"""A budgeted job's receipt holds every request and all usage known when its deadline lands."""

import contextlib
import functools
import threading
from types import SimpleNamespace

import pytest

from agent import moa_loop
from agent.turn_usage import job_capture, start_job_call, stream_chunk_usage
from agent.usage_pricing import CanonicalUsage
from gateway.job_progress import JobProgress
from gateway.session_finite import budget_exhausted_result


@contextlib.contextmanager
def _job(agent):
    progress = JobProgress()
    token = job_capture.set((agent, progress))
    try:
        yield progress
    finally:
        job_capture.reset(token)


def _agent(api_mode="chat_completions", provider="custom", **extra):
    return SimpleNamespace(api_mode=api_mode, provider=provider, **extra)


def _codex_session(agent):
    from agent.codex_runtime import _report_codex_request_usage, make_codex_app_server_event_bridge
    from agent.transports.codex_app_server_session import CodexAppServerSession

    return CodexAppServerSession(
        on_event=make_codex_app_server_event_bridge(agent),
        on_usage=functools.partial(_report_codex_request_usage, agent),
    )


def _codex_usage(tokens, total):
    last = {"inputTokens": tokens - 10, "outputTokens": 10, "totalTokens": tokens}
    return {"method": "thread/tokenUsage/updated",
            "params": {"tokenUsage": {"last": last, "total": {"totalTokens": total}}}}


_TOOL = {"method": "item/completed", "params": {"item": {
    "id": "it1", "type": "commandExecution", "command": "echo hi", "aggregatedOutput": "hi", "exitCode": 0}}}


def _text(text):
    return {"method": "item/agentMessage/delta", "params": {"itemId": "m1", "delta": text}}


@pytest.mark.parametrize("notes, tokens, incomplete", [
    pytest.param([_codex_usage(110, 110), _TOOL, _text("Answer 42"), _codex_usage(170, 280)], 280, False, id="reported"),
    pytest.param([_TOOL, _codex_usage(110, 110), _text("Answer 42"), _codex_usage(170, 280)], 280, False, id="late-first"),
    pytest.param([_codex_usage(110, 110), _TOOL, _text("Answer 42")], 110, True, id="second-report-missing"),
])
def test_codex_turn_keeps_its_answer_and_counts_each_request_once(notes, tokens, incomplete):
    from agent.codex_runtime import _record_codex_app_server_usage
    from agent.transports.codex_app_server_session import TurnResult
    from agent.transports.codex_event_projector import CodexEventProjector

    agent = _agent(
        "codex_app_server", "openai-codex", model="gpt-5.3-codex", base_url="https://codex.local", session_id=None,
        _session_db=None, session_api_calls=0, session_prompt_tokens=0, session_completion_tokens=0,
        session_total_tokens=0, session_input_tokens=0, session_output_tokens=0, session_cache_read_tokens=0,
        session_cache_write_tokens=0, session_reasoning_tokens=0, session_estimated_cost_usd=0.0,
        session_cost_status="unknown", session_cost_source="none", context_compressor=None,
    )
    with _job(agent) as progress:
        agent._fire_stream_delta = progress.delta
        start_job_call(agent)
        session, turn, projector = _codex_session(agent), TurnResult(), CodexEventProjector()
        for note in notes:
            session._absorb_notification(turn, projector, note)
        live = (progress._calls, progress._reported.total_tokens)
        _record_codex_app_server_usage(agent, turn)  # the finished turn must not count its samples again
        result = budget_exhausted_result(progress)

    assert live == (2, tokens)
    assert (result["api_calls"], result["total_tokens"], result["usage_incomplete"]) == (2, tokens, incomplete)
    assert result["final_response"].startswith("Answer 42")
    assert [m["role"] for m in result["messages"]] == ["assistant", "tool", "assistant"]


def test_codex_request_without_text_or_tool_result_is_still_counted():
    agent = _agent()
    with _job(agent) as progress:
        start_job_call(agent)
        progress.delta("partial")
        for tokens in (30, 40):
            progress.request_usage(CanonicalUsage(input_tokens=tokens))
        result = progress.finish()
    assert (result["api_calls"], result["total_tokens"], result["final_response"]) == (2, 70, "partial")
    assert result["usage_incomplete"] is False


def _advisors(monkeypatch, run):
    monkeypatch.setattr(moa_loop, "_run_reference", lambda slot, *a, **kw: (
        slot["model"], "advice", moa_loop._RefAccounting(run(slot["model"]))))
    return [{"provider": "custom", "model": name} for name in ("one", "two")]


def test_delegate_advisors_leave_the_parent_job_alone(monkeypatch):
    slots = _advisors(monkeypatch, lambda name: CanonicalUsage(input_tokens=20))
    parent = _agent()
    with _job(parent) as progress:
        start_job_call(parent)
        progress.delta("parent partial text")
        for runner in (_agent(), None):
            assert len(moa_loop._run_references_parallel(slots, [], agent=runner)) == 2
        result = progress.finish()
    assert (result["api_calls"], result["final_response"]) == (1, "parent partial text")
    assert "total_tokens" not in result


@pytest.mark.parametrize("silent, outstanding, incomplete", [(None, False, False), ("two", False, True), (None, True, True)])
def test_moa_round_is_complete_only_when_every_request_reported(monkeypatch, silent, outstanding, incomplete):
    slots = _advisors(monkeypatch, lambda name: CanonicalUsage(input_tokens=0 if name == silent else 20))
    agent = _agent()
    with _job(agent) as progress:
        moa_loop._run_references_parallel(slots, [], agent=agent)
        start_job_call(agent)
        progress.usage(CanonicalUsage(input_tokens=26))
        if outstanding:
            start_job_call(agent)
        result = progress.finish()
    assert result["api_calls"] == 3 + outstanding
    assert result["total_tokens"] == (46 if silent else 66)
    assert result["usage_incomplete"] is incomplete


def test_finished_advisor_reports_while_another_is_still_running(monkeypatch):
    release, seen = threading.Event(), []

    def run(name):
        if name == "two":
            assert release.wait(10)
        return CanonicalUsage(input_tokens=20)

    slots = _advisors(monkeypatch, run)
    agent = _agent()
    with _job(agent) as progress:
        def on_progress(done, total, label):
            seen.append((done, progress._reported.total_tokens))
            release.set()

        moa_loop._run_references_parallel(slots, [], agent=agent, progress_callback=on_progress)
    assert seen == [(1, 20), (2, 40)]


@pytest.mark.parametrize("empty", [{}, SimpleNamespace(prompt_tokens=None, completion_tokens=None)])
def test_empty_usage_never_erases_counts(empty):
    agent = _agent()
    with _job(agent) as progress:
        start_job_call(agent)
        stream_chunk_usage(agent, {"prompt_tokens": 12, "completion_tokens": 3})
        assert stream_chunk_usage(agent, empty) is empty
        progress.usage(CanonicalUsage())
        assert progress.finish()["total_tokens"] == 15


def test_bedrock_usage_is_known_before_the_stream_closes():
    from agent.bedrock_adapter import stream_converse_with_callbacks
    from agent.turn_usage import publish_job_usage

    agent, seen = _agent(), []
    with _job(agent) as progress:
        def events():
            yield {"contentBlockDelta": {"delta": {"text": "hi"}}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": {"inputTokens": 5, "outputTokens": 3, "cacheReadInputTokens": 2}}}
            seen.append(progress._current)

        response = stream_converse_with_callbacks(
            {"stream": events()}, on_usage=lambda usage: publish_job_usage(agent, usage))
    assert (seen[0].total_tokens, seen[0].cache_read_tokens) == (10, 2)
    assert response.usage.total_tokens == 10


def test_responses_usage_is_known_before_the_stream_is_drained():
    from agent.codex_runtime import run_codex_stream

    usage = SimpleNamespace(input_tokens=30, output_tokens=5, total_tokens=35)
    seen = []

    def events():
        yield SimpleNamespace(type="response.output_text.delta", delta="done")
        try:
            yield SimpleNamespace(type="response.completed", response=SimpleNamespace(
                id="r1", status="completed", usage=usage, output=[], incomplete_details=None, error=None))
        finally:  # resumed by the drain, or closed after it
            seen.append(progress._current)

    agent = _agent(
        "codex_responses", "openai", _interrupt_requested=False, show_commentary=True,
        _claim_stream_writer=lambda: 1, _stream_writer_is_current=lambda token: True,
        _fire_stream_delta=lambda text: None, _fire_reasoning_delta=lambda text: None,
        _fire_reasoning_started=lambda *a, **k: None,
        _fire_streamed_codex_commentary=lambda text: None, interim_assistant_callback=lambda *a, **k: None,
        _touch_activity=lambda message: None, _client_log_context=lambda: "test",
    )
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: events()))
    with _job(agent) as progress:
        run_codex_stream(agent, {"model": "gpt-5"}, client=client)
    assert seen[0].total_tokens == 35


def test_anthropic_usage_is_known_while_the_answer_streams():
    from tests.agent.test_anthropic_message_stop import _agent as anthropic_agent, _event, _stream_cm, _text_delta

    agent, seen = anthropic_agent(), []
    start = SimpleNamespace(id="m", type="message", role="assistant", model="claude-test",
                            usage={"input_tokens": 40, "output_tokens": 1})
    events = [_event("message_start", message=start), _text_delta("done"),
              _event("message_delta", delta=SimpleNamespace(stop_reason="end_turn"), usage={"output_tokens": 9}),
              _event("message_stop")]
    done = SimpleNamespace(content=[SimpleNamespace(type="text", text="done")], stop_reason="end_turn")
    agent._anthropic_client.messages.stream.return_value = _stream_cm(done, events)
    with _job(agent) as progress:
        agent.stream_delta_callback = lambda text: seen.append(progress._current.total_tokens)
        agent._interruptible_streaming_api_call({"model": "claude-test"})
        assert (seen, progress._current.total_tokens) == ([41], 49)


def test_iteration_summary_reports_its_usage():
    from agent.chat_completion_summary import _summary_text

    message = SimpleNamespace(content="summary", tool_calls=None)
    agent = _agent(_get_transport=lambda: SimpleNamespace(normalize_response=lambda response: message))
    with _job(agent) as progress:
        start_job_call(agent)
        response = SimpleNamespace(usage={"prompt_tokens": 12, "completion_tokens": 3}, choices=[])
        assert _summary_text(agent, response) == "summary"
        result = progress.finish()
    assert (result["total_tokens"], result["usage_incomplete"]) == (15, False)


def test_length_continuation_preserves_only_visible_fragments_across_retries():
    from agent.turn_retry_state import TurnRetryState
    from agent.turn_truncation import PARTIAL_STREAM_STUB_ID, _Trunc, _continue_text

    agent = _agent(_build_assistant_message=lambda *args: {"role": "assistant", "content": "private"},
                   _strip_think_blocks=lambda s: s, _vprint=lambda *a, **k: None, log_prefix="")
    st = _Trunc(
        agent=agent, messages=[], length_continue_retries=0, finish_reason="length",
        response=SimpleNamespace(id=PARTIAL_STREAM_STUB_ID), truncated_response_parts=[],
        truncated_tool_call_retries=0, retry_count=0, compression_attempts=0, conversation_history=[],
        api_call_count=1, effective_task_id=None, current_turn_user_idx=0,
    )
    with _job(agent) as progress:
        start_job_call(agent)
        progress.delta("visible ")
        _continue_text(st, TurnRetryState(), SimpleNamespace(content="private"))
        start_job_call(agent)
        progress.delta("failed attempt")
        start_job_call(agent)
        progress.delta("answer")
        assert progress.finish()["final_response"] == "visible answer"


def test_reasoning_after_a_codex_tool_starts_a_new_request_without_exposing_thoughts():
    from agent.transports.codex_app_server_session import TurnResult
    from agent.transports.codex_event_projector import CodexEventProjector

    agent = _agent("codex_app_server", "openai-codex")
    with _job(agent) as progress:
        start_job_call(agent)
        session, turn, projector = _codex_session(agent), TurnResult(), CodexEventProjector()
        for note in [_codex_usage(110, 110), _TOOL, {"method": "item/reasoning/delta", "params": {"delta":"private"}}]:
            session._absorb_notification(turn, projector, note)
        progress.request_usage(CanonicalUsage())
        result = progress.finish()
    assert "private" not in str(result)
    assert (result["api_calls"], result["total_tokens"], result["usage_incomplete"]) == (2, 110, True)


def test_summary_usage_does_not_replace_the_active_turn(monkeypatch):
    from agent.compaction.context_compressor import ContextCompressor
    compressor = ContextCompressor("test", quiet_mode=True, config_context_length=16000)
    agent = _agent(context_compressor=compressor)

    def answer(**kwargs):
        return SimpleNamespace(usage={"prompt_tokens": 100, "completion_tokens": 7},
                               choices=[SimpleNamespace(message=SimpleNamespace(content="summary"), finish_reason="stop")])

    monkeypatch.setattr(compressor, "_summary_call_llm", lambda: answer)
    with _job(agent) as progress:
        start_job_call(agent)
        progress.delta("visible")
        progress.usage(CanonicalUsage(input_tokens=12))
        compressor._call_summary_llm([{"role": "user", "content": "summarize"}], 0)
        result = progress.finish()
    assert result["final_response"] == "visible"
    assert (result["api_calls"], result["total_tokens"], result["usage_incomplete"]) == (2, 119, False)


def test_summary_receipt_skips_other_engines_and_keeps_missing_usage_incomplete():
    from agent.turn_usage import call_job_summary

    compressor = SimpleNamespace(provider="custom", api_mode="chat_completions")
    with _job(_agent(context_compressor=compressor)) as progress:
        payload = {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}
        assert call_job_summary(object(), lambda: payload, {}) is payload
        assert call_job_summary(compressor, lambda: payload, {}) is payload
        assert call_job_summary(compressor, lambda: None, {}) is None
        receipt = progress.finish()
    assert (receipt["api_calls"], receipt["total_tokens"], receipt["usage_incomplete"]) == (2, 10, True)


def test_malformed_usage_does_not_abort_the_stream_or_complete_the_receipt():
    from agent.turn_usage import publish_anthropic_event_usage
    agent = _agent()
    with _job(agent) as progress:
        start_job_call(agent)
        for kind, event in [("message_start", {"message": "bad"}), ("message_delta", {"usage": "bad"})]:
            publish_anthropic_event_usage(agent, {}, kind, event)
        progress.usage(CanonicalUsage())
        result = progress.finish()
    assert result["usage_incomplete"] and "total_tokens" not in result


def test_copied_tool_history_is_not_published_again_after_compaction(monkeypatch):
    import agent.turn_tool_round as rounds
    from agent.compaction.turn.preflight_flow import TurnCompactionGuard
    from tests.agent.test_guardrail_sidecar_prune import _agent as tool_agent, _converse, _tool_use

    agent = tool_agent()
    history = [
        {"role": "assistant", "tool_calls": [{"id": "old", "type": "function",
         "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "old", "name": "read_file", "content": "old result"},
    ]

    class Flushed(Exception):
        pass

    def stop_at_publication(_msg):
        raise Flushed

    monkeypatch.setattr(rounds, "stage_tool_call_message", lambda *args, **kwargs: ({"role":"assistant"}, False))
    agent._flush_messages_to_session_db = lambda *args: True
    agent._emit_interim_assistant_message = stop_at_publication
    with _job(agent) as progress:
        progress.tool(history)
        progress.delta("still visible")
        with pytest.raises(Flushed):
            rounds.run_tool_round(
                agent, assistant_message=_converse(_tool_use("next", path="new")), finish_reason="tool_calls",
                messages=[dict(row) for row in history], conversation_history=[], api_call_count=1, effective_task_id="t",
                user_message="go", system_message="", active_system_prompt="", compression_attempts=0,
                max_compression_attempts=1, final_response=None, failed=False, _turn_exit_reason=None,
                truncated_tool_call_retries=0, current_turn_user_idx=0, turn_compaction_guard=TurnCompactionGuard(),
            )
        result = progress.finish()
    assert result["final_response"] == "still visible"
    assert [m["content"] for m in result["messages"] if m["role"] == "tool"] == ["old result"]


def test_codex_incomplete_turn_keeps_the_visible_prefix():
    from agent.turn_truncation import continue_codex_incomplete
    from tests.agent.test_codex_incomplete_budget_escalation import _agent as codex_agent

    agent = codex_agent()
    partial = SimpleNamespace(content="first ", tool_calls=None, reasoning=None, codex_reasoning_items=None)
    agent._interim_assistant_visible_text.return_value = partial.content
    with _job(agent) as progress:
        start_job_call(agent)
        progress.delta(partial.content)
        continue_codex_incomplete(agent, partial, "incomplete", messages=[{"role": "user", "content": "go"}],
                                  conversation_history=None, api_call_count=1)
        start_job_call(agent)
        progress.delta("second")
        assert progress.finish()["final_response"] == "first second"
