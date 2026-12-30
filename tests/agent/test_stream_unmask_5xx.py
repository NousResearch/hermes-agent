"""Streaming 5xx unmasking: the non-streaming probe surfaces the provider's real error.

Regression shape (AssemblyAI LLM Gateway, 2026-09): a gateway that validates requests
only on its non-streaming path returns an opaque ``500 something went wrong`` when
streaming the SAME request. _handle_stream_error must re-issue once non-streaming on a
pre-delta 5xx so the actionable 4xx (or a successful response) reaches the user instead
of three identical opaque 500s.

Gating invariants (from cross-vendor review):
- never after partial delivery, on non-5xx, or without an HTTP status
- one probe per 60s window on the AGENT (outer retries build fresh _StreamingCall
  instances, so an instance flag would re-probe every attempt)
- chat-completions wire only (adoption replays chat-completions shapes)
- probe success delivers for the turn WITHOUT latching _disable_streaming
  (a transient gateway 500 must not permanently disable streaming)
- the recovered delivery opens and closes its own stream pair (consumers must never
  see deltas after the failed attempt's terminal on_stream_end)
- user interrupts re-raise; never swallowed
"""
import json
from types import SimpleNamespace

import pytest

from agent import chat_completion_helpers as h


def _make_call(api_kwargs, *, deltas_sent=False, api_mode="chat_completions"):
    call = h._StreamingCall.__new__(h._StreamingCall)
    call.agent = SimpleNamespace(
        provider="custom", model="gpt-5.6-sol", api_mode=api_mode,
        _interrupt_requested=False,
        _is_provider_stream_parse_error=lambda e: False,
        _buffer_status=lambda text: call.buffered.append(text),
        _disable_streaming=False, _stream_5xx_probe_ts=None,
        _fire_stream_delta=lambda text: call.deltas.append(text),
    )
    call.buffered = []
    call.deltas = []
    call.first_delta_fired = {"done": True}
    call.on_first_delta = None
    call._stream_stale_timeout = 180.0
    call.api_kwargs = api_kwargs
    call.result = {"response": None, "error": None, "partial_tool_names": []}
    call.deltas_were_sent = {"yes": deltas_sent}
    call.provider_tool_in_flight = {"yes": False}
    call._request_cancelled = {"value": False}
    call._request_route = call._live_route()
    return call


class _StreamErr(Exception):
    """Stands in for the openai 5xx the stream path raises."""

    def __init__(self, status):
        super().__init__(f"Error code: {status} - something went wrong")
        self.status_code = status


class _ProbeErr(Exception):
    def __init__(self, status):
        super().__init__(f"Error code: {status} - real validation message")
        self.status_code = status


def _run_handle_stream_error(call, e):
    return call._handle_stream_error(e, attempt=2, max_retries=2)


def test_stream_5xx_probe_success_delivers_response_without_latch(monkeypatch):
    call = _make_call({"model": "m", "stream": True, "stream_options": {"x": 1}, "messages": []})
    seen_kwargs = []

    def fake_probe(agent, kwargs):
        seen_kwargs.append((kwargs, call._stream_stale_timeout))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", reasoning_content=None))])

    monkeypatch.setattr(h, "interruptible_api_call", fake_probe)

    handled = not _run_handle_stream_error(call, _StreamErr(500))

    assert handled
    assert call.result["response"] is not None
    assert call.result["error"] is None
    probe_kwargs, stale_during_probe = seen_kwargs[0]
    assert "stream" not in probe_kwargs and "stream_options" not in probe_kwargs
    assert call.deltas == ["ok"]
    # One-turn recovery: streaming is never latched off for the session.
    assert call.agent._disable_streaming is False
    # No chunks arrive during the probe: the stream monitor must not stale-kill it.
    assert stale_during_probe == float("inf") and call._stream_stale_timeout == 180.0
    assert call.buffered and "non-streaming retry succeeded" in call.buffered[0]


def test_stream_5xx_unmasked_by_probe_4xx(monkeypatch):
    call = _make_call({"model": "m", "messages": []})
    real = _ProbeErr(400)

    def fake_probe(agent, kwargs):
        raise real

    monkeypatch.setattr(h, "interruptible_api_call", fake_probe)

    handled = _run_handle_stream_error(call, _StreamErr(500))

    assert not handled  # loop stops, error propagates
    assert call.result["error"] is real  # the REAL validation error replaces the opaque 500
    assert call.result["response"] is None


@pytest.mark.parametrize("error", [
    {"code": "empty_answer", "message": "The model finished without writing an answer."},
    {"message": "The same request to the same model will likely end the same way."},
], ids=["code", "message"])
def test_stream_5xx_that_rules_out_replay_sends_one_request(fake_llm, error):
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import Raw

    fake_llm.push(Raw(status=502, body=json.dumps({"error": error})))
    agent = AIAgent(base_url=fake_llm.base_url, api_key="sk-fake-test", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                    save_trajectories=False, stream_delta_callback=lambda _delta: None)
    try:
        result = agent.run_conversation("hi")
    finally:
        agent.close()

    requests = fake_llm.main_requests()
    assert [request.get("stream", False) for request in requests] == [True]
    assert result["failure_retryable"] is False
    assert error["message"] in result["final_response"]


def _probe_turn(fake_llm, caplog, message, finish, *after, answer_in_reasoning=False):
    """One real turn whose stream dies on a 5xx and whose non-streaming probe answers with ``message``
    verbatim; returns the turn result, visible deltas, reasoning deltas and the turn timing line.
    ``answer_in_reasoning`` opts the fake route into reasoning-only clean-stop promotion."""
    import logging
    from agent.stream_diag import TURN_TRACE, TurnTrace
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import Error, Raw
    body = {"id": "probe", "object": "chat.completion", "created": 1, "model": "fake-model",
            "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
    fake_llm.push(Error(status=500), Raw(body=json.dumps(body)), *after)
    deltas, thoughts = [], []
    agent = AIAgent(base_url=fake_llm.base_url, api_key="sk-fake-test", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                    save_trajectories=False, stream_delta_callback=deltas.append, reasoning_callback=thoughts.append)
    agent._api_max_retries = 2
    if answer_in_reasoning:
        agent._custom_providers = [{"base_url": fake_llm.base_url, "capabilities": {"answer_in_reasoning": True}}]
    token = TURN_TRACE.set(TurnTrace(session_id="s"))
    try:
        with caplog.at_level(logging.INFO, logger="agent.stream_diag"):
            result = agent.run_conversation("hi")
    finally:
        TURN_TRACE.reset(token)
        agent.close()
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("Turn timing:"))
    visible, reasoning = ("".join(d for d in seen if isinstance(d, str)) for seen in (deltas, thoughts))
    return result, visible, reasoning, line  # None deltas are the stream-end signals


def _assistant_rows(result):
    return [m for m in result["messages"] if m.get("role") == "assistant"]


_THOUGHT = {"google": {"thought": True, "thought_signature": "SIG"}}
_TODO = [{"id": "call_1", "type": "function", "function": {"name": "todo", "arguments": "{}"}}]


@pytest.mark.parametrize("content, thought", [
    ("secret plan", "own; secret plan"),
    ([{"type": "text", "text": "secret"}, {"type": "text", "text": "plan"}], "own; secret\nplan"),
], ids=["string", "blocks"])
def test_probe_google_thought_with_tool_stays_reasoning_in_history(fake_llm, caplog, content, thought):
    """A thought-flagged probe reply that also calls a tool: the thought is the row's reasoning (after the
    reply's own reasoning, decoded as intake decodes content), never its content, the answer or a visible delta."""
    from tests.fakes.fake_llm_provider import Text
    result, visible, thoughts, line = _probe_turn(
        fake_llm, caplog, {"content": content, "reasoning_content": "own; ", "extra_content": _THOUGHT,
                           "tool_calls": _TODO}, "tool_calls", Text(text="done", chunk_chars=64))
    assert result["final_response"] == "done"
    tool_row = next(m for m in _assistant_rows(result) if m.get("tool_calls"))
    assert not tool_row.get("content") and tool_row["reasoning"] == thought, tool_row
    assert "secret" not in visible and thought in thoughts, (visible, thoughts)
    assert all("secret" not in (m.get("content") or "") for m in _assistant_rows(result))
    assert " first_output=reasoning " in line, line


def test_probe_google_thought_only_reply_never_becomes_the_answer(fake_llm, caplog):
    from tests.fakes.fake_llm_provider import Text
    after = [Text(text="real answer", chunk_chars=64)] * 4
    result, visible, thoughts, _ = _probe_turn(
        fake_llm, caplog, {"content": "secret plan", "extra_content": _THOUGHT}, "stop", *after)
    assert "secret" not in (result["final_response"] or "") and "secret" not in visible, result["final_response"]
    assert all("secret" not in (m.get("content") or "") for m in _assistant_rows(result)), _assistant_rows(result)
    assert thoughts.startswith("secret plan"), thoughts


@pytest.mark.parametrize("tools", [None, _TODO], ids=["text", "mixed-tool"])
def test_probe_blank_text_blocks_replay_as_history_stores_them(fake_llm, caplog, tools):
    """Text blocks [A, "", B] are shown exactly as the stored row and the answer read them (A\\n\\nB)."""
    from tests.fakes.fake_llm_provider import Text
    blocks = [{"type": "text", "text": t} for t in ("A", "", "B")]
    message = {"content": blocks, **({"tool_calls": tools} if tools else {})}
    after = [Text(text="done", chunk_chars=64)] if tools else []
    result, visible, _, line = _probe_turn(fake_llm, caplog, message, "tool_calls" if tools else "stop", *after)
    row = _assistant_rows(result)[0]
    assert row["content"] == "A\n\nB" and visible.startswith("A\n\nB"), (row, visible)
    if not tools:
        assert result["final_response"] == visible == "A\n\nB"
    assert " first_output=text " in line, line


def test_probe_summary_only_block_is_not_text_before_a_tool_call(fake_llm, caplog):
    """A summary_text-only block is no visible content in history, so it is not replayed and the valid tool
    call is the probe's first output."""
    from tests.fakes.fake_llm_provider import Text
    message = {"content": [{"type": "summary_text", "summary_text": "recap"}], "tool_calls": _TODO}
    result, visible, _, line = _probe_turn(fake_llm, caplog, message, "tool_calls", Text(text="done", chunk_chars=64))
    assert "recap" not in visible and not _assistant_rows(result)[0].get("content"), visible
    assert " first_output=tool " in line, line


_REFUSAL = "I can't help with that."


@pytest.mark.parametrize("content", [[{"type": "text", "text": "partial"}], "   ", [{"type": "text", "text": None}]],
                         ids=["blocks", "blank-string", "null-text"])
def test_probe_content_the_transport_replaces_with_a_refusal_is_not_replayed(fake_llm, caplog, content):
    """List (or blank) content beside a structured refusal and no tool call: intake keeps only the refusal, so
    the replay shows none of the content and the refusal is the probe's first output."""
    result, visible, _, line = _probe_turn(fake_llm, caplog, {"content": content, "refusal": _REFUSAL}, "stop")
    assert " first_output=refusal " in line, line
    assert "partial" not in visible and not visible.strip(), visible
    assert all("partial" not in (m.get("content") or "") for m in _assistant_rows(result)), _assistant_rows(result)
    assert _REFUSAL in (result["final_response"] or ""), result["final_response"]


def test_probe_list_text_beside_a_refusal_and_a_tool_call_stays_visible(fake_llm, caplog):
    """A kept tool call stops the refusal promotion: the text blocks are the stored content and the first output."""
    from tests.fakes.fake_llm_provider import Text
    message = {"content": [{"type": "text", "text": "partial"}], "refusal": _REFUSAL, "tool_calls": _TODO}
    result, visible, _, line = _probe_turn(fake_llm, caplog, message, "tool_calls", Text(text="done", chunk_chars=64))
    tool_row = next(m for m in _assistant_rows(result) if m.get("tool_calls"))
    assert tool_row["content"] == "partial" and visible.startswith("partial"), (tool_row, visible)
    assert result["final_response"] == "done" and " first_output=text " in line, line


def test_probe_google_thought_beside_a_refusal_stays_reasoning_before_the_refusal(fake_llm, caplog):
    """A thought-flagged list reply with a refusal: the thought is reasoning (shown first), the refusal the answer.
    A refused turn is never persisted (``turn_truncation`` refusal path), so history must not carry either."""
    message = {"content": [{"type": "text", "text": "secret plan"}], "refusal": _REFUSAL, "extra_content": _THOUGHT}
    result, visible, thoughts, line = _probe_turn(fake_llm, caplog, message, "stop")
    assert "secret" not in visible and thoughts == "secret plan", (visible, thoughts)
    assert _REFUSAL in (result["final_response"] or "") and "secret" not in result["final_response"]
    assert not _assistant_rows(result), _assistant_rows(result)
    assert " first_output=reasoning " in line, line


@pytest.mark.parametrize("block, reasoning", [
    ({"type": "thinking", "text": "private plan"}, "private plan"),
    ({"type": "thinking", "thinking": "private plan"}, "private plan"),
    ({"type": "reasoning", "text": "private plan"}, "private plan"),
    ({"type": "redacted_thinking", "data": "opaque", "text": "private plan"}, None),
    ({"type": "summary_text", "text": "private plan"}, None),
    ({"type": "reasoning.summary", "summary": "private plan", "text": "private plan"}, None),
], ids=["thinking-text", "thinking", "reasoning", "redacted", "summary_text", "reasoning-summary"])
def test_probe_typed_thinking_block_is_never_visible_text(fake_llm, caplog, block, reasoning):
    """Typed reasoning blocks beside a text block: the replay and the stored row show only the text; readable
    thinking stays reasoning (row + ``reasoning_content`` for provider continuity), redacted/summary text is
    neither the answer nor reasoning."""
    message = {"content": [block, {"type": "text", "text": "answer"}]}
    result, visible, thoughts, line = _probe_turn(fake_llm, caplog, message, "stop")
    row = _assistant_rows(result)[0]
    assert visible == "answer" == result["final_response"] == row["content"], (visible, row)
    assert row.get("reasoning") == reasoning and row.get("reasoning_content") == reasoning, row
    assert (reasoning or "") == thoughts, thoughts
    assert f" first_output={'reasoning' if reasoning else 'text'} " in line, line


def test_probe_untyped_and_output_text_blocks_stay_visible(fake_llm, caplog):
    message = {"content": [{"text": "A"}, {"type": "output_text", "text": "B"}]}
    result, visible, _, line = _probe_turn(fake_llm, caplog, message, "stop")
    assert visible == "A\nB" == result["final_response"] == _assistant_rows(result)[0]["content"], (visible, result)
    assert " first_output=text " in line, line


_SIGNED = {"type": "thinking", "thinking": "signed plan", "signature": "SIG"}


@pytest.mark.parametrize("blocks", [
    [_SIGNED],
    [{"type": "reasoning", "text": "signed plan", "signature": "SIG"}],
    [{"type": "redacted_thinking", "data": "opaque"}, {"type": "thinking", "thinking": "signed plan"}],
    [{"type": "thinking", "thinking": "unsigned plan"}, _SIGNED],
], ids=["signed", "signed-reasoning", "redacted-beside-unsigned", "unsigned-beside-signed"])
def test_probe_signed_thinking_only_stop_is_never_promoted_to_the_answer(fake_llm, caplog, blocks):
    """A clean stop whose content holds only Anthropic-signed thinking, on an ``answer_in_reasoning`` route:
    signed thinking is never the answer (``_promoted_reasoning_answer``), so none of its text reaches the
    answer, a visible delta, the stored reasoning or any assistant row; the turn takes the empty ladder."""
    from tests.fakes.fake_llm_provider import Text
    after = [Text(text="real answer", chunk_chars=64)] * 4
    result, visible, thoughts, _ = _probe_turn(fake_llm, caplog, {"content": blocks}, "stop", *after,
                                               answer_in_reasoning=True)
    assert result["final_response"] == "real answer", result["final_response"]
    assert "plan" not in visible and "plan" not in thoughts, (visible, thoughts)
    for row in _assistant_rows(result):
        assert all("plan" not in str(row.get(k) or "") for k in ("content", "reasoning", "reasoning_content")), row


def test_probe_unsigned_thinking_only_stop_is_promoted_on_a_trusted_route(fake_llm, caplog):
    """Control: unsigned typed thinking on a trusted route is still the promoted answer, never row content."""
    message = {"content": [{"type": "thinking", "thinking": "unsigned answer"}]}
    result, _, thoughts, _ = _probe_turn(fake_llm, caplog, message, "stop", answer_in_reasoning=True)
    assert result["final_response"] == "unsigned answer" == thoughts, (result["final_response"], thoughts)
    assert not _assistant_rows(result)[0].get("content"), _assistant_rows(result)


_SIGNED_FORMATS = [
    [_SIGNED],
    [{"type": "thinking", "text": "signed plan", "signature": "SIG"}],
    [{"type": "reasoning", "text": "signed plan", "signature": "SIG"}],
    [{"type": "redacted_thinking", "data": "opaque", "text": "signed plan"}],
    [{"type": "thinking", "thinking": "unsigned plan"}, _SIGNED],
]
_SIGNED_IDS = ["thinking", "thinking-text", "reasoning-text", "redacted-text", "unsigned-beside-signed"]


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
@pytest.mark.parametrize("blocks", _SIGNED_FORMATS, ids=_SIGNED_IDS)
def test_probe_signed_thinking_veto_survives_a_separate_reasoning_field(fake_llm, caplog, blocks, field):
    """Signed thinking blocks beside a separate ``reasoning_content``/``reasoning`` field, clean stop, trusted
    route: normalization drops the blocks but keeps their veto, so the separate field is never promoted to the
    answer (nor stored as content) and the turn takes the empty ladder to the real answer."""
    from tests.fakes.fake_llm_provider import Text
    after = [Text(text="real answer", chunk_chars=64)] * 4
    message = {"content": blocks, field: "private notes"}
    result, visible, _, _ = _probe_turn(fake_llm, caplog, message, "stop", *after, answer_in_reasoning=True)
    assert result["final_response"] == "real answer", result["final_response"]
    assert "plan" not in visible and "notes" not in visible, visible
    for row in _assistant_rows(result):
        assert "notes" not in str(row.get("content") or "") and "plan" not in str(row.get("content") or ""), row


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
@pytest.mark.parametrize("content", [[{"type": "thinking", "thinking": "unsigned plan"}], None, ""],
                         ids=["unsigned-block", "null", "empty"])
def test_probe_unsigned_stop_still_promotes_a_separate_reasoning_field(fake_llm, caplog, content, field):
    """Control: without a signed block the separate reasoning field is still the promoted answer."""
    message = {"content": content, field: "promoted notes"}
    result, _, _, _ = _probe_turn(fake_llm, caplog, message, "stop", answer_in_reasoning=True)
    assert result["final_response"] == "promoted notes", result["final_response"]
    assert not _assistant_rows(result)[0].get("content"), _assistant_rows(result)


@pytest.mark.parametrize("content", [
    [{"type": "thinking", "thinking": "private plan"}],
    [{"type": "reasoning", "text": "private plan"}],
    [{"type": "thinking", "thinking": "private plan"}, {"type": "text", "text": "partial"}],
], ids=["thinking", "reasoning", "mixed-text"])
def test_probe_typed_thinking_the_refusal_replaces_is_not_replayed(fake_llm, caplog, content):
    """Typed thinking in list content a structured refusal replaces (no tool call): the transport hands intake
    only the refusal, so the replay emits none of that thinking and the refusal is the first output."""
    result, visible, thoughts, line = _probe_turn(fake_llm, caplog, {"content": content, "refusal": _REFUSAL}, "stop")
    assert "private" not in thoughts and "private" not in visible and "partial" not in visible, (visible, thoughts)
    assert " first_output=refusal " in line, line
    assert _REFUSAL in (result["final_response"] or ""), result["final_response"]


def test_probe_reasoning_field_beside_a_refusal_still_replays(fake_llm, caplog):
    """Control: a separate reasoning field survives the refusal swap in intake, so the replay still shows it,
    but typed thinking in the replaced list does not."""
    message = {"content": [{"type": "thinking", "thinking": "private plan"}], "reasoning_content": "kept notes",
               "refusal": _REFUSAL}
    result, visible, thoughts, line = _probe_turn(fake_llm, caplog, message, "stop")
    assert thoughts == "kept notes" and not visible.strip(), (visible, thoughts)
    assert " first_output=reasoning " in line, line
    assert _REFUSAL in (result["final_response"] or ""), result["final_response"]


@pytest.mark.parametrize("extra", [{}, {"reasoning_content": "private notes"}, {"reasoning": "private notes"}])
@pytest.mark.parametrize("content, marker", [
    ([_SIGNED, {"type": "text", "text": "private thought"}], _THOUGHT),
    ("private thought", _THOUGHT),
    ("private thought", {"thought": True}),
], ids=["signed-block", "google-only", "flat-unsigned"])
def test_probe_google_thought_never_promoted(fake_llm, caplog, extra, content, marker):
    from tests.fakes.fake_llm_provider import Text
    message = {"content": content, "extra_content": marker, **extra}
    after = [Text(text="real answer", chunk_chars=64)] * 4
    result, visible, _, _ = _probe_turn(fake_llm, caplog, message, "stop", *after, answer_in_reasoning=True)
    assert result["final_response"] == "real answer"
    assert "private" not in visible and "signed plan" not in visible
    assert all("private" not in (row.get("content") or "") for row in _assistant_rows(result))


def test_probe_google_thought_with_typed_thinking_beside_a_refusal_keeps_both_as_reasoning(fake_llm, caplog):
    """Google: a thought-flagged reply is reasoning before the refusal decision, typed thinking first."""
    message = {"content": [{"type": "thinking", "thinking": "typed "}, {"type": "text", "text": "secret plan"}],
               "refusal": _REFUSAL, "extra_content": _THOUGHT}
    result, visible, thoughts, line = _probe_turn(fake_llm, caplog, message, "stop")
    assert "secret" not in visible and thoughts.startswith("typed") and "secret plan" in thoughts, (visible, thoughts)
    assert _REFUSAL in (result["final_response"] or "") and "secret" not in result["final_response"]
    assert " first_output=reasoning " in line, line
