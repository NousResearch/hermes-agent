"""Incompressible request-floor overflows name the real floor and keep the session.

Covers three invariants:
1. Floor invariant & measured accounting: pre-compression skips ONLY when the incompressible floor
   (system prompt + prefill + tool schemas + output reservation) provably meets or exceeds the
   window — using provider-measured prompt tokens when reported, without misclassifying a
   borderline transcript (compressible under short-tail or pluggable context engines) or dense
   tool output whose tokenization skews relative to the rough estimator.
2. Output-reserve separation: ``max_tokens`` output runway is accounted and attributed separately
   from system prompt + tool schemas (both when ``max_tokens`` alone fills the window and when
   prompt overhead + ``max_tokens`` together fill it).
3. Gateway persistence classification: the refusal carries its own non-overflow site failure code
   (``request_floor_exceeds_window``), so the gateway keeps the turn (persisting ``session_meta``,
   the user row when ``agent_persisted=False``, and the failed-turn boundary) even when the copy
   mentions context size or window, without triggering auto-reset.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent.context_compressor import ContextCompressor
from agent.error_surface import LAYER_PROVIDER, build_error_surface_from_result
from agent.model_metadata import estimate_messages_tokens_rough, estimate_request_tokens_rough
from agent.model_metadata_cache import parse_prompt_tokens_from_error
from agent.turn_failure_copy import FAILED_TURN_DISPLAY_KIND
from agent.turn_overflow import _Recovery, _recover_context_length
from agent.turn_retry_state import TurnRetryState
from gateway.run_turn_context_overflow import is_context_overflow_failure_result

_WINDOW = 65_536
# llama.cpp's exact body shape from the field report (n_ctx = the pinned 65,536 window).
_LLAMA_OVERFLOW = (
    "Error code: 400 - {'error': {'code': 400, 'message': 'request (130944 tokens) exceeds the "
    "available context size (65536 tokens), try increasing it', 'type': 'exceed_context_size_error', "
    "'n_prompt_tokens': 130944, 'n_ctx': 65536}}"
)
_BARE_OVERFLOW = "Error code: 400 - context length exceeded"


def _make_tools(target_tokens: int) -> list[dict]:
    """Build real OpenAI tool schemas whose rough estimate is near ``target_tokens``."""
    if target_tokens <= 0:
        return []
    # _estimate_tools_tokens_rough sums name + description + compact JSON params and divides by 4.
    per_tool_chars = max(1, (target_tokens * 4) // 10)
    return [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": "d" * per_tool_chars,
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for i in range(10)
    ]


def _make_system_prompt(target_tokens: int) -> str:
    return "s" * (target_tokens * 4) if target_tokens > 0 else ""


def _tiny_transcript() -> list[dict]:
    return [{"role": "user", "content": "[Note: model was just switched to inkling2]"}]


def _recovery(
    messages: list[dict],
    *,
    window: int = _WINDOW,
    system_prompt: str = "You are Hermes.",
    tools: list[dict] | None = None,
    max_tokens: int | None = None,
    compressor=None,
    compress_fn=None,
    compress_calls: list[int] | None = None,
) -> _Recovery:
    def _default_compress(msgs, system, **_kw):
        if compress_calls is not None:
            compress_calls.append(len(msgs))
        if compress_fn is not None:
            return compress_fn(msgs, system)
        return msgs, system

    api_messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
        dict(m) for m in messages
    ]
    approx = estimate_request_tokens_rough(api_messages, tools=tools or None)
    ctx_comp = compressor or SimpleNamespace(context_length=window, update_model=lambda **kw: None)
    agent = SimpleNamespace(
        model="inkling2", provider="custom", base_url="http://kuppam:8080/v1", api_key="k",
        api_mode="chat_completions", tools=tools, max_tokens=max_tokens, prefill_messages=None,
        session_id="s", log_prefix="", _interrupt_requested=False,
        context_compressor=ctx_comp,
        _compress_context=_default_compress,
        _buffer_vprint=lambda *a, **k: None, _buffer_diagnostic_status=lambda *a, **k: None,
        _flush_status_buffer=lambda: None, _vprint=lambda *a, **k: None,
        _persist_session=lambda *a: None,
        _adopt_nous_key_before_expiry=lambda: None,
        _try_strip_image_parts_from_tool_messages=lambda *a, **k: False,
    )
    return _Recovery(
        agent=agent, api_messages=api_messages, system_message=system_prompt,
        active_system_prompt=system_prompt, effective_task_id="t", api_call_count=1,
        max_compression_attempts=3, messages=list(messages), conversation_history=list(messages),
        approx_tokens=approx, compression_attempts=0,
    )


@pytest.mark.parametrize("error_msg, expected", [
    (_LLAMA_OVERFLOW, 130_944),
    ("Error code: 400 - prompt is too long: 130944 tokens > 65536 maximum", 130_944),
    ("This model's maximum context length is 65536 tokens. However, your messages resulted in 88123 tokens.", 88_123),
    ("maximum context length is 65536 tokens (70000 in the messages, 4096 in the completion)", 70_000),
    ("maximum context length of 65536 tokens. You requested a total of 74000 tokens: 70000 tokens from the input messages and 4000 tokens for the completion", 70_000),
    ("maximum context length is 65536 tokens (50000 of text input, 25000 of tool input, 4096 in the output)", 75_000),
    ("Unable to submit request because the input token count is 72000 but model only supports up to 65536.", 72_000),
    ("length of prompt_tokens (51353) must be less than max_seq_len (32768)", 51_353),
    ("This model's maximum context length is 65536 tokens. However, the prompt contains 70100 input tokens.", 70_100),
    # vLLM's "at least N" is derived from window + 1 - max_tokens, not a measurement.
    ("This model's maximum context length is 65536 tokens. However, the prompt contains at least 61441 input tokens.", None),
    (_BARE_OVERFLOW, None),
])
def test_parse_prompt_tokens_from_error(error_msg, expected):
    assert parse_prompt_tokens_from_error(error_msg) == expected


def test_field_report_llama_floor_uses_measured_count_and_keeps_session():
    """Real estimator (~92K local schemas) + llama.cpp measured 130,944 prompt tokens on a 65K
    window: zero compression passes, reports the measured count, stamps non-overflow site code."""
    calls: list[int] = []
    tools = _make_tools(92_000)
    st = _recovery(_tiny_transcript(), tools=tools, compress_calls=calls)

    result = _recover_context_length(st, TurnRetryState(), _LLAMA_OVERFLOW).result

    assert result["failed"] is True
    assert calls == []
    assert not result.get("compression_exhausted")
    assert result["failure_reason"] == "request_floor_exceeds_window"
    assert result["failure_retryable"] is False
    surface = build_error_surface_from_result(result, provider="custom", model="inkling2")
    assert surface["code"] == "request_floor_exceeds_window"
    assert surface["layer"] == LAYER_PROVIDER
    assert surface["retryable"] is False
    response = result["final_response"]
    assert "130,944" in response
    assert "system prompt and enabled tool schemas alone exceed" in response
    assert "65,536-token window" in response
    assert "grown too long" not in response and "conversation is too long" not in response


def test_dense_schemas_undercounted_locally_still_caught_via_provider_measurement():
    """When dense JSON schemas estimate under the window locally (~55K) but the provider measures
    75,000 prompt tokens against a tiny transcript, the measured lower bound still proves the floor."""
    calls: list[int] = []
    tools = _make_tools(55_000)
    st = _recovery(_tiny_transcript(), tools=tools, compress_calls=calls)
    error = (
        "Error code: 400 - {'error': {'message': 'request (75000 tokens) exceeds the available "
        "context size (65536 tokens)', 'n_prompt_tokens': 75000, 'n_ctx': 65536}}"
    )

    result = _recover_context_length(st, TurnRetryState(), error).result

    assert result["failed"] is True
    assert calls == []
    assert result["failure_reason"] == "request_floor_exceeds_window"
    assert "75,000" in result["final_response"]


@pytest.mark.parametrize("error_msg", [
    _BARE_OVERFLOW,
    "Error code: 400 - {'error': {'message': 'request (65536 tokens) exceeds the available context size (65536 tokens)', 'n_prompt_tokens': 65536, 'n_ctx': 65536}}",
])
def test_overhead_below_window_with_marginal_transcript_still_compresses(error_msg):
    """Concrete probe from review: 59.7K overhead (< 65,536) + 5.8K transcript (~8.9% of window)
    = 65.5K total. Fixed floor does NOT exceed window, so compression MUST run."""
    calls: list[int] = []
    tools = _make_tools(59_700)
    messages = [{"role": "user", "content": "m" * (5_800 * 4)}]
    st = _recovery(messages, tools=tools, compress_calls=calls)

    _recover_context_length(st, TurnRetryState(), error_msg)

    assert calls, "overhead below the window must not skip compression"


def test_real_context_compressor_short_tail_recovers_small_transcript_overflow(monkeypatch):
    """Real ContextCompressor (protect_last_n=3, protect_first_n=1) with an 11-row tool-heavy
    transcript (~5K tokens, < 10% of 65K window) and ~60.6K overhead: must NOT skip compression,
    and real compression shrinks the transcript so the retry fits below the window."""
    monkeypatch.setattr("agent.turn_interrupt_exit.interruptible_backoff_sleep", lambda *a, **k: None)
    compressor = ContextCompressor(
        model="inkling2",
        config_context_length=_WINDOW,
        protect_first_n=1,
        protect_last_n=3,
    )
    compressor._generate_summary = lambda *_a, **_kw: "Summary of earlier tool runs."

    messages: list[dict] = [{"role": "user", "content": "Investigate the failing service."}]
    for i in range(4):
        messages.append({
            "role": "assistant",
            "content": f"Step {i}",
            "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
        })
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"output-{i} " + ("x" * 4_400)})
    messages.append({"role": "assistant", "content": "Checked logs."})
    messages.append({"role": "user", "content": "Summarize root cause."})
    assert len(messages) == 11
    before_msg_tokens = estimate_messages_tokens_rough(messages)
    assert 4_000 < before_msg_tokens < _WINDOW * 0.1

    tools = _make_tools(_WINDOW - before_msg_tokens + 200)
    calls: list[int] = []

    def _run_real_compress(msgs, system):
        return compressor.compress(msgs, current_tokens=estimate_request_tokens_rough(msgs, tools=tools)), system

    st = _recovery(
        messages,
        tools=tools,
        compressor=compressor,
        compress_fn=_run_real_compress,
        compress_calls=calls,
    )
    error = (
        f"Error code: 400 - request ({_WINDOW + 200} tokens) exceeds the available context size "
        f"({_WINDOW} tokens)"
    )

    verdict = _recover_context_length(st, TurnRetryState(), error)

    assert calls == [11], "real compressor must run when fixed overhead is below the window"
    assert verdict.action == "break", "compressed transcript must trigger retry"
    after_msg_tokens = estimate_messages_tokens_rough(verdict.messages)
    assert after_msg_tokens < before_msg_tokens
    assert estimate_request_tokens_rough(
        [{"role": "system", "content": "You are Hermes."}] + verdict.messages, tools=tools,
    ) < _WINDOW


def test_dense_tool_output_skew_does_not_false_positive_into_floor_refusal():
    """45K real overhead + 10K estimated transcript (simulating 35K real dense tool output ->
    provider measured 80K): 80K - 4*10K = 40K < 65K, so compression MUST still run."""
    calls: list[int] = []
    tools = _make_tools(45_000)
    messages = [{"role": "tool", "tool_call_id": "c1", "content": "{}" * 20_000}]
    st = _recovery(messages, tools=tools, compress_calls=calls)
    error = (
        "Error code: 400 - {'error': {'message': 'request (80000 tokens) exceeds the available "
        "context size (65536 tokens)', 'n_prompt_tokens': 80000, 'n_ctx': 65536}}"
    )

    _recover_context_length(st, TurnRetryState(), error)

    assert calls, "dense tool output must not be misattributed to the prompt floor"


def test_output_reservation_alone_filling_window_is_attributed_to_max_tokens():
    """Concrete probe from review: tiny system prompt + 9-token transcript + max_tokens=65,536
    on a 65,536 window must blame max_tokens output reservation, NOT system prompt/tool schemas."""
    calls: list[int] = []
    st = _recovery(
        [{"role": "user", "content": "hello"}],
        system_prompt="hi",
        tools=None,
        max_tokens=_WINDOW,
        compress_calls=calls,
    )

    result = _recover_context_length(st, TurnRetryState(), _BARE_OVERFLOW).result

    assert result["failed"] is True
    assert calls == []
    assert not result.get("compression_exhausted")
    assert result["failure_reason"] == "request_floor_exceeds_window"
    response = result["final_response"]
    assert "max_tokens=65,536" in response
    assert "output" in response.lower()
    assert "system prompt and enabled tool schemas alone exceed" not in response


def test_combined_prompt_floor_and_output_reserve_reports_both_components():
    """52K prompt overhead (< 65K) + 16,384 max_tokens (< 65K) = ~68.4K >= 65K: compression cannot
    help, and copy must separate prompt overhead from max_tokens rather than blaming schemas alone."""
    calls: list[int] = []
    tools = _make_tools(52_000)
    st = _recovery(
        _tiny_transcript(),
        tools=tools,
        max_tokens=16_384,
        compress_calls=calls,
    )
    error = (
        "Error code: 400 - {'error': {'message': 'request (52500 tokens) exceeds the available "
        "context size (65536 tokens)', 'n_prompt_tokens': 52500, 'n_ctx': 65536}}"
    )

    result = _recover_context_length(st, TurnRetryState(), error).result

    assert result["failed"] is True
    assert calls == []
    assert result["failure_reason"] == "request_floor_exceeds_window"
    response = result["final_response"]
    assert "16,384" in response and "max_tokens" in response
    assert "system prompt and enabled tool schemas alone exceed" not in response


def test_request_under_window_is_not_a_floor_overflow():
    calls: list[int] = []
    st = _recovery(_tiny_transcript(), system_prompt=_make_system_prompt(5_000), tools=None, compress_calls=calls)
    # Local server with unexplained small rejection hits the transient server-busy branch or
    # hosted server compresses — either way, never request_floor_exceeds_window.
    st.agent.base_url = "https://api.example.com/v1"
    st.agent.provider = "openrouter"

    _recover_context_length(st, TurnRetryState(), _BARE_OVERFLOW)

    assert calls, "an under-window request must follow the normal compression path"


def test_unmeasured_local_estimate_floor_overflow_reports_local_estimate_basis():
    """Without a provider token count, a provably oversized local floor still fails fast
    with zero compression passes and labels the figure as a local estimate."""
    calls: list[int] = []
    st = _recovery(_tiny_transcript(), tools=_make_tools(92_000), compress_calls=calls)

    result = _recover_context_length(st, TurnRetryState(), _BARE_OVERFLOW).result

    assert result["failed"] is True
    assert calls == []
    assert not result.get("compression_exhausted")
    assert result["failure_reason"] == "request_floor_exceeds_window"
    assert "local estimate" in result["final_response"]


def test_unmeasured_borderline_floor_tries_compression_then_names_floor_on_noop():
    """When measured_input is absent, fixed overhead is just above the window (67K vs 65K,
    within ±30% rough tolerance), and the transcript is non-trivial (~3K), compression tries
    first; if it cannot shrink, the post-compression gate still names the floor instead of
    blaming the conversation and setting compression_exhausted."""
    calls: list[int] = []
    messages = [{"role": "user", "content": "m" * (3_000 * 4)}]
    st = _recovery(messages, tools=_make_tools(67_000), compress_calls=calls)

    result = _recover_context_length(st, TurnRetryState(), _BARE_OVERFLOW).result

    assert calls == [1], "borderline unmeasured floor must let compression attempt first"
    assert result["failed"] is True
    assert not result.get("compression_exhausted")
    assert result["failure_reason"] == "request_floor_exceeds_window"


def test_media_bearing_conversation_is_not_skipped_before_compression():
    """An image in the conversation can carry uncalibrated token cost that compression/aging
    can reclaim; when fixed overhead alone is below the window, do not skip compression."""
    calls: list[int] = []
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "describe this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }]
    st = _recovery(messages, tools=_make_tools(55_000), compress_calls=calls)
    error = (
        "Error code: 400 - {'error': {'message': 'request (80000 tokens) exceeds the available "
        "context size (65536 tokens)', 'n_prompt_tokens': 80000, 'n_ctx': 65536}}"
    )

    _recover_context_length(st, TurnRetryState(), error)

    assert calls, "media-bearing turns must not skip compression when local fixed overhead fits"


def test_tiny_prompt_cannot_be_blamed_for_huge_provider_count():
    """A 40-token prompt + tools cannot physically tokenize to 200K tokens; the plausibility
    bound must route through normal compression instead of blaming system prompt/tools."""
    calls: list[int] = []
    st = _recovery(_tiny_transcript(), system_prompt="You are helpful.", tools=None, compress_calls=calls)
    error = "Error code: 400 - prompt is too long: 200000 tokens > 65536 maximum"

    _recover_context_length(st, TurnRetryState(), error)

    assert calls, "tiny fixed prompt must not be blamed for an implausibly large provider count"


def test_floor_refusal_is_never_reclassified_as_gateway_overflow_and_persists_turn(tmp_path):
    """Even though the copy literally mentions 'context size' and 'window', the semantic site code
    keeps is_context_overflow_failure_result False so the gateway persists session_meta, user rows
    on the agent_persisted=False fallback (#140823), and the failed-turn boundary."""
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, SessionStore
    from persistence_assembly import close_stores_under
    from tests.fixtures.storage_read import transcript_rows

    tools = _make_tools(92_000)
    st = _recovery(_tiny_transcript(), tools=tools)
    floor_result = _recover_context_length(st, TurnRetryState(), _LLAMA_OVERFLOW).result

    # Confirm the copy actually contains the overflow substring that used to misfire under format_error.
    assert "context size" in floor_result["final_response"].lower()
    assert is_context_overflow_failure_result(floor_result, history_len=0) is False
    assert is_context_overflow_failure_result(floor_result, history_len=407) is False

    async def check_persistence(agent_persisted: bool, chat_id: str) -> None:
        store = SessionStore(tmp_path / f"sessions_{chat_id}", GatewayConfig())
        runner = object.__new__(GatewayRunner)
        runner.session_store = store
        runner._session_db = object() if agent_persisted else None

        async def noop(*_a, **_k):
            return None

        runner._refresh_agent_cache_message_count = noop
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, user_id="u")
        entry = store.get_or_create_session(source)
        sid = entry.session_id
        db = store._persistence_for_session_id(sid)

        agent_result = {
            **floor_result,
            "agent_persisted": agent_persisted,
            "history_offset": 0,
            "last_prompt_tokens": 0,
        }
        failed, hidden, overflow = runner._hmwa_classify_turn_failure(agent_result, [], entry)
        assert failed is True and hidden is False and overflow is False

        await runner._hmwa_persist_turn_transcript(
            event=MessageEvent(text="hello", source=source, message_id=f"m-{chat_id}"),
            source=source,
            session_entry=entry,
            session_key=entry.session_key,
            agent_result=agent_result,
            agent_messages=[],
            prepared=runner._PreparedTurn([], "", "hello", None, None, None, sid, "o"),
            response=floor_result["final_response"],
            agent_failed_early=failed,
            hidden_reasoning_incomplete=hidden,
            is_context_overflow_failure=overflow,
        )

        all_rows = transcript_rows(db, sid)
        assert any(r["role"] == "session_meta" for r in all_rows), "fresh session must write session_meta"
        conv_rows = [r for r in all_rows if r["role"] != "session_meta"]
        if not agent_persisted:
            assert [r["role"] for r in conv_rows] == ["user", "assistant"]
            assert conv_rows[-1]["display_kind"] == FAILED_TURN_DISPLAY_KIND
        close_stores_under(db.scope.profile_dir)

    asyncio.run(check_persistence(agent_persisted=False, chat_id="no_handle"))
    asyncio.run(check_persistence(agent_persisted=True, chat_id="fresh_persisted"))
