"""Behaviour contracts for window-scaled summarizer input caps (#141150)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.auxiliary_error_policy import stream_negotiation_reraises
from agent.compaction._feasibility import (
    _drop_stale_ceiling,
    check_compression_model_feasibility,
    resolve_aux_context_window_for_runtime,
)
from agent.compaction.attempt import _restore_compressor_attempt_state, _snapshot_compressor_attempt_state
from agent.compaction.context_compressor import ContextCompressor, pin_summary_route
from agent.compaction.modes.prepared import _worker_copy
from agent.compaction.summary_budget import (
    SUMMARY_INPUT_MAX_CHARS_DEFAULT,
    SUMMARY_INPUT_MAX_TOKENS,
    estimate_summary_input_tokens,
    estimate_summary_messages_tokens,
    summary_input_token_limit,
)
from agent.context_default_record import mark_context_defaulted, records_context_defaults
from agent.error_classifier import ClassifiedError, FailoverReason
from agent.model_metadata import estimate_messages_tokens_rough


def _fake_llm_response(text: str = "## Historical Task Snapshot\nDone.\n## Goal\nContinue.") -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message = MagicMock()
    resp.choices[0].message.content = text
    resp.choices[0].finish_reason = "stop"
    return resp


def _make_agent(comp: ContextCompressor) -> SimpleNamespace:
    return SimpleNamespace(
        compression_enabled=True,
        context_compressor=comp,
        model=comp.model,
        provider=comp.provider,
        base_url=comp.base_url,
        api_mode=comp.api_mode or "chat_completions",
        api_key=comp.api_key or "test-key",
        max_tokens=None,
        _aux_compression_context_length_config=None,
        _custom_providers=None,
        _last_feasibility_notice=None,
        _compression_warning=None,
        _compression_feasibility_checked=False,
        _emit_warning=lambda _msg: None,
        _current_main_runtime=lambda: {
            "model": comp.model,
            "provider": comp.provider,
            "base_url": comp.base_url,
            "api_key": comp.api_key or "test-key",
            "api_mode": comp.api_mode or "chat_completions",
        },
        compression_in_place=True,
        compression_checkpoint_required=False,
        max_compression_attempts=3,
        compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction="auto",
        codex_responses_compact_threshold=None,
        codex_app_server_auto_compaction="native",
        compression_lock_refresh_interval=None,
        compression_activity_heartbeat_interval=60.0,
        config_context_length=comp.context_length,
        persist_disabled=True,
        memory_enabled=False,
        user_profile_enabled=False,
        delegate_depth=0,
    )


def _capture_summary_messages(comp: ContextCompressor, turns: list[dict], *, tail_mode: str | None = None):
    if tail_mode is not None:
        comp.tail_mode = tail_mode
    telemetry = comp._begin_compression_telemetry(current_tokens=600_000)
    captured: list[dict] = []

    def _fake_call(**kwargs):
        captured.append(kwargs)
        return _fake_llm_response()

    with patch("agent.compaction.context_compressor.call_llm", side_effect=_fake_call):
        summary = comp._generate_summary(turns)
    assert summary is not None and len(captured) == 1
    return captured[0]["messages"], telemetry


def _blob(messages: list[dict]) -> str:
    return "\n".join(
        (m.get("content") or "") + " " + " ".join(
            (tc.get("function") or {}).get("arguments", "") for tc in (m.get("tool_calls") or ())
        )
        for m in messages
    )


def _large_turns_with_markers() -> tuple[list[dict], str, str]:
    mid_marker = "PLANTED_MIDDLE_DECISION_7741"
    arg_marker = "PLANTED_ARG_TAIL_9923"
    long_body = ("alpha context paragraph " * 250) + mid_marker + (" omega context paragraph" * 250)  # ~12K chars
    long_arg = json.dumps({"path": "agent/compaction/summary.py", "content": ("line of code\n" * 200) + arg_marker})
    turns: list[dict] = [
        {"role": "user", "content": "Investigate and fix the deployment pipeline."},
        {
            "role": "assistant",
            "content": "Checking deployment script.",
            "tool_calls": [
                {"id": "call_arg", "type": "function", "function": {"name": "write_file", "arguments": long_arg}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_arg", "name": "write_file", "content": long_body},
    ]
    for i in range(45):
        turns.append({"role": "user", "content": f"Step {i}: review findings and continue."})
        turns.append({
            "role": "assistant",
            "content": f"Step {i} analysis: " + ("detailed technical reasoning about module state " * 115),
        })
    return turns, mid_marker, arg_marker


def test_1m_main_and_aux_keeps_whole_260k_transcript_and_long_messages():
    """On a confirmed 1M summary route, a ~267K transcript with 12K body + 3K args passes whole."""
    comp = ContextCompressor(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    agent = _make_agent(comp)
    fake_client = SimpleNamespace(base_url="http://localhost:8000/v1", api_key="test-key")
    with (
        patch("agent.auxiliary_client._resolve_task_provider_model", return_value=("custom", "local-1m", None, None, None)),
        patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(fake_client, "local-1m")),
    ):
        check_compression_model_feasibility(agent)

    assert comp._aux_context_window is None  # inherits main -> read live
    assert comp._summary_window_tokens() == 1_000_000

    turns, mid_marker, arg_marker = _large_turns_with_markers()
    messages, telemetry = _capture_summary_messages(comp, turns)
    sent = _blob(messages)
    assert telemetry["summary_input_omitted_chars"] == 0
    assert telemetry["summary_input_elided_record_count"] == 0
    assert mid_marker in sent
    assert arg_marker in sent


def test_aux_128k_with_main_1m_stays_bounded_to_128k():
    """A 128K aux summarizer on a 1M main model must NEVER scale to 1M."""
    comp = ContextCompressor(
        model="main-1m", base_url="http://main.local/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    agent = _make_agent(comp)
    aux_client = SimpleNamespace(base_url="http://aux.local/v1", api_key="aux-key")
    with (
        patch("agent.auxiliary_client._resolve_task_provider_model", return_value=("custom", "aux-128k", None, None, None)),
        patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(aux_client, "aux-128k")),
        patch("agent.model_metadata.get_model_context_length", return_value=128_000),
    ):
        check_compression_model_feasibility(agent)

    assert comp._aux_context_window == 128_000
    assert comp._summary_window_tokens() == 128_000
    assert comp._default_summary_input_cap() == SUMMARY_INPUT_MAX_CHARS_DEFAULT

    turns, mid_marker, arg_marker = _large_turns_with_markers()
    messages, telemetry = _capture_summary_messages(comp, turns)
    assert telemetry["summary_input_omitted_chars"] > 0
    assert mid_marker not in _blob(messages)
    assert arg_marker not in _blob(messages)
    assert estimate_summary_messages_tokens(messages) <= summary_input_token_limit(128_000, comp._compute_summary_budget(turns))


def test_aux_1m_with_main_128k_scales_for_aux_and_drops_on_main_fallback():
    """A 1M aux summarizer on a 128K main model scales to 1M, then drops to 128K if aux fails to main."""
    comp = ContextCompressor(
        model="main-128k", base_url="http://main.local/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=128_000,
    )
    comp._aux_context_window = 1_000_000
    assert comp._summary_window_tokens() == 1_000_000
    assert comp._default_summary_input_cap() == 640_000

    # Simulate aux failure falling back to main (128K).
    comp._summary_model_fallen_back = True
    assert comp._summary_window_tokens() == 128_000
    assert comp._default_summary_input_cap() == SUMMARY_INPUT_MAX_CHARS_DEFAULT


def test_cancel_after_main_fallback_restores_aux_window_automatically():
    """Because the summary window is derived at read time, restoring attempt state restores aux 128K."""
    comp = ContextCompressor(
        model="main-1m", base_url="http://main.local/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    comp._aux_context_window = 128_000
    snapshot = _snapshot_compressor_attempt_state(comp)
    assert comp._summary_window_tokens() == 128_000

    comp._fallback_to_main_for_compression(RuntimeError("aux boom"), "failed", failed_model="aux-128k")
    assert comp._summary_window_tokens() == 1_000_000

    _restore_compressor_attempt_state(comp, snapshot)
    assert comp._summary_model_fallen_back is False
    assert comp._summary_window_tokens() == 128_000


def test_main_window_corrected_after_probe_updates_live():
    """When main summarizes (_aux_context_window=None), a later overflow window correction takes effect immediately."""
    comp = ContextCompressor(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    assert comp._summary_window_tokens() == 1_000_000
    assert comp._default_summary_input_cap() == 640_000

    # Same-route overflow lowers context_length to 128K.
    comp.update_model("local-1m", 128_000, base_url="http://localhost:8000/v1", provider="custom")
    assert comp._summary_window_tokens() == 128_000
    assert comp._default_summary_input_cap() == SUMMARY_INPUT_MAX_CHARS_DEFAULT

    # Switching runtime clears any probed separate aux window.
    comp._aux_context_window = 500_000
    comp.update_model("other-model", 200_000, base_url="http://other.local/v1", provider="custom")
    assert comp._aux_context_window is None


def test_drop_stale_ceiling_clears_aux_window():
    comp = ContextCompressor(
        model="main-1m", base_url="http://main.local/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    comp._aux_context_window = 128_000
    agent = _make_agent(comp)
    _drop_stale_ceiling(agent)
    assert comp._aux_context_window is None


def test_defaulted_256k_window_does_not_scale_above_baseline():
    """An unknown model that fell back to the static 256K default must stay at the 160K baseline."""
    @records_context_defaults
    def _fake_default_resolve(model, base_url="", **_kwargs):
        mark_context_defaulted()
        return 256_000

    # Case 1: main model defaulted to 256K.
    with patch("agent.compaction.context_compressor.get_model_context_length", side_effect=_fake_default_resolve):
        comp = ContextCompressor(model="mystery-unlisted-model-xyz", quiet_mode=True, tail_mode="lean")
        assert comp.context_length == 256_000
    assert comp._summary_window_tokens() is None
    assert comp._default_summary_input_cap() == SUMMARY_INPUT_MAX_CHARS_DEFAULT
    assert comp._effective_message_caps().content_max == 6000

    # Case 2: confirmed 1M main, separate unknown aux defaulted to 256K.
    comp2 = ContextCompressor(
        model="main-1m", base_url="http://main.local/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    agent2 = _make_agent(comp2)
    aux_client = SimpleNamespace(base_url="http://aux.local/v1", api_key="k")
    with (
        patch("agent.auxiliary_client._resolve_task_provider_model", return_value=("custom", "mystery-aux", None, None, None)),
        patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(aux_client, "mystery-aux")),
        patch("agent.model_metadata.get_model_context_length", side_effect=_fake_default_resolve),
    ):
        check_compression_model_feasibility(agent2)
    assert comp2._aux_context_window == 0
    assert comp2._summary_window_tokens() is None
    assert comp2._default_summary_input_cap() == SUMMARY_INPUT_MAX_CHARS_DEFAULT


@pytest.mark.parametrize(
    "kind,unit",
    [
        ("digits", "0123456789" * 500),
        ("hex", "deadbeef0123456789abcdef" * 210),
        ("json", '{"id":123456,"hash":"a1b2c3d4e5f6","items":[1,2,3],"ok":true},' * 80),
        ("chinese", "这是一个用于测试长对话摘要压缩窗口限制的中文消息内容" * 200),
    ],
)
def test_dense_200k_char_transcripts_fit_128k_model(kind: str, unit: str):
    """200K chars of digits, hex, JSON, or Chinese must fit comfortably inside a 128K summary model."""
    comp = ContextCompressor(
        model="small-128k", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=128_000,
    )
    turns = [{"role": "user", "content": f"batch {i}: {unit[:5000]}"} for i in range(42)]
    messages, _telemetry = _capture_summary_messages(comp, turns)
    budget = comp._compute_summary_budget(turns)
    limit = summary_input_token_limit(128_000, budget)
    est = estimate_summary_messages_tokens(messages)
    assert est <= limit, f"{kind}: {est} > {limit}"
    # Hard proof for digits/hex/CJK where 1 char can equal 1 real token: raw dense chars must also stay < 116K.
    if kind in ("digits", "hex", "chinese"):
        total_chars = sum(len(m.get("content") or "") for m in messages)
        assert total_chars < 116_000, f"{kind}: {total_chars}"


@pytest.mark.parametrize(
    "error_text",
    [
        "Error code: 400 - maximum context length is 128000 tokens, however you requested 180000 tokens",
        "Error code: 400 - prompt is too long",
    ],
)
def test_fallback_chain_128k_overflow_retries_once_smaller_and_succeeds(error_text: str):
    """If call_llm routes a large 1M summary request to a smaller fallback that refuses it, retry once smaller."""
    comp = ContextCompressor(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    turns = [
        {"role": "user", "content": f"turn {i}: " + ("detailed architecture discussion " * 300)}
        for i in range(60)  # ~570K chars, fits 1M (~640K cap) on first attempt
    ]
    calls: list[list[dict]] = []

    def _mock_call_llm(**kwargs):
        calls.append(kwargs["messages"])
        if len(calls) == 1:
            raise RuntimeError(error_text)
        return _fake_llm_response()

    with patch("agent.compaction.context_compressor.call_llm", side_effect=_mock_call_llm):
        summary = comp._generate_summary(turns)

    assert summary is not None
    assert len(calls) == 2
    first_est = estimate_summary_messages_tokens(calls[0])
    second_est = estimate_summary_messages_tokens(calls[1])
    assert second_est < first_est * 0.65
    # Unstated refusal caps the retry at today's 160K baseline (~41K tokens) so 50K–64K fallbacks succeed.
    if "128000" not in error_text:
        assert estimate_messages_tokens_rough(calls[1]) < 48_000
    else:
        assert second_est < 120_000


def test_overflow_retry_uses_stated_window_below_half_and_stops_after_one_retry():
    """A small stated window (40K) shrinks well below 0.5x/160K, and a second refusal stops instead of looping."""
    comp = ContextCompressor(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    turns = [
        {"role": "user", "content": f"turn {i}: " + ("detailed architecture discussion " * 300)}
        for i in range(60)
    ]
    calls: list[list[dict]] = []

    def _always_refuse_40k(**kwargs):
        calls.append(kwargs["messages"])
        raise RuntimeError("Error code: 400 - maximum context length is 40000 tokens, requested 150000 tokens")

    with patch("agent.compaction.context_compressor.call_llm", side_effect=_always_refuse_40k):
        summary = comp._generate_summary(turns)

    assert summary is None
    assert len(calls) == 2  # initial attempt + exactly one smaller retry
    retry_chars = sum(len(m.get("content") or "") for m in calls[1][1:-1])
    # Must shrink below 160K (0.5x of 570K would be ~285K; stated 40K drops it under ~105K chars).
    assert retry_chars < 115_000


def test_smaller_retry_falling_back_to_main_preserves_reduced_cap():
    """If a smaller retry on a separate aux model fails with another error and falls back to main, keep the reduced cap."""
    comp = ContextCompressor(
        model="main-1m", base_url="http://main.local/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
        summary_model_override="aux-model",
    )
    comp._aux_context_window = 1_000_000
    turns = [
        {"role": "user", "content": f"turn {i}: " + ("detailed architecture discussion " * 300)}
        for i in range(60)
    ]
    calls: list[list[dict]] = []

    def _aux_fails_on_reduced_retry(**kwargs):
        calls.append(kwargs["messages"])
        if len(calls) == 1:
            raise RuntimeError("Error code: 503 - service unavailable")
        return _fake_llm_response()

    with patch("agent.compaction.context_compressor.call_llm", side_effect=_aux_fails_on_reduced_retry):
        summary = comp._generate_summary(turns, max_input_chars=90_000)

    assert summary is not None
    assert len(calls) == 2
    main_chars = sum(len(m.get("content") or "") for m in calls[1][1:-1])
    assert main_chars <= 95_000


def test_stream_negotiation_reraises_context_overflow_and_payload_too_large():
    for reason in (FailoverReason.context_overflow, FailoverReason.payload_too_large):
        verdict = ClassifiedError(provider="openai", reason=reason, status_code=400, retryable=False)
        assert stream_negotiation_reraises(verdict) is True


def test_1m_window_respects_absolute_input_ceiling():
    """Even on a 1M window, a 1.5M-char transcript is bounded to <= 640K chars and <= 200K rough tokens."""
    comp = ContextCompressor(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    turns = [{"role": "user", "content": f"chunk {i}: " + ("word " * 3000)} for i in range(100)]
    messages, telemetry = _capture_summary_messages(comp, turns)
    assert telemetry["summary_input_omitted_chars"] > 0
    assert estimate_messages_tokens_rough(messages) <= SUMMARY_INPUT_MAX_TOKENS
    transcript_chars = sum(len(m.get("content") or "") for m in messages[1:-1])
    assert transcript_chars <= 640_000 + 2_000


def test_explicit_cap_overrides_are_respected_on_1m_window():
    """Explicit _SUMMARY_INPUT_MAX_CHARS overrides (small, 160K, or 1M) win and skip the 200K cost ceiling."""
    class SmallOverride(ContextCompressor):
        _SUMMARY_INPUT_MAX_CHARS = 25_000
        _CONTENT_MAX = 1_000
        _CONTENT_HEAD = 600
        _CONTENT_TAIL = 200

    comp = SmallOverride(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    assert comp._default_summary_input_cap() == 25_000
    assert comp._effective_message_caps().content_max == 1_000
    turns = [{"role": "user", "content": f"msg {i}: " + ("x" * 2_000)} for i in range(50)]
    messages, telemetry = _capture_summary_messages(comp, turns)
    assert telemetry["summary_input_sampled_chars"] <= 25_000
    assert all(len(m.get("content") or "") <= 26_000 for m in messages[1:-1])

    # Explicit subclass override equal to 160,000 must stay pinned at 160,000 even on a 1M window.
    class Pinned160k(ContextCompressor):
        _SUMMARY_INPUT_MAX_CHARS = 160_000

    pinned = Pinned160k(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    assert pinned._default_summary_input_cap() == 160_000

    # Explicit 1M override must not be cut by the default 200K rough-token cost ceiling.
    big = ContextCompressor(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    big._SUMMARY_INPUT_MAX_CHARS = 1_000_000
    big_turns = [{"role": "user", "content": f"row {i}: " + ("prose content " * 300)} for i in range(260)]  # ~1.1M chars
    big_messages, _ = _capture_summary_messages(big, big_turns)
    sent_chars = sum(len(m.get("content") or "") for m in big_messages)
    assert sent_chars > 900_000


def test_old_signature_subclasses_do_not_crash():
    """Third-party subclasses overriding private summary methods with historical signatures keep working."""
    sample_turns = [
        {"role": "user", "content": "hello " * 300},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "a", "content": "ok"},
    ]
    cases = [
        ("_serialize_records_for_summary", "lean", None, lambda base: (lambda self, turns: base(self, turns))),
        ("_serialize_records_for_summary", "legacy", None, lambda base: (lambda self, turns: base(self, turns))),
        ("_render_tool_args_for_summary", "lean", None, lambda base: (lambda self, arguments: base(self, arguments))),
        ("_turns_input_cap", "lean", None, lambda base: (lambda self: base(self))),
        ("_bounded_previous_summary", "lean", "earlier summary", lambda base: (lambda self: base(self))),
    ]
    for method_name, mode, prev, make_override in cases:
        base = getattr(ContextCompressor, method_name)
        sub_cls = type(f"Sub_{method_name}", (ContextCompressor,), {method_name: make_override(base)})
        comp = sub_cls(
            model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
            quiet_mode=True, tail_mode=mode, config_context_length=1_000_000,
        )
        comp._previous_summary = prev
        with patch("agent.compaction.context_compressor.call_llm", return_value=_fake_llm_response()):
            assert comp._generate_summary(sample_turns) is not None, method_name

    # Subclass overriding _on_summary_failure with main's 4-arg signature must not crash on a failed summary.
    base_fail = ContextCompressor._on_summary_failure

    class SubOnFailure(ContextCompressor):
        def _on_summary_failure(self, e, turns_to_summarize, focus_topic, memory_context):
            return base_fail(self, e, turns_to_summarize, focus_topic, memory_context)

    failing_comp = SubOnFailure(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    with patch("agent.compaction.context_compressor.call_llm", side_effect=RuntimeError("503 service unavailable")):
        assert failing_comp._generate_summary(sample_turns) is None


def test_1m_chinese_hits_200k_rough_token_cost_ceiling():
    """On a 1M window, 800K Chinese chars (1 tok/char) are bounded by the 200K rough-token ceiling, not 640K."""
    comp = ContextCompressor(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    turns = [
        {"role": "user" if i % 2 == 0 else "assistant",
         "content": ("这是一个很长的中文对话内容用来测试压缩" * 300)[:4000]}
        for i in range(200)  # 800K Chinese chars
    ]
    messages, _ = _capture_summary_messages(comp, turns)
    rough = estimate_messages_tokens_rough(messages)
    assert rough <= SUMMARY_INPUT_MAX_TOKENS
    assert sum(len(m.get("content") or "") for m in messages) < 220_000


def test_64k_band_between_window_minus_reserve_and_window_stays_uncut():
    """A <=160K request whose dense estimate sits between window-reserve (57.6K) and window (64K) stays uncut."""
    # ~150K chars of mixed prose+symbols whose dense estimate is ~60K (above 57.6K reserve, below 64K window).
    unit = "check_item(key='alpha', val='beta', note='ok'); "
    turns = [{"role": "user", "content": f"row {i}: " + (unit * 80)} for i in range(38)]
    scaled = ContextCompressor(
        model="small-64k", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=64_000,
    )
    baseline = ContextCompressor(
        model="small-64k", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=64_000,
    )
    baseline._aux_context_window = 0

    msg_scaled, _ = _capture_summary_messages(scaled, turns)
    msg_base, _ = _capture_summary_messages(baseline, turns)
    dense = estimate_summary_messages_tokens(msg_base)
    assert summary_input_token_limit(64_000, scaled._compute_summary_budget(turns)) < dense <= 64_000
    assert msg_scaled == msg_base


def test_iterative_huge_previous_summary_scales_on_1m_and_stays_bounded():
    """On 1M, a 120K previous summary is kept whole (not cut at 80K), while a 2M one is bounded."""
    comp = ContextCompressor(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    comp._previous_summary = "PREV_START " + ("summary sentence. " * 6_500) + " PREV_END"  # ~117K chars
    turns = [{"role": "user", "content": "next step"}]
    messages, _ = _capture_summary_messages(comp, turns)
    tail_prompt = messages[-1]["content"]
    assert "PREV_START" in tail_prompt and "PREV_END" in tail_prompt
    assert "summary input truncated" not in tail_prompt

    # Pathological 2M-char previous summary is bounded well within the 200K rough-token ceiling.
    comp._previous_summary = "HUGE_HEAD " + ("p" * 2_000_000) + " HUGE_TAIL"
    messages2, _ = _capture_summary_messages(comp, turns)
    assert "HUGE_HEAD" in messages2[-1]["content"] and "HUGE_TAIL" in messages2[-1]["content"]
    assert "summary input truncated" in messages2[-1]["content"]
    assert estimate_messages_tokens_rough(messages2) <= SUMMARY_INPUT_MAX_TOKENS


@pytest.mark.parametrize("window", [64_000, 100_000, 128_000, 200_000])
def test_english_and_code_150k_on_small_windows_is_identical_to_baseline(window: int):
    """English and Python transcripts up to ~150K chars on <= 200K windows stay byte-for-byte identical to baseline."""
    english_turns = [
        {"role": "user", "content": f"Question {i}: " + ("Please explain the architecture in detail. " * 90)}
        for i in range(40)  # ~150K chars English
    ]
    code_turns = [
        {"role": "user", "content": f"def fn_{i}(x: int) -> int:\n" + ("    return x + 1  # helper step\n" * 115)}
        for i in range(40)  # ~150K chars Python
    ]
    for turns in (english_turns, code_turns):
        scaled = ContextCompressor(
            model="english-model", base_url="http://localhost:8000/v1", provider="custom",
            quiet_mode=True, tail_mode="lean", config_context_length=window,
        )
        baseline = ContextCompressor(
            model="english-model", base_url="http://localhost:8000/v1", provider="custom",
            quiet_mode=True, tail_mode="lean", config_context_length=window,
        )
        baseline._aux_context_window = 0  # force exact baseline (window unknown -> 160K path)

        msg_scaled, _ = _capture_summary_messages(scaled, turns)
        msg_base, _ = _capture_summary_messages(baseline, turns)
        assert msg_scaled == msg_base


def test_probe_failure_and_unavailable_client_with_separate_aux_store_zero():
    """If the feasibility probe fails or finds no client while a separate aux model is configured, store 0."""
    aux_cfg = {"provider": "custom", "model": "aux-128k", "base_url": "http://aux.local/v1"}

    comp = ContextCompressor(
        model="main-1m", base_url="http://main.local/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    agent = _make_agent(comp)
    with (
        patch("agent.auxiliary_task_config._get_auxiliary_task_config", return_value=aux_cfg),
        patch("agent.auxiliary_client._resolve_task_provider_model", return_value=("custom", "aux-128k", None, None, None)),
        patch("agent.auxiliary_client.get_text_auxiliary_client", side_effect=RuntimeError("probe timeout")),
    ):
        check_compression_model_feasibility(agent)

    assert comp._aux_context_window == 0
    assert comp._summary_window_tokens() is None
    assert comp._default_summary_input_cap() == SUMMARY_INPUT_MAX_CHARS_DEFAULT

    # Unavailable client (returns None, None) with a separate aux model configured also stores 0.
    comp2 = ContextCompressor(
        model="main-1m", base_url="http://main.local/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    agent2 = _make_agent(comp2)
    with (
        patch("agent.auxiliary_task_config._get_auxiliary_task_config", return_value=aux_cfg),
        patch("agent.auxiliary_client._resolve_task_provider_model", return_value=("custom", "aux-128k", None, None, None)),
        patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(None, None)),
        patch("agent.auxiliary_client._try_configured_fallback_for_unavailable_client", return_value=(None, None, "")),
    ):
        check_compression_model_feasibility(agent2)

    assert comp2._aux_context_window == 0
    assert comp2._summary_window_tokens() is None


@pytest.mark.asyncio
async def test_gateway_prepare_compress_passes_aux_context_window():
    """gateway/session_mutation_compress.py copies a probed resident's window or resolves it when cold."""
    from gateway.session_mutation_compress import prepare_compress

    seen_windows: list[int | None] = []
    real_init = ContextCompressor.__init__

    def _capture_compress(self, messages, **_kwargs):
        seen_windows.append(self._aux_context_window)
        return [{"role": "user", "content": "summary", "_compressed_summary": True}]

    row = SimpleNamespace(as_openai_message=lambda: {"role": "user", "content": "hello"})
    store = SimpleNamespace(messages=SimpleNamespace(read_conversation=lambda _t: [row, row, row, row]))
    runtime = {"base_url": "http://main.local/v1", "api_key": "k", "provider": "custom", "api_mode": "chat_completions"}
    policy = SimpleNamespace(config=lambda _a: {"compression": {}, "custom_providers": []}, safe_mode=False)
    resident_comp = ContextCompressor(model="main-1m", quiet_mode=True, config_context_length=1_000_000)
    resident_comp._aux_context_window = 128_000
    resident = SimpleNamespace(context_compressor=resident_comp)
    authority = SimpleNamespace(
        runner=SimpleNamespace(
            _resolve_session_agent_runtime=lambda **_k: ("main-1m", runtime),
            _cached_agent_for=lambda _r: resident,
        )
    )
    live = SimpleNamespace(source=SimpleNamespace(platform="telegram"), route="r1")
    prepared = {"snapshot": {"target": "s1", "receipt": {"policy": "p1"}}}

    with (
        patch("gateway.session_persistence.authority_persistence", return_value=store),
        patch("gateway.session_policy.restore_policy", return_value=policy),
        patch("gateway.session_policy.policy_scope"),
        patch("gateway.session_mutation_compress._plugin_engine", return_value=None),
        patch("gateway.session_mutation_compress._adopt_resident_prepared_summary"),
        patch("agent.compaction.conversation_compression._pre_compress_memory_context", return_value=""),
        patch("agent.compaction.context_compressor.ContextCompressor.__init__", real_init),
        patch("agent.compaction.context_compressor.ContextCompressor.compress", _capture_compress),
        patch("agent.compaction.ui.display.summarize_manual_compression", return_value="ok"),
        patch("agent.compaction.ui.display.engine_outcome", return_value={}),
    ):
        await prepare_compress(authority, live, {}, prepared)
        # Resident without a context_compressor attribute must fall back to resolve_aux_context_window_for_runtime.
        authority.runner._cached_agent_for = lambda _r: SimpleNamespace()
        with patch("agent.compaction._feasibility.resolve_aux_context_window_for_runtime", return_value=192_000):
            await prepare_compress(authority, live, {}, prepared)
        # Cold case (no resident) calls resolve_aux_context_window_for_runtime.
        authority.runner._cached_agent_for = lambda _r: None
        with patch("agent.compaction._feasibility.resolve_aux_context_window_for_runtime", return_value=256_000):
            await prepare_compress(authority, live, {}, prepared)

    assert seen_windows == [128_000, 192_000, 256_000]


def test_foreign_pinned_summary_route_uses_baseline_without_consuming_pin():
    """A stall-fallback route pin for another model must stay on 160K baseline and keep the pin intact."""
    comp = ContextCompressor(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    with pin_summary_route({"model": "fallback-other", "provider": "openrouter"}):
        assert comp._summary_window_tokens() is None
        assert comp._default_summary_input_cap() == SUMMARY_INPUT_MAX_CHARS_DEFAULT
        # Pin was only peeked, not consumed.
        assert comp._peek_pinned_summary_route() == {"model": "fallback-other", "provider": "openrouter"}


def test_prepared_worker_copy_carries_aux_context_window():
    comp = ContextCompressor(
        model="main-1m", base_url="http://main.local/v1", provider="custom",
        quiet_mode=True, tail_mode="lean", config_context_length=1_000_000,
    )
    comp._aux_context_window = 128_000
    worker = _worker_copy(comp)
    assert worker._aux_context_window == 128_000
    assert worker._summary_window_tokens() == 128_000


def test_resolve_aux_context_window_for_runtime_handles_main_separate_and_defaulted():
    main_rt = {"model": "main-1m", "provider": "custom", "base_url": "http://main.local/v1", "api_key": "k"}

    # Same route -> None (inherits main).
    same_client = SimpleNamespace(base_url="http://main.local/v1", api_key="k")
    with (
        patch("agent.auxiliary_client._resolve_task_provider_model", return_value=("custom", "main-1m", None, None, None)),
        patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(same_client, "main-1m")),
    ):
        assert resolve_aux_context_window_for_runtime(main_rt) is None

    # Separate confirmed aux -> positive window.
    aux_client = SimpleNamespace(base_url="http://aux.local/v1", api_key="k")
    with (
        patch("agent.auxiliary_client._resolve_task_provider_model", return_value=("custom", "aux-128k", None, None, None)),
        patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(aux_client, "aux-128k")),
        patch("agent.model_metadata.get_model_context_length", return_value=128_000),
    ):
        assert resolve_aux_context_window_for_runtime(main_rt) == 128_000

    # Separate defaulted aux -> 0.
    @records_context_defaults
    def _default_256k(model, base_url="", **_kwargs):
        mark_context_defaulted()
        return 256_000

    with (
        patch("agent.auxiliary_client._resolve_task_provider_model", return_value=("custom", "mystery-aux", None, None, None)),
        patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(aux_client, "mystery-aux")),
        patch("agent.model_metadata.get_model_context_length", side_effect=_default_256k),
    ):
        assert resolve_aux_context_window_for_runtime(main_rt) == 0


def test_legacy_tail_mode_scales_on_1m_and_bounds_dense_digits_on_128k():
    comp_1m = ContextCompressor(
        model="local-1m", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="legacy", config_context_length=1_000_000,
    )
    turns, mid_marker, arg_marker = _large_turns_with_markers()
    messages_1m, _ = _capture_summary_messages(comp_1m, turns, tail_mode="legacy")
    sent_1m = _blob(messages_1m)
    assert mid_marker in sent_1m and arg_marker in sent_1m
    assert "summary input truncated" not in sent_1m

    comp_128k = ContextCompressor(
        model="small-128k", base_url="http://localhost:8000/v1", provider="custom",
        quiet_mode=True, tail_mode="legacy", config_context_length=128_000,
    )
    digit_turns = [{"role": "user", "content": f"batch {i}: " + ("0123456789" * 500)} for i in range(42)]
    messages_128k, _ = _capture_summary_messages(comp_128k, digit_turns, tail_mode="legacy")
    assert estimate_summary_messages_tokens(messages_128k) <= summary_input_token_limit(
        128_000, comp_128k._compute_summary_budget(digit_turns),
    )


def test_conservative_estimator_bounds_dense_inputs_without_backtracking():
    """Verify conservative density estimates and linear-time behaviour on long alpha runs."""
    assert estimate_summary_input_tokens("a" * 160_000) < 60_000  # ~0.33 tok/char for prose
    assert estimate_summary_input_tokens("0" * 160_000) == 160_000
    assert estimate_summary_input_tokens("deadbeef" * 20_000) == 160_000
    assert estimate_summary_input_tokens("中" * 100_000) == 100_000
    assert estimate_summary_input_tokens('{"a":123,"b":"xyz"}' * 1_000) > 10_000
