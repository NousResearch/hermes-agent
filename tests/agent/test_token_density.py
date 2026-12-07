"""A denser server tokenizer (local Qwen counts ~2x the rough char/4 estimate) must not make
compaction keep twice the tail it means to: the compacted request then stays at the window, the
next tool result overflows it again, and recovery ends in "cannot compress further" plus a session
auto-reset while the server quotes a prompt twice the logged size (#62605).

And the reverse: content the provider counts that a different view of the request leaves out
(replayed signed Anthropic thinking, billed at its full size) is not tokenizer density. A request the
provider counts exactly at its route-aware estimate must leave the tail alone.
"""
from __future__ import annotations

import random
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import ContextCompressor
from agent.model_metadata import estimate_messages_tokens_rough, estimate_request_tokens_rough
from agent.conversation_loop import _run_phase
from agent.token_density import note_server_token_count
from agent.turn_api_request import build_api_request
from agent.turn_context import _preflight_request_tokens
from agent.turn_overflow import _calibrated_request_tokens, _Recovery, _recover_context_length
from agent.turn_request_assembly import assemble_api_request
from agent.turn_response_check import check_api_response
from agent.turn_retry_state import TurnRetryState
from agent.turn_usage import ResponseUsageOutcome

_WINDOW = 65_536


def _compressor() -> ContextCompressor:
    return ContextCompressor(
        "qwen4-35b", config_context_length=_WINDOW, base_url="http://127.0.0.1:8080/v1",
        provider="custom", quiet_mode=True,
    )


def _agentic_transcript(rounds: int = 20) -> list[dict]:
    msgs: list[dict] = [{"role": "user", "content": "Read every notes file and summarize."}]
    for i in range(rounds):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{
            "id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": f'{{"path": "n{i}.txt"}}'},
        }]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"obs {i}: " + "wind tide sample " * 470})
    return msgs


def _tail_kept_by_overflow_recovery(error_template: str, density: float) -> list[dict]:
    """Run overflow recovery on one agentic transcript whose rejection quotes ``density`` x the rough
    estimate of the rejected request; return the tail the real compressor's cut keeps."""
    compressor = _compressor()
    messages = _agentic_transcript()
    api_messages = [{"role": "system", "content": "You are Hermes."}, *messages]
    kept: list[dict] = []

    def compress(msgs, *_a, **_k):
        kept[:] = msgs[compressor._find_tail_cut_by_tokens(msgs, 1):]
        return [msgs[0], {"role": "user", "content": "[summary]"}, *kept], None

    agent = SimpleNamespace(
        model="qwen4-35b", log_prefix="", provider="custom", base_url="http://127.0.0.1:8080/v1", tools=None,
        max_tokens=None, context_compressor=compressor, _compress_context=compress,
        _flush_status_buffer=lambda: None, _vprint=lambda *a, **k: None, _persist_session=lambda *a, **k: None,
        _buffer_vprint=lambda *a, **k: None, _buffer_diagnostic_status=lambda *a, **k: None,
    )
    st = _Recovery(
        agent=agent, api_messages=api_messages, system_message=None, effective_task_id="t", api_call_count=3,
        max_compression_attempts=3, messages=messages, active_system_prompt=None, conversation_history=None,
        approx_tokens=0, compression_attempts=0, sent_request_tokens=estimate_request_tokens_rough(api_messages),
    )
    server_count = round(density * estimate_request_tokens_rough(api_messages))
    with patch("agent.turn_overflow.time.sleep", lambda _: None):
        verdict = _recover_context_length(st, TurnRetryState(), error_template.format(n=server_count))
    assert verdict.action == "break" and kept
    return kept


@pytest.mark.parametrize("error_template", [
    # llama.cpp exceed_context_size_error, as the openai SDK renders the 400 body
    "Error code: 400 - {{'error': {{'code': 400, 'message': 'request ({n} tokens) exceeds the available context "
    "size (65536 tokens), try increasing it', 'type': 'exceed_context_size_error', 'n_prompt_tokens': {n}, 'n_ctx': 65536}}}}",
    # vLLM
    "This model's maximum context length is 65536 tokens. However, you requested {n} tokens ({n} in the messages, "
    "0 in the completion). Please reduce the length of the messages or completion.",
    # Anthropic
    "prompt is too long: {n} tokens > 65536 maximum",
])
def test_overflow_quoting_a_denser_count_keeps_a_tail_that_fits_in_the_servers_tokens(error_template):
    """The same overflow quoted at a Qwen-class 2x the estimate (2.03 measured on llama.cpp / vLLM)
    keeps about half the rough-token tail of one quoted at the estimate, so in the server's own count
    the compacted tail is the size compaction intends. A cloud tokenizer's milder density (Claude
    measured 1.09-1.55) never overflowed at the old tail and keeps exactly that tail."""
    plain = _tail_kept_by_overflow_recovery(error_template, density=1.0)
    for claude_like in (1.09, 1.27, 1.46, 1.55):
        assert _tail_kept_by_overflow_recovery(error_template, density=claude_like) == plain
    dense = estimate_messages_tokens_rough(_tail_kept_by_overflow_recovery(error_template, density=2.03))
    assert dense <= 0.65 * estimate_messages_tokens_rough(plain)


def test_measured_density_is_forgotten_with_the_model_and_session_and_never_grows_the_tail():
    """The density belongs to one model's tokenizer in one session: a model switch and /new drop
    it, and an estimate that OVERcounts (images priced high) leaves the tail where it was."""
    compressor = _compressor()
    budget = compressor.tail_token_budget

    note_server_token_count(compressor, 2_000, 4_000)
    assert compressor.tail_token_budget == budget

    note_server_token_count(compressor, 8_000, 4_000)
    assert compressor.tail_token_budget == budget // 2
    compressor.update_model("gpt-5", _WINDOW, base_url="https://api.openai.com/v1", provider="openai")
    assert compressor.tail_token_budget == budget

    note_server_token_count(compressor, 8_000, 4_000)
    compressor.on_session_reset()
    assert compressor.tail_token_budget == budget


# Routes whose replayed reasoning reaches the wire in different carriers: native Anthropic replays
# signed thinking blocks and Claude on a chat-completions relay replays signed reasoning_details, both
# billed at the turn's provider-reported count rather than their readable summary; a chat-completions
# reasoning route echoes reasoning_content as text; a local server sees plain text.
_ROUTES = {
    "anthropic-thinking": dict(api_mode="anthropic_messages", base_url="https://api.anthropic.com",
                               model="claude-opus-4-6", provider="anthropic"),
    "claude-chat-relay": dict(api_mode="chat_completions", base_url="https://inference-api.nousresearch.com/v1",
                              model="anthropic/claude-opus-5.5", provider="nous"),
    "openrouter-reasoning": dict(api_mode="chat_completions", base_url="https://openrouter.ai/api/v1",
                                 model="deepseek/deepseek-v3.2", provider="openrouter"),
    "local": dict(api_mode="chat_completions", base_url="http://127.0.0.1:8080/v1", model="qwen4-35b",
                  provider="custom"),
}


def _route_agent(route: str):
    from run_agent import AIAgent

    with patch("tools.schemas.get_tool_definitions", return_value=[]), \
            patch("tools.schemas.check_toolset_requirements", return_value={}), \
            patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    for key, value in _ROUTES[route].items():
        setattr(agent, key, value)
    agent._use_prompt_caching = False
    agent._current_turn_timestamp = time.time()
    agent._usage_anchor = None
    return agent


def _generated_session(rng: random.Random, route: str) -> tuple[list[dict], str]:
    """A transcript of random shape: reasoning on some turns (signed thinking with a billed count far
    above its readable summary on Anthropic), tool calls and results, image parts, a system prompt
    from tiny to large."""
    def words(n: int) -> str:
        return " ".join(rng.choice(("wind", "tide", "sample", "obs", "delta", "x9")) for _ in range(n))

    messages: list[dict] = [{"role": "user", "content": "start " + words(rng.randint(3, 50))}]
    for i in range(rng.randint(1, 10)):
        turn: dict = {"role": "assistant", "content": words(rng.randint(1, 200))}
        if rng.random() < 0.6:
            thinking = words(rng.randint(5, 80))
            if route == "anthropic-thinking":
                turn["anthropic_content_blocks"] = [
                    {"type": "thinking", "thinking": thinking, "signature": "S" * 300},
                    {"type": "text", "text": turn["content"]},
                ]
                turn["display_metadata"] = {"reasoning_tokens": rng.randint(200, 3000)}
            elif route == "claude-chat-relay":
                turn["reasoning"] = thinking
                turn["reasoning_details"] = [{"type": "reasoning.text", "text": thinking, "signature": "S" * 300,
                                              "format": "anthropic-claude-v1", "index": 0}]
                turn["display_metadata"] = {"reasoning_tokens": rng.randint(200, 3000)}
            else:
                turn["reasoning_content"] = thinking
        if rng.random() < 0.5:
            call = {"id": f"c{i}", "type": "function",
                    "function": {"name": "read_file", "arguments": f'{{"path": "n{i}"}}'}}
            turn["tool_calls"] = [call]
            if "anthropic_content_blocks" in turn:
                turn["anthropic_content_blocks"].append(
                    {"type": "tool_use", "id": f"c{i}", "name": "read_file", "input": {"path": f"n{i}"}})
            messages += [turn, {"role": "tool", "tool_call_id": f"c{i}", "content": words(rng.randint(10, 800))}]
        else:
            messages.append(turn)
        text = words(rng.randint(1, 60))
        if rng.random() < 0.3:
            messages.append({"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 4000}},
            ]})
        else:
            messages.append({"role": "user", "content": text})
    return messages, "You are Hermes. " + words(rng.choice((5, 500, 5000)))


def _assembled_turn(route: str, seed: int):
    """Assemble one real request through the turn loop's own phase runner; return (agent, loop state,
    the provider's count of that request when its tokenizer matches the estimator exactly)."""
    agent = _route_agent(route)
    messages, system = _generated_session(random.Random(f"{route}-{seed}"), route)
    agent._cached_system_prompt = system
    user_idx = max(i for i, m in enumerate(messages) if m["role"] == "user")
    state = SimpleNamespace(
        messages=messages, current_turn_user_idx=user_idx, _ext_prefetch_cache="", _plugin_user_context="",
        moa_config=None, active_system_prompt=system, original_user_message=messages[user_idx]["content"],
        pending_moa_prepared_request=None, request_logger=None,
    )
    _run_phase(assemble_api_request, agent, state)
    return agent, state, _provider_count(agent, messages, system)


def _provider_count(agent, messages: list[dict], system: str) -> int:
    """A provider with no tokenizer difference: text, tools and images at the estimator's rates, and a
    signed reasoning_details replay at the turn's billed count instead of its readable summary (the
    preflight's route-aware estimate already bills native Anthropic thinking that way)."""
    signed = [m for m in messages if m.get("reasoning_details")]
    readable_only = [{k: v for k, v in m.items() if k not in ("reasoning", "reasoning_content")}
                     if m.get("reasoning_details") else m for m in messages]
    return _preflight_request_tokens(agent, readable_only, system) + sum(
        m["display_metadata"]["reasoning_tokens"] for m in signed)


_CORPUS = [(route, seed) for route in _ROUTES for seed in range(8)]


@pytest.mark.parametrize("route,seed", _CORPUS)
def test_a_response_counted_at_the_route_aware_estimate_never_reads_as_a_denser_tokenizer(route, seed):
    """Calibration pairs a response's prompt count with the estimate of the request as assembly sent it
    on its route; a generic re-estimate of api_messages dropped the billed signed-thinking replay and
    read the gap as ~2x density, halving the tail of every Anthropic thinking session."""
    agent, state, provider_count = _assembled_turn(route, seed)
    budget = agent.context_compressor.tail_token_budget
    state.__dict__.update(dict.fromkeys((
        "_retry", "thinking_spinner", "api_kwargs", "conversation_history", "finish_reason", "retry_count",
        "max_retries", "compression_attempts", "max_compression_attempts", "length_continue_retries",
        "truncated_response_parts", "truncated_tool_call_retries", "api_call_count", "api_request_id",
        "effective_task_id", "turn_id", "_preflight_compression_blocked", "_last_preflight_pressure",
    )))
    state._retry, state.api_start_time, state.response = TurnRetryState(), time.time(), object()
    with patch("agent.turn_recovery.validate_response_shape", return_value=(False, None)), \
            patch("agent.turn_usage.note_response_reasoning_tokens"), \
            patch("hermes_cli.observability.shared_metrics_harness.record_reply_finish"), \
            patch("agent.turn_response_check._derive_finish_reason", return_value="stop"), \
            patch("agent.turn_response_check.start_prompt_cache_warming"), \
            patch("agent.turn_response_check.record_response_usage", return_value=ResponseUsageOutcome(
                compression_attempts=0, context_prompt_tokens=provider_count)):
        assert _run_phase(check_api_response, agent, state).action == "break"

    assert agent.context_compressor.server_token_ratio == 1.0
    assert agent.context_compressor.tail_token_budget == budget
    # ...and the estimate is the request itself (the system row's wrapper aside), not an overcount that
    # would mask a real dense tokenizer.
    assert abs(state.sent_request_tokens - provider_count) <= max(48, 0.02 * provider_count)


@pytest.mark.parametrize("route,seed", [c for c in _CORPUS if c[0] in ("anthropic-thinking", "claude-chat-relay")])
def test_an_overflow_quoting_the_route_aware_estimate_never_reads_as_a_denser_tokenizer(route, seed):
    """The overflow path pairs the count the error quotes with the same assembled estimate."""
    agent, state, provider_count = _assembled_turn(route, seed)
    st = _Recovery(
        agent=agent, api_messages=state.api_messages, system_message=None, effective_task_id="t",
        api_call_count=1, max_compression_attempts=3, messages=state.messages, active_system_prompt=None,
        conversation_history=None, approx_tokens=0, compression_attempts=0,
        sent_request_tokens=state.sent_request_tokens,
    )
    _calibrated_request_tokens(st, f"prompt is too long: {provider_count} tokens > 200000 maximum")
    assert agent.context_compressor.server_token_ratio == 1.0


def test_a_model_that_rejected_images_is_measured_on_the_text_it_is_sent():
    """Send-time image stripping for a model that rejected images happens after assembly; the images
    it never receives must leave the denominator too, or their price hides a denser tokenizer."""
    agent = _route_agent("local")
    agent._image_rejecting_models.add(("custom", "qwen4-35b"))
    agent._empty_content_retries, agent._is_user_initiated_turn = 0, False
    messages: list[dict] = []
    for i in range(6):
        messages += [
            {"role": "user", "content": [{"type": "text", "text": f"look at screenshot {i}"},
                                         {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 4000}}]},
            {"role": "assistant", "content": f"screenshot {i} shows the build log " + "wind tide sample " * 120},
        ]
    messages.append({"role": "user", "content": "and now?"})
    agent._cached_system_prompt = "You are Hermes."
    state = SimpleNamespace(
        messages=messages, current_turn_user_idx=len(messages) - 1, _ext_prefetch_cache="", _plugin_user_context="",
        moa_config=None, active_system_prompt="You are Hermes.", original_user_message="and now?",
        pending_moa_prepared_request=None, request_logger=None, system_message="You are Hermes.",
        total_chars=0, retry_count=0, api_call_count=1, api_request_id="r", api_start_time=time.time(),
        effective_task_id="t", turn_id="u",
    )
    _run_phase(assemble_api_request, agent, state)
    with patch.object(agent, "_dump_api_request_debug", lambda *a, **k: None):
        _run_phase(build_api_request, agent, state)
    sent_text = estimate_request_tokens_rough(state.api_messages, tools=agent.tools or None)

    note_server_token_count(agent.context_compressor, 2 * sent_text, state.sent_request_tokens)
    assert agent.context_compressor.server_token_ratio == pytest.approx(2.0, abs=0.05)
