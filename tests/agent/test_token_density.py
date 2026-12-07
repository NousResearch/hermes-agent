"""A denser server tokenizer (local Qwen counts ~2x the rough char/4 estimate) must not make
compaction keep twice the tail it means to: the compacted request then stays at the window, the
next tool result overflows it again, and recovery ends in "cannot compress further" plus a session
auto-reset while the server quotes a prompt twice the logged size (#62605).
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.context_compressor import ContextCompressor
from agent.model_metadata import estimate_messages_tokens_rough, estimate_request_tokens_rough
from agent.token_density import note_server_token_count
from agent.turn_overflow import _Recovery, _recover_context_length
from agent.turn_retry_state import TurnRetryState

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


@pytest.mark.parametrize("error_template", [
    # llama.cpp exceed_context_size_error
    "Error code: 400 - {{'error': {{'code': 400, 'message': 'request ({n} tokens) exceeds the available context "
    "size (65536 tokens), try increasing it', 'type': 'exceed_context_size_error', 'n_prompt_tokens': {n}, 'n_ctx': 65536}}}}",
    # vLLM
    "This model's maximum context length is 65536 tokens. However, you requested {n} tokens ({n} in the messages, "
    "0 in the completion). Please reduce the length of the messages or completion.",
    # Anthropic
    "prompt is too long: {n} tokens > 65536 maximum",
])
def _tail_kept_by_overflow_recovery(error_template: str, density: int) -> list[dict]:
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
        approx_tokens=0, compression_attempts=0,
    )
    server_count = density * estimate_request_tokens_rough(api_messages)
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
    """The same overflow quoted at 2x the estimate keeps about half the rough-token tail of one quoted
    at the estimate, so in the server's own count the compacted tail is the size compaction intends."""
    plain = estimate_messages_tokens_rough(_tail_kept_by_overflow_recovery(error_template, density=1))
    dense = estimate_messages_tokens_rough(_tail_kept_by_overflow_recovery(error_template, density=2))
    assert dense <= 0.65 * plain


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
