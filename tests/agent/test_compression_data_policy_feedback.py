from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.ui.display import compression_aborted_warning, summarize_manual_compression
from run_agent import AIAgent

# Long enough that the error code sits past the 220-character cap on the stored error text.
MODEL = "nousresearch/hermes-4-405b-instruct-reasoning-preview-2026-11"


def _data_policy_denied(model: str) -> openai.PermissionDeniedError:
    body = {"error": {
        "message": f"No endpoint for '{model}' meets this request's data-use requirement (no_training). "
                   "Switch to another model.",
        "code": "data_policy_denied", "type": "data_policy_denied", "requirement": ["no_training"],
        "sources": ["request"], "suggested_action": "switch_model",
    }}
    request = httpx.Request("POST", "https://inference-api.nousresearch.com/v1/chat/completions")
    return openai.PermissionDeniedError(f"Error code: 403 - {body}", response=httpx.Response(403, request=request,
                                        json=body), body=body)


def test_refused_compression_points_at_the_compression_model_setting():
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(model=MODEL, provider="nous", quiet_mode=True, protect_first_n=2,
                                       protect_last_n=2)
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(12)]
    with patch("agent.compaction.context_compressor.call_llm", side_effect=_data_policy_denied(MODEL)):
        after = compressor.compress(messages, current_tokens=999_999, force=True)

    feedback = summarize_manual_compression(messages, after, 120_000, 120_000, compression_state=compressor)
    warning = compression_aborted_warning(compressor._last_summary_error)
    assert after == messages and feedback["aborted"] and feedback["blocked_by_data_policy"]
    for text in (feedback["note"], warning):
        assert "auxiliary.compression.model" in text and "/new" in text
        assert "/compress" not in text and "Error code" not in text

    # The refusal arms a cooldown; a later over-threshold check must not offer "/compress to retry" either.
    emitted: list[str] = []
    agent = SimpleNamespace(context_compressor=compressor, _last_ctx_overflow_warn=None,
                            _emit_warning=emitted.append, _touch_activity=lambda *_a, **_k: None)
    AIAgent._warn_context_overflow_blocked(agent, "cooldown: 59s remaining", 120_000, 50_000)
    assert emitted == []
