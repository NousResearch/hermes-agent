"""Auxiliary adapters report prompt-cache tokens in Chat Completions shape (#152778)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from agent.auxiliary_client import AnthropicAuxiliaryClient, _CodexCompletionsAdapter
from agent.usage_pricing import cache_write_tiers, normalize_usage


class _FinalMessageStream:
    def __init__(self, final_message):
        self._final_message = final_message

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        yield SimpleNamespace(type="message_stop")

    def get_final_message(self):
        return self._final_message


def test_anthropic_auxiliary_client_keeps_cache_usage():
    final_message = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")],
        stop_reason="end_turn",
        usage=SimpleNamespace(
            input_tokens=25, output_tokens=7,
            cache_read_input_tokens=27194, cache_creation_input_tokens=300,
            cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=0, ephemeral_1h_input_tokens=300),
        ),
    )
    messages_api = SimpleNamespace(stream=MagicMock(return_value=_FinalMessageStream(final_message)))
    client = AnthropicAuxiliaryClient(
        SimpleNamespace(messages=messages_api), "claude-sonnet-4-20250514", "sk-test", "https://sse-only.example/v1",
    )

    usage = client.chat.completions.create(messages=[{"role": "user", "content": "summarize"}], max_tokens=16).usage

    # Chat Completions convention: prompt_tokens counts cached and cache-written input too.
    assert (usage.prompt_tokens, usage.total_tokens) == (25 + 27194 + 300, 25 + 27194 + 300 + 7)
    canonical = normalize_usage(usage, api_mode="chat_completions")
    assert (canonical.input_tokens, canonical.cache_read_tokens, canonical.cache_write_tokens) == (25, 27194, 300)
    assert cache_write_tiers(usage) == (("1h", 300),)


def test_codex_adapter_keeps_cached_input_tokens():
    completed = SimpleNamespace(
        id="resp_cached", status="completed",
        output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="ok")])],
        usage=SimpleNamespace(
            input_tokens=9000, output_tokens=3, total_tokens=9003,
            input_tokens_details=SimpleNamespace(cached_tokens=8000, cache_write_tokens=500),
        ),
    )
    responses = SimpleNamespace(create=MagicMock(return_value=completed))
    adapter = _CodexCompletionsAdapter(SimpleNamespace(responses=responses), "gpt-5.6-terra")

    usage = adapter.create(messages=[{"role": "user", "content": "review this"}]).usage

    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (9000, 3, 9003)
    canonical = normalize_usage(usage, api_mode="chat_completions")
    assert (canonical.input_tokens, canonical.cache_read_tokens, canonical.cache_write_tokens) == (500, 8000, 500)
