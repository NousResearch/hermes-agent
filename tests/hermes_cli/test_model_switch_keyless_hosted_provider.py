"""Switching to a hosted provider with no key in scope must fail at switch time.

The runtime resolver returns an empty key (no exception) for a keyless hosted provider, so
``switch_model`` used to report success, pin the empty credential as the session override,
and detonate on the next agent rebuild as a generic "No LLM provider configured" — after a
``/model`` switch and ``/retry``, with no pointer at the actual missing key.
"""

import pytest

from hermes_cli.runtime_provider_missing_key import provider_requires_key


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("openrouter", True),
        ("OpenRouter", True),
        ("anthropic", True),
        ("openai-codex", True),
        ("nous", True),
        ("deepseek", True),
        ("custom", False),
        ("custom:my-endpoint", False),
        ("local", False),
        ("ollama", False),
        ("llamacpp", False),
        ("llama.cpp", False),
        ("bedrock", False),
        ("moa", False),
        ("auto", False),
        ("", False),
        (None, False),
    ],
)
def test_provider_requires_key(provider, expected):
    assert provider_requires_key(provider) is expected


def test_switch_to_keyless_openrouter_fails_at_switch_time(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    from hermes_cli.model_switch import switch_model

    result = switch_model(
        "nvidia/nemotron-3-ultra-550b-a55b:free", "openai-codex", "gpt-5.6-sol",
        current_base_url="https://chatgpt.com/backend-api/codex", current_api_key="codex-token",
        explicit_provider="openrouter")
    assert not result.success
    assert "not connected" in result.error_message
    assert "hermes auth add openrouter" in result.error_message


def test_switch_with_resolved_key_still_succeeds(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-123")
    monkeypatch.setattr(
        "hermes_cli.models_validate.validate_requested_model",
        lambda *a, **k: {"accepted": True, "persist": True, "recognized": True, "message": ""})
    from hermes_cli.model_switch import switch_model

    result = switch_model(
        "nvidia/nemotron-3-ultra-550b-a55b:free", "openai-codex", "gpt-5.6-sol",
        current_base_url="https://chatgpt.com/backend-api/codex", current_api_key="codex-token",
        explicit_provider="openrouter")
    assert result.success, result.error_message
    assert result.api_key == "sk-or-test-123"
    assert result.base_url == "https://openrouter.ai/api/v1"
