"""User-visible summary when fallback_providers entries are skipped before any call (#143148)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from agent.fallback_notice import _fallback_skip_reason_text
from agent.turn_recovery import max_retries_exhausted_result
from run_agent import AIAgent


def _make_agent(fallback_model=None):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key",
            provider="deepseek",
            base_url="https://api.deepseek.com",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=fallback_model,
        )
        agent.client = None
        return agent


def _billing_exhausted(agent, *, notices, fallback_active: bool = False):
    agent._turn_skipped_fallback_keys = set()
    agent._turn_skipped_fallback_notices = list(notices)
    agent._provider_fallback_active = fallback_active

    class _BillingAgent:
        log_prefix = ""
        verbose = False
        verbose_logging = False
        provider = "deepseek"
        model = "deepseek-chat"
        base_url = "https://api.deepseek.com"
        max_iterations = 30
        suppress_status_output = True

        def _summarize_api_error(self, error):
            return str(error)

        def __getattr__(self, name):
            return getattr(agent, name)

    shell = _BillingAgent()
    shell._turn_skipped_fallback_notices = list(notices)
    error = type("E", (Exception,), {"status_code": 402})("Insufficient Balance")
    classified = classify_api_error(error, provider="deepseek", model="deepseek-chat")
    assert classified.reason == FailoverReason.billing
    return max_retries_exhausted_result(
        shell, error, classified, attempts=1, is_rate_limited=False, error_msg=str(error),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None,
        api_call_count=1, approx_tokens=10, provider="deepseek",
        base_url="https://api.deepseek.com", model="deepseek-chat",
    )


class TestSkippedFallbackFooter:
    def test_terminal_response_lists_provider_model_and_reason(self):
        agent = _make_agent(fallback_model=[{"provider": "nous", "model": "m1"}])
        result = _billing_exhausted(
            agent,
            notices=[("nous", "m1", "not signed in to Nous Portal")],
        )
        text = result["final_response"]
        assert "Fallback entries not tried:" in text
        assert "m1 via nous" in text
        assert "Nous Portal" in text

    def test_footer_suppressed_after_successful_fallback_switch(self):
        agent = _make_agent(fallback_model=[{"provider": "nous", "model": "m1"}])
        result = _billing_exhausted(
            agent,
            notices=[("nous", "m1", "not signed in to Nous Portal")],
            fallback_active=True,
        )
        assert "Fallback entries not tried:" not in result["final_response"]

    def test_footer_empty_without_configured_chain(self):
        agent = _make_agent(fallback_model=None)
        result = _billing_exhausted(
            agent,
            notices=[("nous", "m1", "not signed in to Nous Portal")],
        )
        assert "Fallback entries not tried:" not in result["final_response"]

    def test_secrets_redacted_from_reason_text(self):
        agent = _make_agent(fallback_model=[{"provider": "custom", "model": "m1"}])
        result = _billing_exhausted(
            agent,
            notices=[("custom", "m1", "api key sk-super-secret-key-rejected by host")],
        )
        text = result["final_response"]
        assert "sk-super-secret-key-rejected" not in text

    @pytest.mark.parametrize(
        "provider,model",
        [
            ("openrouter", "openai/gpt-5"),
            ("openrouter", "deepseek/deepseek-v4.1-flash"),
            ("openrouter", "anthropic/claude-sonnet-5.6"),
            ("openrouter", "claude-sonnet-5-6"),
            ("openrouter", "meta-llama/Llama-3.3-70B-Instruct"),
            ("openrouter", "qwen3-coder:480b-cloud"),
            ("openrouter", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"),
            ("fireworks", "accounts/fireworks/models/kimi-k2-instruct"),
            ("nous", "m1"),
            ("openrouter", "m1"),
            ("custom:my-server", "m1"),
        ],
    )
    def test_route_labels_passthrough(self, provider, model):
        agent = _make_agent(fallback_model=[{"provider": provider, "model": model}])
        result = _billing_exhausted(
            agent,
            notices=[(provider, model, "provider is not configured")],
        )
        text = result["final_response"]
        assert f"{model} via {provider}" in text

    @pytest.mark.parametrize(
        "provider,model,forbidden",
        [
            (
                "https://bob:p@ssw0rd@db.example.com/app",
                "https://alice:secret@api.example.com/v1",
                ("alice", "secret", "bob", "ssw0", "sw0r", "w0rd", "p@ss"),
            ),
            ("openrouter", "http://127.0.0.1:8000/v1", ("127.", "8000")),
            (
                "openrouter",
                "sk-ant-api03-super-secret-tail-value",
                ("super", "cret", "tail", "api03"),
            ),
            ("openrouter", "sk-proj-" + "x" * 40, ("xxxx", "proj")),
            ("openrouter", "ghp_" + "a" * 40, ("ghp_", "aaaa")),
            ("openrouter", "AIza" + "b" * 35, ("AIza", "bbbb")),
        ],
    )
    def test_route_labels_custom_endpoint(self, provider, model, forbidden):
        agent = _make_agent(fallback_model=[{"provider": provider, "model": model}])
        result = _billing_exhausted(
            agent,
            notices=[(provider, model, "provider is not configured")],
        )
        text = result["final_response"]
        assert "(custom endpoint)" in text
        for frag in forbidden:
            assert frag not in text

    def test_unknown_skip_reason_not_available(self):
        assert _fallback_skip_reason_text("totally_unknown_code") == "not available"
        assert "totally" not in _fallback_skip_reason_text("totally_unknown_code")

    def test_could_not_be_started_reason_from_code(self):
        assert _fallback_skip_reason_text("could_not_be_started") == "could not be started"

    def test_bind_failure_reason_without_exception_text(self):
        agent = _make_agent(
            fallback_model=[{"provider": "nous", "model": "m1"}, {"provider": "custom", "model": "m2"}],
        )
        result = _billing_exhausted(
            agent,
            notices=[
                ("nous", "m1", "not signed in to Nous Portal"),
                ("custom", "m2", "could not be started"),
            ],
        )
        text = result["final_response"]
        assert "Fallback entries not tried:" in text
        assert "could not be started" in text
        assert "RuntimeError" not in text

    def test_second_turn_marks_reason_as_checked_earlier(self):
        import agent.chat_completion_helpers as cch

        assert hasattr(cch, "_record_fallback_skip"), "skipped fallback recording is not implemented"
        agent = _make_agent(fallback_model=[{"provider": "nous", "model": "m1"}])
        fb = {"provider": "nous", "model": "m1"}
        fb_key = ("nous", "m1", "")
        unavailable = agent._unavailable_fallback_keys = set()
        cch._record_fallback_skip(agent, True, "nous", "m1", fb_key, "nous_token_missing")
        unavailable.add(fb_key)
        from agent.fallback_notice import clear_turn_skipped_fallback_notices

        clear_turn_skipped_fallback_notices(agent)
        assert cch._should_skip_fallback_candidate(
            agent, fb, fb_key, "nous", "m1", unavailable, record_skip=True,
        )
        result = _billing_exhausted(agent, notices=agent._turn_skipped_fallback_notices)
        text = result["final_response"]
        assert "when checked earlier in this session" in text
        assert "not signed in to Nous Portal" in text

    def test_session_skip_reason_overwritten_on_new_check(self):
        import agent.chat_completion_helpers as cch

        assert hasattr(cch, "_record_fallback_skip"), "skipped fallback recording is not implemented"
        agent = _make_agent(fallback_model=[{"provider": "nous", "model": "m1"}])
        fb_key = ("nous", "m1", "")
        store = agent._session_fallback_skip_reasons = {}
        store[fb_key] = "credential_pool_exhausted"
        cch._record_fallback_skip(agent, True, "nous", "m1", fb_key, "nous_token_missing")
        assert store[fb_key] == "nous_token_missing"