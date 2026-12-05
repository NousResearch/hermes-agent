"""Regression tests for #11314 — credential-pool rotation vs. fallback.

_pool_may_recover_from_rate_limit() is the hinge between credential-pool
rotation and fallback-provider activation.  Rotation is only worth waiting on
when the pool exists, has an available entry, and has more than one entry to
rotate to; otherwise we should fall back to the configured fallback provider
immediately.
"""
import inspect
from unittest.mock import MagicMock

from agent import conversation_loop
from run_agent import _pool_may_recover_from_rate_limit


def _pool(entries: int = 2):
    p = MagicMock()
    p.has_available.return_value = True
    p.entries.return_value = list(range(entries))
    return p


def test_multi_entry_pool_recovers():
    assert _pool_may_recover_from_rate_limit(_pool(entries=3)) is True




def test_exhausted_pool_skips_rotation():
    p = MagicMock()
    p.has_available.return_value = False
    assert _pool_may_recover_from_rate_limit(p) is False


def test_repeated_transport_disconnect_activates_fallback_despite_multi_entry_pool(monkeypatch, tmp_path):
    """Transport timeouts/disconnects never rotate credentials, so a multi-entry credential pool
    must not block eager fallback on retry_count >= 2 (while genuine 429s still rotate the pool)."""
    import httpx
    import openai

    from agent.credential_pool import CredentialPool, PooledCredential
    from agent.turn_api_error import handle_api_error
    from agent.turn_retry_state import TurnRetryState
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / ".env").write_text("", encoding="utf-8")

    def _build_pooled_agent():
        pool = CredentialPool(
            "custom",
            [
                PooledCredential("custom", "c1", "k1", "api_key", 1, "manual", "test-primary-1"),
                PooledCredential("custom", "c2", "k2", "api_key", 2, "manual", "test-primary-2"),
            ],
        )
        pool.select()
        return AIAgent(
            api_key="test-primary-1",
            base_url="https://primary.example.invalid/v1",
            provider="custom",
            model="google/gemini-3.1-pro-preview",
            credential_pool=pool,
            fallback_model=[
                {
                    "provider": "openrouter",
                    "model": "google/gemini-3.1-pro-preview",
                    "api_key": "test-fallback-key",
                    "base_url": "https://openrouter.ai/api/v1",
                }
            ],
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            platform="cli",
        )

    req = httpx.Request("POST", "https://primary.example.invalid/v1/chat/completions")
    resp_429 = httpx.Response(429, request=req, text='{"error":{"message":"rate limit exceeded"}}')
    rate_err = openai.RateLimitError("rate limit exceeded", response=resp_429, body={"error": {"message": "rate limit exceeded"}})

    # Control: genuine 429 with 2-entry pool rotates credentials before eager fallback.
    rate_agent = _build_pooled_agent()
    rate_verdict = handle_api_error(
        rate_agent,
        api_error=rate_err,
        _retry=TurnRetryState(),
        thinking_spinner=None,
        messages=[],
        api_messages=[],
        api_kwargs={"model": rate_agent.model, "messages": []},
        system_message="",
        active_system_prompt="",
        conversation_history=[],
        approx_tokens=1_000,
        retry_count=1,
        max_retries=3,
        compression_attempts=0,
        max_compression_attempts=2,
        api_call_count=1,
        api_request_id="req-rate",
        api_start_time=0.0,
        effective_task_id="task-1",
        turn_id="turn-1",
    )
    assert rate_verdict.action == "fallthrough"
    assert rate_agent._fallback_activated is False

    # Bug case: repeated transport disconnect on the same 2-entry pool must activate fallback.
    disconnect_err = openai.APIError("Network connection lost.", request=req, body=None)
    transport_agent = _build_pooled_agent()
    transport_verdict = handle_api_error(
        transport_agent,
        api_error=disconnect_err,
        _retry=TurnRetryState(),
        thinking_spinner=None,
        messages=[],
        api_messages=[],
        api_kwargs={"model": transport_agent.model, "messages": []},
        system_message="",
        active_system_prompt="",
        conversation_history=[],
        approx_tokens=1_000,
        retry_count=1,
        max_retries=3,
        compression_attempts=0,
        max_compression_attempts=2,
        api_call_count=1,
        api_request_id="req-transport",
        api_start_time=0.0,
        effective_task_id="task-1",
        turn_id="turn-1",
    )
    assert transport_verdict.action == "break"
    assert transport_agent._fallback_activated is True
    assert transport_agent.provider == "openrouter"
