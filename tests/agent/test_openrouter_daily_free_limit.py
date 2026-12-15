"""A verified OpenRouter daily reset controls main and auxiliary free requests."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from agent import auxiliary_client
from agent.credential_pool import CredentialPool, PooledCredential
from agent.error_classifier import classify_api_error
from hermes_constants import get_hermes_home

URL = "https://openrouter.ai/api/v1"
FREE = "fixture/first:free"
SIBLING = "fixture/second:free"
PAID = "fixture/existing-authorized"
KEY = "fixture-credential"
NOW = 1_800_000_000
RESET = NOW + 600


def daily_refusal(reset=RESET, *, message="Rate limit exceeded: free-models-per-day-high-balance"):
    error = RuntimeError(message)
    error.status_code = 429
    error.body = {"error": {"message": message, "metadata": {
        "headers": {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(reset * 1000)},
    }}}
    return error


def test_verified_nested_reset_is_free_only(monkeypatch):
    monkeypatch.setattr("time.time", lambda: NOW)
    verdict = classify_api_error(daily_refusal(), provider="openrouter", model=FREE, base_url=URL)
    assert verdict.error_context.get("reset_at") == RESET
    assert verdict.error_context.get("allowance_scope") == "openrouter_free_daily"
    assert verdict.should_fallback and not verdict.retryable
    for error, base, model in (
        (daily_refusal(message="Upstream is throttled"), URL, FREE),
        (daily_refusal(message="Rate limit exceeded: free-models-per-daylight"), URL, FREE),
        (daily_refusal(reset=NOW - 60), URL, FREE),
        (daily_refusal(), "https://other.invalid/v1", FREE),
        (daily_refusal(), URL, PAID),
    ):
        other = classify_api_error(error, provider="openrouter", model=model, base_url=base)
        assert other.error_context.get("allowance_scope") != "openrouter_free_daily"


def test_aux_failure_benches_a_shared_key_until_the_actual_reset(monkeypatch):
    clock = [NOW]
    monkeypatch.setattr("time.time", lambda: clock[0])
    caller = Mock(base_url=URL, api_key=KEY)
    other = Mock(base_url=URL, api_key=KEY)
    other.chat.completions.create.return_value = "eligible"
    failure = auxiliary_client._classify_failure(daily_refusal(), "openrouter", caller, FREE, URL)
    assert failure.verdict.error_context.get("reset_at") == RESET

    def entry(key, identity):
        return PooledCredential("openrouter", identity, identity, "api_key", 0, "manual",
                                access_token=key, base_url=URL)

    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    same_root = get_hermes_home()
    token = set_hermes_home_override(same_root / "profiles" / "worker")
    try:
        main = CredentialPool("openrouter", [entry(KEY, "same")])
        different = CredentialPool("openrouter", [entry("other-key", "other")])
        assert not main.has_available(model=SIBLING)
        assert main.has_available(model=PAID)
        assert different.has_available(model=SIBLING)
    finally:
        reset_hermes_home_override(token)
    with pytest.raises(Exception, match="daily free allowance"):
        auxiliary_client._create_with_progress(other, {"model": SIBLING}, provider="openrouter")
    other.chat.completions.create.assert_not_called()

    state_files = list((get_hermes_home() / "rate_limits").glob("openrouter-free-*.reset"))
    assert len(state_files) == 1
    assert KEY not in state_files[0].name and KEY not in state_files[0].read_text()
    clock[0] = RESET
    assert main.has_available(model=SIBLING)
    assert auxiliary_client._create_with_progress(other, {"model": SIBLING}, provider="openrouter") == "eligible"


@pytest.mark.asyncio
async def test_async_aux_and_main_do_not_send_during_shared_limit(monkeypatch):
    from agent.openrouter_rate_guard import record_daily_free_limit
    from agent.turn_api_call import nous_rate_limit_guard

    monkeypatch.setattr("time.time", lambda: NOW)
    record_daily_free_limit(KEY, RESET)
    client = SimpleNamespace(base_url=URL, api_key=KEY, chat=SimpleNamespace(
        completions=SimpleNamespace(create=AsyncMock(return_value="eligible"))))
    with pytest.raises(Exception, match="daily free allowance"):
        await auxiliary_client._acreate_with_progress(client, {"model": SIBLING}, provider="openrouter")
    client.chat.completions.create.assert_not_called()
    assert await auxiliary_client._acreate_with_progress(client, {"model": PAID}, provider="openrouter") == "eligible"

    agent = Mock(provider="openrouter", model=SIBLING, api_key=KEY, base_url=URL)
    agent._try_activate_fallback.return_value = False
    records = [{"role": "user", "content": "Retain this work"}]
    verdict = nous_rate_limit_guard(agent, _retry=Mock(), api_messages=[], messages=records,
                                    conversation_history=[], active_system_prompt="prompt",
                                    retry_count=0, compression_attempts=0, api_call_count=0)
    assert verdict.action == "return"
    assert verdict.result["failure_resets_at"] == RESET
    assert verdict.result["messages"] == records
    agent._persist_session.assert_called_once_with(records, [])
    assert agent._try_activate_fallback.call_args.kwargs["reset_at"] == RESET

def test_late_shorter_window_cannot_erase_an_active_reset(monkeypatch):
    from agent.openrouter_rate_guard import active_daily_free_limit, record_daily_free_limit

    monkeypatch.setattr("time.time", lambda: NOW)
    record_daily_free_limit(KEY, RESET + 120)
    record_daily_free_limit(KEY, RESET)
    assert active_daily_free_limit(FREE, KEY, URL) == RESET + 120

    from pathlib import Path
    from agent.openrouter_rate_guard import _state_path

    read = Path.read_text
    path = _state_path(KEY)

    def temporarily_unreadable(target, *args, **kwargs):
        if target == path:
            raise OSError("fixture read failure")
        return read(target, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "read_text", temporarily_unreadable)
        record_daily_free_limit(KEY, RESET)

    assert active_daily_free_limit(FREE, KEY, URL) == RESET + 120


def test_main_retry_selects_a_healthy_credential_for_the_same_endpoint(monkeypatch):
    from agent.openrouter_rate_guard import record_daily_free_limit
    from agent.turn_api_call import nous_rate_limit_guard

    monkeypatch.setattr("time.time", lambda: NOW)
    record_daily_free_limit(KEY, RESET)

    def entry(key, priority, base):
        return PooledCredential("openrouter", key, key, "api_key", priority, "manual",
                                access_token=key, base_url=base)

    entries = [entry(KEY, 0, URL), entry("wrong-endpoint", 1, "https://proxy.invalid/api/v1"),
               entry("healthy", 2, URL)]
    agent = Mock(provider="openrouter", model=FREE, api_key=KEY, base_url=URL)
    agent._credential_pool = CredentialPool("openrouter", entries)
    assert nous_rate_limit_guard(agent, _retry=Mock(), api_messages=[], messages=[], conversation_history=[],
                                 active_system_prompt="prompt", retry_count=0, compression_attempts=0,
                                 api_call_count=0).action == "fallthrough"
    agent._swap_credential.assert_called_once()
    assert agent._swap_credential.call_args.args[0].id == entries[2].id
    agent._try_activate_fallback.assert_not_called()
