"""A first transport retry under an auto-detected provider names the other configured keys.

The hint is buffered (replayed only if every retry fails) and provenance-gated: the route
is the agent's own resolved provider, and the "auto-detected from your keys" claim is made
only when the route's credential IS one of the enumerated key values (#30797)."""

from unittest.mock import MagicMock, patch

import pytest

from agent.turn_recovery import compute_error_backoff


def _hint_agent(requested: str, resolved: str, api_key: str = "zai-test-key"):
    agent = MagicMock()
    from agent.status_output import StatusOutputMixin
    for name in ("_emit_diagnostic_wait", "_buffer_diagnostic_status"):
        setattr(agent, name, getattr(StatusOutputMixin, name).__get__(agent))
    agent._client_log_context.return_value = ""
    agent.requested_provider = requested
    agent.provider = resolved
    agent.api_key = api_key
    return agent


def _buffered_lines(agent):
    return [c.args[0] for c in agent._buffer_status.call_args_list]


def _hints(agent):
    return [line for line in _buffered_lines(agent) if line.startswith("💡")]


_TIMEOUT_ERR = Exception("Connection to https://api.example.test timed out after 30000ms")

_CANDIDATES = [("zai", "GLM_API_KEY", "zai-test-key"), ("deepseek", "DEEPSEEK_API_KEY", "deepseek-test-key")]


def _backoff(agent, error=_TIMEOUT_ERR, retry_count=1, base_url="https://api.example.test/v1"):
    return compute_error_backoff(
        agent, error, retry_count=retry_count, max_retries=3,
        is_rate_limited=False, is_zai_coding_overload=False,
        base_url=base_url, model="test/model",
    )


def test_first_timeout_retry_names_auto_detect_alternatives():
    agent = _hint_agent("auto", "zai")
    with patch("hermes_cli.auth_env_candidates.env_key_provider_candidates", return_value=_CANDIDATES):
        _backoff(agent)
    hints = _hints(agent)
    assert len(hints) == 1
    assert "'zai' was auto-detected from your GLM_API_KEY key" in hints[0]
    assert "deepseek" in hints[0].split("but")[1] and "zai" not in hints[0].split("but")[1]


def test_ambiguity_hint_only_on_first_retry():
    agent = _hint_agent("auto", "zai")
    with patch("hermes_cli.auth_env_candidates.env_key_provider_candidates", return_value=_CANDIDATES):
        _backoff(agent, retry_count=2)
    assert not _hints(agent)


@pytest.mark.parametrize("requested", ["deepseek", "", None, "none"])
def test_explicit_provider_requested_suppresses_ambiguity_hint(requested):
    agent = _hint_agent(requested, "deepseek")
    with patch("hermes_cli.auth_env_candidates.env_key_provider_candidates", return_value=_CANDIDATES):
        _backoff(agent)
    assert not _hints(agent)


def test_no_hint_without_alternatives_or_for_non_transport_errors():
    agent = _hint_agent("auto", "zai")
    with patch("hermes_cli.auth_env_candidates.env_key_provider_candidates", return_value=_CANDIDATES[:1]):
        _backoff(agent)
    with patch("hermes_cli.auth_env_candidates.env_key_provider_candidates", return_value=_CANDIDATES):
        _backoff(agent, Exception("HTTP 400: invalid_request"))
    assert not _hints(agent)


def test_no_hint_when_route_credential_is_not_an_env_key():
    """A local-endpoint bypass, a pool entry or a rotated key did not get its route from the
    enumerated env keys: the hint must stay silent rather than claim auto-detection."""
    agent = _hint_agent("auto", "zai", api_key="no-key-required")
    with patch("hermes_cli.auth_env_candidates.env_key_provider_candidates", return_value=_CANDIDATES):
        _backoff(agent)
    agent = _hint_agent("auto", "custom", api_key="")
    with patch("hermes_cli.auth_env_candidates.env_key_provider_candidates", return_value=_CANDIDATES):
        _backoff(agent)
    assert not _hints(agent)


def test_openrouter_route_provenance_accepts_prefixed_openai_key():
    agent = _hint_agent("auto", "openrouter", api_key="sk-or-v1-router")
    with patch("hermes_cli.auth_env_candidates.env_key_provider_candidates", return_value=_CANDIDATES), \
            patch("hermes_cli.auth._scoped_key_env_reader",
                  lambda: lambda var: {"OPENAI_API_KEY": "sk-or-v1-router"}.get(var, "")):
        _backoff(agent)
    hints = _hints(agent)
    assert len(hints) == 1
    assert "'openrouter' was auto-detected from your OPENAI_API_KEY key" in hints[0]
    assert "'zai' was auto-detected" not in hints[0]


@pytest.mark.parametrize("requested, router_key, router_value, expected, hint", [
    ("auto", None, None, "zai", True),
    ("deepseek", None, None, "deepseek", False),
    # OPENAI_API_KEY carries OpenRouter precedence only with the sk-or prefix ...
    ("auto", "OPENAI_API_KEY", "sk-or-v1-synthetic-router-key", "openrouter", True),
    # ... an ordinary OpenAI key is only the openai-api registry rung, never OpenRouter.
    ("auto", "OPENAI_API_KEY", "sk-ordinary-openai-key", "openai-api", True),
    ("auto", "OPENROUTER_API_KEY", "sk-or-v1-synthetic-router-key", "openrouter", True),
])
def test_timeout_hint_uses_real_runtime_resolution(monkeypatch, requested, router_key, router_value, expected, hint):
    """Resolution provenance survives into the post-failure diagnostic, including early
    OpenRouter precedence over the first provider-specific registry candidate."""
    from hermes_cli.runtime_provider import resolve_runtime_provider

    monkeypatch.setenv("GLM_API_KEY", "zai-test-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-test-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    if router_key:
        monkeypatch.setenv(router_key, router_value)
    runtime = resolve_runtime_provider(requested=requested, target_model="test/model")
    assert runtime["provider"] == expected
    agent = _hint_agent(runtime["requested_provider"], runtime["provider"], runtime["api_key"])
    _backoff(agent, base_url=runtime["base_url"])
    hints = _hints(agent)
    if not hint:
        assert not hints
        return
    assert len(hints) == 1
    assert f"'{expected}' was auto-detected" in hints[0]
    if expected == "openrouter":
        assert "'zai' was auto-detected" not in hints[0]


def test_local_endpoint_bypass_route_gets_no_env_key_hint(monkeypatch):
    """An ``auto`` request whose config base_url is a local endpoint bypasses key selection
    (runtime_provider's local-endpoint rung): the env keys did not choose the route, so no
    environment-selection claim is made even though other providers have keys."""
    import hermes_cli.runtime_provider as rp
    from hermes_cli.runtime_provider import resolve_runtime_provider

    monkeypatch.setenv("GLM_API_KEY", "zai-test-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-test-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(rp, "_get_model_config", lambda: {"base_url": "http://127.0.0.1:1234/v1"})
    runtime = resolve_runtime_provider(requested="auto", target_model="test/model")
    assert runtime["provider"] not in ("zai", "deepseek")
    agent = _hint_agent(runtime["requested_provider"], runtime["provider"], runtime["api_key"])
    _backoff(agent, base_url=runtime["base_url"])
    assert not _hints(agent)
