"""Timeouts a provider profile declares: below the user's own, above Hermes' defaults, inside the run budget."""

import time
from types import SimpleNamespace

import pytest

import providers
from hermes_cli.timeouts import get_provider_default_stale_timeout, get_provider_request_timeout, get_provider_stale_timeout
from hermes_sdk.models import ApiEndpoint, ModelProvider
from providers.base import ProviderProfile
from tests._fixtures.provider_registry_isolation import isolated_provider_registry

_VARIABLES = ("HERMES_API_TIMEOUT", "HERMES_STREAM_READ_TIMEOUT", "HERMES_STREAM_STALE_TIMEOUT",
              "HERMES_API_CALL_STALE_TIMEOUT", "HERMES_LOCAL_STREAM_STALE_TIMEOUT")
_HOSTED, _LOCAL = "https://slow.invalid/v1", "http://127.0.0.1:9/v1"
_REQUEST = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def configure(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in _VARIABLES:
        monkeypatch.delenv(name, raising=False)
    with isolated_provider_registry():
        providers.register_provider(ProviderProfile(
            name="slowco", base_url=_HOSTED, request_timeout_seconds=2100, stale_timeout_seconds=2000))
        providers.register_provider(ProviderProfile(name="plainco", base_url=_HOSTED))
        yield lambda text: (tmp_path / "config.yaml").write_text(text)


def _agent(url: str = _HOSTED, provider: str = "slowco", **extra):
    from run_agent import AIAgent

    agent = AIAgent(model="m", provider=provider, api_key="sk-dummy", base_url=url, quiet_mode=True,
                    skip_context_files=True, skip_memory=True, platform="cli", **extra)
    return agent


def _stream_patience(agent) -> float:
    from agent.chat_completion_stream_monitor import StreamingWaitMonitor

    call = SimpleNamespace(agent=agent, api_kwargs=_REQUEST)
    StreamingWaitMonitor._resolve_stale_timeout(call)
    return call._stream_stale_timeout


def test_the_profile_default_applies_when_the_user_set_nothing(configure) -> None:
    configure("")
    assert get_provider_request_timeout("slowco", "m") == 2100.0
    assert get_provider_request_timeout("plainco", "m") is get_provider_request_timeout("", "m") is None
    assert get_provider_stale_timeout("slowco", "m") is None  # that answer is the user's own
    agent = _agent()
    assert agent._resolved_api_call_timeout() == 2100.0
    assert agent._compute_non_stream_stale_timeout(_REQUEST) == 2000.0
    assert _stream_patience(agent) == _stream_patience(_agent(_LOCAL)) == 2000.0
    plain = _agent(provider="plainco")
    assert (plain._resolved_api_call_timeout(), _stream_patience(plain)) == (1800.0, 180.0)
    assert _stream_patience(_agent(_LOCAL, provider="plainco")) == 900.0


def test_the_users_config_wins(configure) -> None:
    configure("providers:\n  slowco:\n    request_timeout_seconds: 70\n    stale_timeout_seconds: 50\n"
              "    models:\n      quick:\n        timeout_seconds: 7\n")
    assert get_provider_request_timeout("slowco", "quick") == 7.0
    agent = _agent()
    assert agent._resolved_api_call_timeout() == 70.0
    assert agent._compute_non_stream_stale_timeout(_REQUEST) == 50.0
    assert _stream_patience(agent) == _stream_patience(_agent(_LOCAL)) == 50.0


def test_the_users_variables_win(configure, monkeypatch) -> None:
    configure("")
    agent, local = _agent(), _agent(_LOCAL)
    for name, value in zip(_VARIABLES, ("61", "62", "63", "64", "65"), strict=True):
        monkeypatch.setenv(name, value)
    assert get_provider_request_timeout("slowco", "m") is None
    assert agent._resolved_api_call_timeout() == 61.0
    assert agent._compute_non_stream_stale_timeout(_REQUEST) == 64.0
    assert _stream_patience(agent) == 63.0
    monkeypatch.delenv("HERMES_STREAM_STALE_TIMEOUT")
    assert _stream_patience(local) == 65.0


def test_the_users_local_ceiling_wins(configure) -> None:
    configure("agent:\n  local_stream_stale_timeout: 600\n")
    assert _stream_patience(_agent(_LOCAL)) == 600.0


def test_the_administrators_local_ceiling_wins(configure, tmp_path, monkeypatch) -> None:
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    (managed / "config.yaml").write_text("agent:\n  local_stream_stale_timeout: 600\n")
    for text in ("", "agent:\n  local_stream_stale_timeout: 700\n"):
        configure(text)
        assert _stream_patience(_agent(_LOCAL)) == _stream_patience(_agent(_LOCAL, provider="plainco")) == 600.0


def test_a_run_budget_still_caps_the_profile_default(configure) -> None:
    configure("")
    for url in (_HOSTED, _LOCAL):
        agent = _agent(url, run_budget_seconds=900)
        agent._run_budget_started_at = time.time()
        assert agent._compute_non_stream_stale_timeout(_REQUEST) <= 450.0
        assert _stream_patience(agent) <= 450.0


def test_an_external_process_waits_as_long_as_its_profile_says(configure) -> None:
    configure("")
    providers.register_provider(ProviderProfile(name="slowcli", base_url="process://slowcli", auth_type="external_process",
                                                stale_timeout_seconds=2400))
    from agent.process_transport import implicit_non_stream_stale_timeout

    agent = SimpleNamespace(provider="slowcli", base_url="process://slowcli", _stale_timeout_is_explicit=lambda: False)
    assert implicit_non_stream_stale_timeout(agent, True) is None


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "60"])
@pytest.mark.parametrize("field", ["request_timeout_seconds", "stale_timeout_seconds"])
def test_a_default_must_be_a_finite_positive_number(field, value) -> None:
    for declare in (lambda **kw: ProviderProfile("p", **kw),
                    lambda **kw: ModelProvider("p", ApiEndpoint(_HOSTED, ()), **kw)):
        with pytest.raises(ValueError, match=field):
            declare(**{field: value})


def test_a_model_provider_declaration_carries_its_defaults() -> None:
    profile = ModelProvider("p", ApiEndpoint(_HOSTED, ()), request_timeout_seconds=2100, stale_timeout_seconds=2000).profile()
    assert (profile.request_timeout_seconds, profile.stale_timeout_seconds) == (2100, 2000)


def _socket_read(url: str, stale: float | None) -> float:
    from agent.chat_completion_helpers import _StreamingCall

    call = SimpleNamespace(agent=SimpleNamespace(provider="slowco", model="m", base_url=url), _stream_stale_timeout=stale)
    return _StreamingCall._stream_timeouts(call)[1]


def test_a_profile_default_never_ends_a_stream_before_the_stale_deadline(configure) -> None:
    providers.register_provider(ProviderProfile(name="slowco", base_url=_HOSTED, request_timeout_seconds=300))
    configure("providers:\n  slowco:\n    stale_timeout_seconds: 3600\n")
    assert _socket_read(_HOSTED, 3600.0) == _socket_read(_LOCAL, 3600.0) == 3600.0
    assert _socket_read(_LOCAL, 60.0) == 1800.0  # a local server reads the prompt for minutes
    assert _socket_read(_HOSTED, 60.0) == _socket_read(_HOSTED, float("inf")) == _socket_read(_HOSTED, None) == 300.0


def test_the_users_own_request_timeout_ends_a_stream_as_set(configure) -> None:
    configure("providers:\n  slowco:\n    request_timeout_seconds: 70\n    stale_timeout_seconds: 3600\n")
    assert _socket_read(_HOSTED, 3600.0) == _socket_read(_LOCAL, 3600.0) == 70.0


def test_a_failing_profile_lookup_leaves_the_defaults_unset(configure, monkeypatch) -> None:
    configure("")

    def broken(_name):
        raise RuntimeError("profile lookup failed")

    monkeypatch.setattr(providers, "get_provider_profile", broken)
    assert get_provider_request_timeout("slowco", "m") is get_provider_default_stale_timeout("slowco") is None
