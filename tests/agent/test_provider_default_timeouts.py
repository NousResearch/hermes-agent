"""Timeouts a provider profile declares: below the user's own, above Hermes' defaults, inside the run budget."""

import math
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


def test_the_stream_read_variable_leaves_other_requests_their_default(configure, monkeypatch) -> None:
    configure("")
    monkeypatch.setenv("HERMES_STREAM_READ_TIMEOUT", "62")
    assert _socket_read(_HOSTED, 2000.0) == 62.0
    assert _agent()._resolved_api_call_timeout() == 2100.0
    assert get_provider_request_timeout("slowco", "m") == 2100.0


def test_the_fallback_check_waits_the_default_despite_the_stream_read_variable(configure, monkeypatch) -> None:
    from agent import auxiliary_client
    from hermes_cli import fallback_check

    configure("")
    monkeypatch.setenv("HERMES_STREAM_READ_TIMEOUT", "62")
    client = SimpleNamespace(base_url=_HOSTED, api_key="sk-dummy")
    monkeypatch.setattr("agent.route_binding.resolve_route_entry_client",
                        lambda *_args, **_kwargs: SimpleNamespace(client=client, model="m"))
    monkeypatch.setattr(fallback_check, "_without_sdk_retries", lambda given: given)
    sent = {}

    def stop(*_args, **kwargs):
        sent.update(kwargs)
        raise RuntimeError("nothing is sent")

    monkeypatch.setattr(auxiliary_client, "_build_call_kwargs", stop)
    entry = {"provider": "slowco", "model": "m"}
    fallback_check.check_entry_live(entry, fallback_check.check_entry_static(entry))
    assert sent["timeout"] == 2100.0


def _native_reads(monkeypatch, url: str = _HOSTED, **extra) -> tuple[float, float]:
    """The socket read timeouts an Anthropic-wire stream and a buffered call really send with."""
    httpx, _ = pytest.importorskip("httpx"), pytest.importorskip("anthropic")
    from agent.chat_completion_helpers import _StreamingCall

    reads = []

    def send(_client, request, **_kwargs):
        if request.url.path.endswith("/messages"):
            reads.append(request.extensions["timeout"])
        raise httpx.ConnectError("no network in this test")

    monkeypatch.setattr(httpx.Client, "send", send)
    agent = _agent(url, api_mode="anthropic_messages", **extra)
    request = {**_REQUEST, "max_tokens": 16}
    call = _StreamingCall(agent, request, None)
    call._resolve_stale_timeout()
    client = agent._create_request_anthropic_client(reason="test")
    for start in (lambda: call._call_anthropic(client), lambda: client.messages.create(**request)):
        with pytest.raises(Exception, match="Connection error"):
            start()
    assert [read["connect"] for read in reads] == [10.0, 10.0]
    return reads[0]["read"], reads[1]["read"]


def test_a_native_stream_outlasts_a_short_profile_default(configure, monkeypatch) -> None:
    providers.register_provider(ProviderProfile(
        name="slowco", base_url=_HOSTED, request_timeout_seconds=300, stale_timeout_seconds=2000))
    configure("")
    assert _native_reads(monkeypatch) == (2000.0, 300.0)
    monkeypatch.setenv("HERMES_STREAM_READ_TIMEOUT", "62")  # the native client never reads it
    assert _native_reads(monkeypatch) == (2000.0, 300.0)
    providers.register_provider(ProviderProfile(name="slowco", base_url=_HOSTED, request_timeout_seconds=300))
    assert _native_reads(monkeypatch, _LOCAL) == (1800.0, 300.0)  # a local server reads the prompt for minutes


def test_the_users_own_request_timeout_ends_a_native_stream_as_set(configure, monkeypatch) -> None:
    configure("providers:\n  slowco:\n    request_timeout_seconds: 70\n    stale_timeout_seconds: 3600\n")
    assert _native_reads(monkeypatch) == _native_reads(monkeypatch, _LOCAL) == (70.0, 70.0)
    configure("")
    assert _native_reads(monkeypatch, provider="plainco") == (900.0, 900.0)  # the client's own


def test_a_bedrock_stream_outlasts_a_short_profile_default(configure, monkeypatch) -> None:
    from agent import bedrock_adapter
    from agent.chat_completion_helpers import _BedrockStream, _dispatch_nonstreaming_api_request

    providers.get_provider_profile("bedrock")  # the bundled profile loads first; a plugin's replaces it
    providers.register_provider(ProviderProfile(
        name="bedrock", auth_type="aws_sdk", request_timeout_seconds=300, stale_timeout_seconds=2000))
    reads = []

    def connect(_cache, _service, _region, *, read_timeout=None):
        reads.append(read_timeout)
        return SimpleNamespace(converse_stream=lambda **_kw: {"stream": []}, converse=lambda **_kw: {
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}}, "stopReason": "end_turn"})

    monkeypatch.setattr(bedrock_adapter, "_cached_client", connect)
    agent = SimpleNamespace(provider="bedrock", model="nova", api_mode="bedrock_converse", _disable_streaming=False)
    request = {"__bedrock_converse__": True, "modelId": "nova", "messages": []}
    for text in ("", "providers:\n  bedrock:\n    request_timeout_seconds: 70\n"):
        configure(text)
        _BedrockStream(agent, dict(request), on_first_delta=None)._open_stream(dict(request))
        _dispatch_nonstreaming_api_request(agent, dict(request), make_client=None)
    assert reads == [2100.0, 300.0, 70.0, 70.0]  # the deadline, in whole five minutes


def test_a_failing_profile_lookup_leaves_the_defaults_unset(configure, monkeypatch) -> None:
    configure("")

    def broken(_name):
        raise RuntimeError("profile lookup failed")

    monkeypatch.setattr(providers, "get_provider_profile", broken)
    assert get_provider_request_timeout("slowco", "m") is get_provider_default_stale_timeout("slowco") is None


def test_local_subagent_non_stream_keeps_finite_stale_budget(configure) -> None:
    configure("")
    sub = _agent(_LOCAL, provider="plainco")
    sub.platform = "subagent"
    budget = sub._compute_non_stream_stale_timeout(_REQUEST)
    assert math.isfinite(budget) and budget == 900.0
    # Interactive local sessions keep their no-kill default; only delegated children are bounded.
    interactive = _agent(_LOCAL, provider="plainco")
    assert math.isinf(interactive._compute_non_stream_stale_timeout(_REQUEST))


def test_local_subagent_non_stream_explicit_config_still_wins(configure) -> None:
    configure("providers:\n  plainco:\n    stale_timeout_seconds: 45\n")
    sub = _agent(_LOCAL, provider="plainco")
    sub.platform = "subagent"
    assert sub._compute_non_stream_stale_timeout(_REQUEST) == 45.0


def test_local_subagent_non_stream_uses_local_ceiling_knob(configure) -> None:
    configure("agent:\n  local_stream_stale_timeout: 300\n")
    sub = _agent(_LOCAL, provider="plainco")
    sub.platform = "subagent"
    assert sub._compute_non_stream_stale_timeout(_REQUEST) == 300.0
