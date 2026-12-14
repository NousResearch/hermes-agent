import logging

import pytest

from agent.request_compat import resolve_request_compat
from agent.transports.chat_completions import ChatCompletionsTransport
from providers.base import ProviderProfile
from tests.agent.transports import test_provider_wire_snapshot as wire
from tests.agent.transports.test_provider_wire_snapshot_variants import _stream_delta


offline = wire.offline


@pytest.mark.parametrize("field,value,expected", [
    ("max_tokens_param", "max_completion_tokens", "max_completion_tokens"),
    ("system_role", "developer", "developer"),
    ("prompt_cache_key", True, True),
    ("unsupported_params", ["temperature"], frozenset({"temperature"})),
])
def test_override_field(field, value, expected):
    config = {"model_overrides": {"custom": {"my-model": {field: value}}}}
    result = resolve_request_compat(model="my-model", provider="custom", config=config)
    assert getattr(result, field) == expected


def test_profile_user_precedence_alias_and_false():
    profile = ProviderProfile(name="openai-api", supports_prompt_cache_key=True,
                              model_capabilities={"M": {"system_role": "developer", "prompt_cache_key": True}})
    config = {"model_overrides": {"openai": {"m": {"system_role": "system", "prompt_cache_key": False}}}}
    result = resolve_request_compat(model="M", provider="openai-api", profile=profile, config=config)
    assert result.system_role == "system"
    assert result.prompt_cache_key is False
    assert resolve_request_compat(model="M", provider="openai-api", profile=profile,
                                  config={}).system_role == "developer"


def test_invalid_overrides_do_not_raise(caplog):
    config = {"model_overrides": {"custom": {"m": {"max_tokens_param": 7, "system_role": [],
              "prompt_cache_key": 0, "stream_usage": "false", "unsupported_params": "temperature"}}}}
    with caplog.at_level(logging.DEBUG, logger="agent.request_compat"):
        result = resolve_request_compat(model="m", provider="custom", config=config)
    assert (result.max_tokens_param, result.system_role, result.prompt_cache_key,
            result.unsupported_params) == (None, "system", False, frozenset())
    assert len([r for r in caplog.records if "Ignoring invalid request" in r.message]) == 4


def test_unsupported_token_parameter_is_ignored(caplog):
    config = {"model_overrides": {"custom": {"m": {"max_tokens_param": "output_limit"}}}}
    with caplog.at_level(logging.DEBUG, logger="agent.request_compat"):
        assert resolve_request_compat(model="m", provider="custom", config=config).max_tokens_param is None
    assert any("Ignoring invalid request compatibility override max_tokens_param" in r.message for r in caplog.records)


def test_base_route_and_hook_order():
    class Hook(ProviderProfile):
        def max_tokens_param(self, **kwargs):
            pytest.fail("compat resolution must not call max-token hooks")

    named = Hook(name="named")
    assert resolve_request_compat(model="gpt-5", provider="named", profile=named, base_url="https://example.org", config={}).max_tokens_param is None
    assert resolve_request_compat(model="m", base_url="https://api.openai.com/v1", config={}).max_tokens_param is None
    assert resolve_request_compat(model="o3", base_url="https://other.invalid", config={}).system_role == "system"
    assert resolve_request_compat(model="codex-test", config={}).system_role == "developer"


def test_legacy_cache_uses_exact_url_host():
    assert resolve_request_compat(model="m", base_url="https://api.openai.com/v1", config={}).prompt_cache_key
    assert not resolve_request_compat(model="m", base_url="api.openai.com", config={}).prompt_cache_key
    assert not resolve_request_compat(model="m", base_url="https://api.openai.com./v1", config={}).prompt_cache_key
    assert not resolve_request_compat(model="m", base_url="https://api.openai.com.evil/v1", config={}).prompt_cache_key


def test_unsupported_drops_top_level_after_merges():
    config = {"model_overrides": {"custom": {"m": {"unsupported_params": ["temperature", "extra_body"]}}}}
    compat = resolve_request_compat(model="m", provider="custom", config=config)
    profile = ProviderProfile(name="custom")
    result = ChatCompletionsTransport().build_kwargs(
        "m", [{"role": "system", "content": "s"}], provider_profile=profile, request_compat=compat,
        request_overrides={"temperature": 0.1, "extra_body": {"temperature": 0.2}})
    assert "temperature" not in result and "extra_body" not in result
    assert result["messages"][0]["role"] == "system"


@pytest.mark.usefixtures("offline")
def test_agent_token_callback_and_bad_model_key(monkeypatch):
    from agent import models_dev

    agent = wire._agent("custom", "my-model", "https://llm.example.com/v1", max_tokens=123)
    monkeypatch.setattr(models_dev, "_load_model_overrides", lambda **kwargs: {"custom": {123: {"context_window": 1}}})
    calls = []
    monkeypatch.setattr(agent, "_max_tokens_param", lambda value: calls.append(value) or {"seam_limit": value})
    request = wire._request(agent, None)
    assert request["seam_limit"] == 123 and calls == [123]


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("route", ["named", "host"])
def test_uncapped_build_and_stream_never_call_token_hook(monkeypatch, route):
    from unittest.mock import MagicMock
    import providers
    from tests.agent.test_streaming import _make_stream_chunk

    calls = []
    class Hook(ProviderProfile):
        def max_tokens_param(self, **kwargs):
            calls.append(self.name)
            return "max_completion_tokens"
    named = Hook(name="named")
    host = Hook(name="host")
    monkeypatch.setattr(providers, "get_provider_profile", lambda name: named if route == "named" else None)
    monkeypatch.setattr(providers, "profile_for_host", lambda url, **kwargs: host if route == "host" else None)
    agent = wire._agent("custom", "my-model", "https://llm.example.com/v1")
    agent.api_mode = "chat_completions"
    agent._interrupt_requested = False
    request = agent._build_api_kwargs([{"role": "user", "content": "hi"}])
    client = MagicMock()
    client.chat.completions.create.return_value = iter([_make_stream_chunk(content="ok", finish_reason="stop", model="m")])
    agent._create_request_openai_client = lambda **kwargs: client
    agent._close_request_openai_client = lambda *args, **kwargs: None
    assert agent._interruptible_streaming_api_call(request).choices[0].message.content == "ok"
    assert calls == []
    agent.max_tokens = 123
    assert wire._request(agent, None)["max_completion_tokens"] == 123
    assert calls == [route]


def test_direct_transport_token_override(monkeypatch):
    from agent import models_dev

    monkeypatch.setattr(models_dev, "_load_model_overrides", lambda **kwargs: {"custom": {"m": {"max_tokens_param": "max_completion_tokens"}}})
    request = ChatCompletionsTransport().build_kwargs("m", [{"role": "user", "content": "hi"}],
                                                       provider_name="custom", max_tokens=12)
    assert request["max_completion_tokens"] == 12


def test_required_keys_cannot_be_unsupported(caplog):
    config = {"model_overrides": {"custom": {"m": {"unsupported_params": ["model", "messages", "tools"]}}}}
    with caplog.at_level(logging.DEBUG, logger="agent.request_compat"):
        compat = resolve_request_compat(model="m", provider="custom", config=config)
    assert compat.unsupported_params == frozenset({"tools"})
    request = ChatCompletionsTransport().build_kwargs("m", [{"role": "user", "content": "hi"}], request_compat=compat)
    assert "model" in request and "messages" in request
    assert sum("Ignoring required request parameter" in rec.message for rec in caplog.records) == 2


@pytest.mark.usefixtures("offline")
def test_overrides_reach_real_request_and_stream(monkeypatch):
    from agent import models_dev

    agent = wire._agent("custom", "my-model", "https://llm.example.com/v1", max_tokens=123)
    overrides = {"custom": {"my-model": {"max_tokens_param": "max_completion_tokens", "system_role": "developer",
                 "prompt_cache_key": True, "stream_usage": False, "unsupported_params": ["tools"]}}}
    monkeypatch.setattr(models_dev, "_load_model_overrides", lambda **kwargs: overrides)
    request = wire._request(agent, None)
    assert request["max_completion_tokens"] == 123 and "max_tokens" not in request
    assert request["messages"][0]["role"] == "developer"
    assert "prompt_cache_key" in request and "tools" not in request
    delta = _stream_delta("custom", "my-model", "https://llm.example.com/v1", {})
    assert "stream_options" not in delta["added"]


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("override", [{"stream_usage": False}, {"unsupported_params": ["stream_options"]}])
def test_stream_strips_caller_supplied_usage(monkeypatch, override):
    from agent import models_dev
    from agent.chat_completion_helpers import _StreamingCall
    from unittest.mock import MagicMock

    agent = wire._agent("custom", "my-model", "https://llm.example.com/v1")
    monkeypatch.setattr(models_dev, "_load_model_overrides", lambda **kwargs: {"custom": {"my-model": override}})
    sent = []
    class Captured(Exception):
        pass
    client = MagicMock()
    def create(**kwargs):
        sent.append(kwargs)
        raise Captured
    client.chat.completions.create.side_effect = create
    agent._create_request_openai_client = lambda **kwargs: client
    call = _StreamingCall(agent, {"model": "my-model", "stream_options": {"include_usage": True}}, None)
    with pytest.raises(Captured):
        call._call_chat_completions(call.stream_attempt_state["current"])
    assert "stream_options" not in sent[0]


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("case", ["default", "native", "learned", "disabled", "unsupported", "changed"])
def test_stream_live_policy_from_built_request(monkeypatch, case):
    from unittest.mock import MagicMock
    from agent import models_dev
    from tests.agent.test_streaming import _make_stream_chunk

    url = "https://generativelanguage.googleapis.com/v1beta" if case == "native" else "https://llm.example.com/v1"
    agent = wire._agent("custom", "my-model", url)
    agent.api_mode = "chat_completions"
    agent._interrupt_requested = False
    agent._stream_options_unsupported = case == "learned"
    values = {"custom": {"my-model": ({"stream_usage": False} if case == "disabled" else
              {"unsupported_params": ["stream_options"]} if case == "unsupported" else {})}}
    monkeypatch.setattr(models_dev, "_load_model_overrides", lambda **kwargs: values)
    request = agent._build_api_kwargs([{"role": "user", "content": "hi"}])
    supplied = {"include_usage": False}
    if case != "default":
        request["stream_options"] = supplied
    if case == "changed":
        values["custom"]["my-model"] = {"stream_usage": False}
    captured = []
    client = MagicMock()
    def create(**kwargs):
        captured.append(kwargs)
        return iter([_make_stream_chunk(content="ok", finish_reason="stop", model="my-model")])
    client.chat.completions.create.side_effect = create
    agent._create_request_openai_client = lambda **kwargs: client
    agent._close_request_openai_client = lambda *args, **kwargs: None
    assert agent._interruptible_streaming_api_call(request).choices[0].message.content == "ok"
    sent = captured[0]
    if case == "default":
        assert sent["stream_options"] == {"include_usage": True}
    elif case in ("native", "learned"):
        assert sent["stream_options"] == supplied
    else:
        assert "stream_options" not in sent


@pytest.mark.usefixtures("offline")
def test_stream_opens_when_profile_lookup_fails(monkeypatch):
    from unittest.mock import MagicMock
    import providers
    from tests.agent.test_streaming import _make_stream_chunk

    agent = wire._agent("custom", "my-model", "https://llm.example.com/v1")
    agent.api_mode = "chat_completions"
    agent._interrupt_requested = False
    request = agent._build_api_kwargs([{"role": "user", "content": "hi"}])
    def fail_lookup(*args, **kwargs):
        raise RuntimeError("profile lookup failed")
    monkeypatch.setattr(providers, "get_provider_profile", fail_lookup)
    client = MagicMock()
    client.chat.completions.create.return_value = iter([_make_stream_chunk(content="ok", finish_reason="stop", model="m")])
    agent._create_request_openai_client = lambda **kwargs: client
    agent._close_request_openai_client = lambda *args, **kwargs: None
    assert agent._interruptible_streaming_api_call(request).choices[0].message.content == "ok"
    assert client.chat.completions.create.call_args.kwargs["stream_options"] == {"include_usage": True}


@pytest.mark.usefixtures("offline")
def test_stream_opens_when_profile_import_fails(monkeypatch):
    import builtins
    from unittest.mock import MagicMock
    from tests.agent.test_streaming import _make_stream_chunk

    agent = wire._agent("custom", "my-model", "https://llm.example.com/v1")
    agent.api_mode = "chat_completions"
    agent._interrupt_requested = False
    request = agent._build_api_kwargs([{"role": "user", "content": "hi"}])
    original_import = builtins.__import__
    failures = []
    def fail_provider_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "providers" and "get_provider_profile" in fromlist:
            failures.append(name)
            raise ImportError("profile import failed")
        return original_import(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, "__import__", fail_provider_import)
    client = MagicMock()
    client.chat.completions.create.return_value = iter([_make_stream_chunk(content="ok", finish_reason="stop", model="m")])
    agent._create_request_openai_client = lambda **kwargs: client
    agent._close_request_openai_client = lambda *args, **kwargs: None
    assert agent._interruptible_streaming_api_call(request).choices[0].message.content == "ok"
    assert failures
    assert client.chat.completions.create.call_args.kwargs["stream_options"] == {"include_usage": True}


@pytest.mark.usefixtures("offline")
def test_stream_open_uses_live_rejection_despite_user_opt_in(monkeypatch):
    from agent import models_dev

    overrides = {"custom": {"my-model": {"stream_usage": True}}}
    monkeypatch.setattr(models_dev, "_load_model_overrides", lambda **kwargs: overrides)
    delta = _stream_delta("custom", "my-model", "https://llm.example.com/v1",
                          {"_stream_options_unsupported": True})
    assert "stream_options" not in delta["added"]
