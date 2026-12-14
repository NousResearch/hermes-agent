"""Native Responses: the effort shown in the session must reach the selected model."""

import pytest

from agent.reasoning_effort import route_effort, session_effort_wire
from agent.transports.codex import ResponsesApiTransport

CODEX = "https://chatgpt.com/backend-api/codex"
OPENAI = "https://api.openai.com/v1"


def request(provider, url, selected, config, **overrides):
    transport = ResponsesApiTransport()
    kwargs = transport.build_kwargs(
        model=selected, messages=[{"role": "user", "content": "hi"}],
        provider=provider, base_url=url, reasoning_config=config, request_overrides=overrides,
        is_codex_backend=provider == "openai-codex", is_xai_responses=provider in {"xai", "xai-oauth"},
    )
    return transport.preflight_kwargs(kwargs, sanitize_harmony_tokens=True)


@pytest.mark.parametrize("provider,url", [("openai-codex", CODEX), ("openai", OPENAI)])
@pytest.mark.parametrize("slug,off", [("gpt-6.3-astra", None), ("gpt-6.1-terra", {"effort": "none"})])
@pytest.mark.parametrize("suffix", ["", "-900k"])
def test_openai_native_effort_range(provider, url, slug, off, suffix):
    model = slug + suffix
    for level in ("high", "xhigh", "max"):
        wire = request(provider, url, model, {"effort": level})
        assert wire["model"] == slug
        assert wire["reasoning"]["effort"] == level
        assert session_effort_wire(level, provider, "openai/" + model, "codex_responses", url) == level
    assert request(provider, url, model, {"enabled": False}).get("reasoning") == off


@pytest.mark.parametrize("model,url", [
    ("gpt-6.3-astra", "https://chatgpt.com.example/backend-api/codex"),
    ("gpt-6.1-terra", "https://relay.example/v1"),
    ("gpt-6.1-terra-pro", CODEX), ("gpt-6.3-astra-other", CODEX), ("gpt-5.5", CODEX),
])
def test_no_wildcard_max(model, url):
    assert request("openai-codex", url, model, {"effort": "max"})["reasoning"]["effort"] == "xhigh"


@pytest.mark.parametrize("provider,url", [("xai", "https://api.x.ai/v1"),
                                          ("xai-oauth", "https://cli-chat-proxy.grok.com/v1")])
@pytest.mark.parametrize("model,ceiling", [("grok-4.7", "xhigh"), ("x-ai/grok-4.7-latest", "xhigh"),
                                           ("grok-4.6", "xhigh"), ("grok-4.5", "high")])
def test_grok_session_and_request_agree(provider, url, model, ceiling):
    assert route_effort("none", provider, model, "codex_responses", url) == "none"
    for level in ("low", "medium", "high", "xhigh", "max", "ultra"):
        expected = ceiling if level in {"xhigh", "max", "ultra"} else level
        wire = request(provider, url, model, {"effort": level})
        assert wire.get("reasoning") == {"effort": expected}
        assert session_effort_wire(level, provider, model, "codex_responses", url) == expected


@pytest.mark.parametrize("model,config", [
    ("grok-4.7", None), ("grok-4.7", {"enabled": False}), ("grok-4.7", {"effort": "none"}),
    ("grok-4.70", {"effort": "high"}), ("grok-composer-2.5-fast", {"effort": "high"}),
])
def test_no_implicit_grok_effort_or_priority(model, config):
    wire = request("xai", "https://api.x.ai/v1", model, config, service_tier="priority")
    assert "reasoning" not in wire
    assert "service_tier" not in wire


@pytest.mark.parametrize("start,target,expected", [
    ("grok-4.7", "grok-4.5", "high"), ("grok-4.5", "grok-4.7", "xhigh"),
    ("grok-4.7", "grok-composer-2.5-fast", None),
])
def test_grok_effort_follows_wire_override(start, target, expected):
    wire = request("xai", "https://api.x.ai/v1", start, {"effort": "max"}, model=target)
    assert wire["model"] == target
    assert wire.get("reasoning", {}).get("effort") == expected


@pytest.mark.parametrize("provider,url", [("openai-codex", CODEX), ("openai", OPENAI)])
@pytest.mark.parametrize("start,target,expected", [
    ("gpt-6.3-astra", "gpt-5.5", "xhigh"), ("gpt-5.5", "gpt-6.1-terra", "max"),
])
def test_native_openai_override_uses_target_range(provider, url, start, target, expected):
    wire = request(provider, url, start, {"effort": "max"}, model=target)
    assert wire["model"] == target
    assert wire["reasoning"]["effort"] == expected
