"""An explicit disable on xAI Responses must not fall back to the model default."""

from types import SimpleNamespace

import pytest

from agent.auxiliary_client import _build_call_kwargs, _CodexCompletionsAdapter
from agent.transports.codex import ResponsesApiTransport
from agent.voice_turn_route import _voice_reasoning

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("model", ["grok-4.3", "x-ai/grok-4.3-latest"])
def test_grok_43_explicit_disable_differs_from_unset(model):
    params = dict(model=model, messages=MESSAGES, tools=[], is_xai_responses=True)
    assert ResponsesApiTransport().build_kwargs(**params)["reasoning"] == {"effort": "medium"}
    disabled = ResponsesApiTransport().build_kwargs(**params, reasoning_config={"enabled": False})
    assert disabled["reasoning"] == {"effort": "none"}


@pytest.mark.parametrize("model", ["grok-4.30", "grok-4.5", "grok-4.6", "grok-4.7"])
def test_grok_omits_unsupported_disable(model):
    kw = ResponsesApiTransport().build_kwargs(
        model=model, messages=MESSAGES, tools=[], is_xai_responses=True, reasoning_config={"enabled": False},
    )
    assert "reasoning" not in kw


@pytest.mark.parametrize(("start", "target"), [("grok-4.3", "grok-4.7"), ("grok-4.7", "grok-4.3")])
@pytest.mark.parametrize("config", [{"enabled": False}, {"effort": "none"}])
def test_disable_follows_the_target_model(start, target, config):
    kw = ResponsesApiTransport().build_kwargs(
        model=start, messages=MESSAGES, tools=[], is_xai_responses=True,
        reasoning_config=config, request_overrides={"model": target},
    )
    assert kw["model"] == target
    assert kw.get("reasoning") == ({"effort": "none"} if target == "grok-4.3" else None)


@pytest.mark.parametrize(("model", "expected"), [
    ("grok-4.3", {"effort": "none"}), ("grok-4.3-latest", {"effort": "none"}),
    ("grok-4.30", None), ("grok-4.6", None),
])
def test_auxiliary_and_voice_disables_follow_the_same_capability(model, expected):
    base_url = "https://api.x.ai/v1"
    adapter = _CodexCompletionsAdapter(SimpleNamespace(base_url=base_url), model)

    def wire(config):
        kwargs = _build_call_kwargs("xai", model, MESSAGES, reasoning_config=config, base_url=base_url)
        return adapter._build_responses_kwargs(kwargs)[0]

    disabled = wire({"enabled": False})
    assert disabled.get("reasoning") == expected
    assert "include" not in disabled
    assert "reasoning" not in wire(None)
    agent = SimpleNamespace(model=model, api_mode="codex_responses", provider="xai", base_url=base_url)
    assert _voice_reasoning(agent, {"enabled": False}) == ({"enabled": False} if expected else {"enabled": True, "effort": "low"})
