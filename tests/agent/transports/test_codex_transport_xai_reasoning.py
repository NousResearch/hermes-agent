"""An explicit disable on xAI Responses must not fall back to the model default."""

import pytest

from agent.transports.codex import ResponsesApiTransport


@pytest.fixture
def transport():
    return ResponsesApiTransport()


@pytest.mark.parametrize("model", ["grok-4.3", "x-ai/grok-4.3-latest"])
def test_grok_43_explicit_disable_differs_from_unset(transport, model):
    params = dict(model=model, messages=[{"role": "user", "content": "hi"}], tools=[], is_xai_responses=True)
    assert transport.build_kwargs(**params)["reasoning"] == {"effort": "medium"}
    disabled = transport.build_kwargs(**params, reasoning_config={"enabled": False})
    assert disabled["reasoning"] == {"effort": "none"}


@pytest.mark.parametrize("model", ["grok-4.30", "grok-4.5", "grok-4.6", "grok-4.7"])
def test_grok_omits_unsupported_disable(transport, model):
    kw = transport.build_kwargs(
        model=model, messages=[{"role": "user", "content": "hi"}], tools=[],
        is_xai_responses=True, reasoning_config={"enabled": False},
    )
    assert "reasoning" not in kw


@pytest.mark.parametrize(("start", "target"), [("grok-4.3", "grok-4.7"), ("grok-4.7", "grok-4.3")])
@pytest.mark.parametrize("config", [{"enabled": False}, {"effort": "none"}])
def test_disable_follows_the_target_model(transport, start, target, config):
    kw = transport.build_kwargs(
        model=start, messages=[{"role": "user", "content": "hi"}], tools=[], is_xai_responses=True,
        reasoning_config=config, request_overrides={"model": target},
    )
    assert kw["model"] == target
    assert kw.get("reasoning") == ({"effort": "none"} if target == "grok-4.3" else None)