"""The thinking setting reaches DashScope-hosted models in the form Alibaba documents (#137174)."""

import pytest

import model_tools  # registers the bundled provider profiles
from agent.transports.chat_completions import ChatCompletionsTransport
from providers import get_provider_profile

OFF = {"enabled": False}


def _level(effort):
    return {"enabled": True, "effort": effort}


def _sent(provider, model, reasoning_config):
    kwargs = ChatCompletionsTransport().build_kwargs(
        model=model, messages=[{"role": "user", "content": "hi"}], tools=None, provider_name=provider,
        provider_profile=get_provider_profile(provider), reasoning_config=reasoning_config)
    return (kwargs.get("extra_body") or {}).get("enable_thinking"), kwargs.get("reasoning_effort")


@pytest.mark.parametrize("model, reasoning_config, sent", [
    ("qwen4-max", OFF, (False, None)),
    ("qwen4-max", {"enabled": True, "effort": "none"}, (False, None)),
    ("qwen4-max", _level("max"), (None, "max")),
    ("qwen3.8-max-0902", _level("ultra"), (None, "max")),  # dated snapshot of a listed model
    ("qwen3.7-plus", _level("high"), (True, None)),  # a switch, no levels
    ("qwen3.7-plus", OFF, (False, None)),
    ("glm-5.3", _level("medium"), (None, "low")),  # accepts low / high / max only
    ("glm-5.3", OFF, (None, None)),  # always thinks: "off" is a request error
    ("qwen3.7-max-2026-05-17", OFF, (None, None)),
    ("qwen3-coder-plus", OFF, (None, None)),  # not a documented thinking model
    ("qwen-plus-2025-04-28", _level("high"), (True, None)),
    ("qwen-plus-2025-01-12", _level("high"), (None, None)),  # a snapshot from before the switch, not listed
    ("MiniMax/MiniMax-M4", _level("low"), (None, "low")),
    ("MiniMax/MiniMax-M4", OFF, (None, None)),
    ("ZHIPU/GLM-5.4", _level("xhigh"), (None, "high")),
    ("ZHIPU/GLM-5.4", OFF, (None, None)),
    ("qwen4-max", None, (None, None)),
])
def test_thinking_setting_follows_the_model(model, reasoning_config, sent):
    for provider in ("alibaba", "alibaba-cn", "alibaba-token-plan", "alibaba-token-plan-cn",
                     "alibaba-coding-plan", "alibaba-coding-plan-cn"):
        assert _sent(provider, model, reasoning_config) == sent
