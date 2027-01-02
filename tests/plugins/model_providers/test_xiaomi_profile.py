"""The thinking setting reaches Xiaomi MiMo as its documented on/off switch (#27325)."""

import pytest

import model_tools  # registers the bundled provider profiles
from agent.transports.chat_completions import ChatCompletionsTransport
from providers import get_provider_profile


def _sent(model, reasoning_config):
    kwargs = ChatCompletionsTransport().build_kwargs(
        model=model, messages=[{"role": "user", "content": "hi"}], tools=None, provider_name="xiaomi",
        provider_profile=get_provider_profile("xiaomi"), reasoning_config=reasoning_config)
    return (kwargs.get("extra_body") or {}).get("thinking"), kwargs.get("reasoning_effort")


@pytest.mark.parametrize("model, reasoning_config, thinking", [
    ("mimo-v2.6-pro", {"enabled": False}, {"type": "disabled"}),
    ("mimo-v2.6-flash", {"enabled": True, "effort": "none"}, {"type": "disabled"}),
    ("mimo-v2.6-pro", {"enabled": True, "effort": "max"}, {"type": "enabled"}),
    ("mimo-v2.6-pro", None, None),
    ("mimo-v2.5-pro", {"enabled": False}, None),  # retired, not documented
])
def test_thinking_switch(model, reasoning_config, thinking):
    assert _sent(model, reasoning_config) == (thinking, None)
