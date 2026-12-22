"""The profile's unset-effort default is deferred past the LLM request middleware.

An unset ``agent.reasoning_effort`` normally bakes the profile default (custom: ``medium``)
into the payload BEFORE the middleware runs, so a reasoning-effort plugin sees a request already
carrying ``reasoning_effort`` and treats it as explicit. The default is therefore deferred: the
request the plugin sees carries reasoning fields only when the user actually configured them
(``agent.reasoning_effort``, per-model overrides, per-task kanban effort, the /reasoning picker),
and Hermes re-applies the profile default only if the plugin left the request bare.
"""

from unittest.mock import patch

import pytest


class _Agent:
    """The attributes the deferral helpers read."""

    def __init__(self, reasoning_config=None, *, provider="custom:relay", model="moonshotai/kimi-k3",
                 api_mode="chat_completions", base_url="http://relay.example/v1"):
        self.reasoning_config = reasoning_config
        self.provider = provider
        self.model = model
        self.api_mode = api_mode
        self.base_url = base_url
        self.session_id = "sess-1"
        self.platform = ""
        self.tools = []
        self._ollama_num_ctx = None
        self._wire_reasoning_config = None

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def test_gate_defers_the_profile_default():
    from agent.turn_api_request import _default_reasoning_present
    agent = _Agent()
    api_kwargs = {"model": "moonshotai/kimi-k3", "reasoning_effort": "medium"}
    with patch("agent.models_dev.get_model_capabilities", return_value=None):
        assert _default_reasoning_present(agent, api_kwargs) is True


def test_gate_refuses_an_explicit_effort():
    from agent.turn_api_request import _default_reasoning_present
    agent = _Agent({"enabled": True, "effort": "low"})
    api_kwargs = {"model": "moonshotai/kimi-k3", "reasoning_effort": "low"}
    with patch("agent.models_dev.get_model_capabilities", return_value=None):
        assert _default_reasoning_present(agent, api_kwargs) is False


def test_gate_refuses_a_disable_marker():
    from agent.turn_api_request import _default_reasoning_present
    agent = _Agent()
    api_kwargs = {"model": "moonshotai/kimi-k3", "reasoning_effort": "none"}
    with patch("agent.models_dev.get_model_capabilities", return_value=None):
        assert _default_reasoning_present(agent, api_kwargs) is False


def test_gate_refuses_missing_effort_and_non_chat_wires():
    from agent.turn_api_request import _default_reasoning_present
    with patch("agent.models_dev.get_model_capabilities", return_value=None):
        assert _default_reasoning_present(_Agent(), {"model": "moonshotai/kimi-k3"}) is False
        assert _default_reasoning_present(
            _Agent(api_mode="responses"), {"model": "moonshotai/kimi-k3", "reasoning_effort": "medium"}
        ) is False


def test_gate_refuses_an_explicit_request_override():
    """A request_overrides reasoning_effort is never the profile default, even when its
    value differs from the default (the reviewer's regression)."""
    from agent.turn_api_request import _default_reasoning_present
    agent = _Agent()
    agent.request_overrides = {"reasoning_effort": "high"}
    api_kwargs = {"model": "moonshotai/kimi-k3", "reasoning_effort": "high"}
    with patch("agent.models_dev.get_model_capabilities", return_value=None):
        assert _default_reasoning_present(agent, api_kwargs) is False


def test_gate_refuses_an_explicit_override_equal_to_the_default():
    """The stricter case: an override equal to the profile default must still be visible
    to the middleware — the default is never deferred over an explicit value."""
    from agent.turn_api_request import _default_reasoning_present
    agent = _Agent()
    agent.request_overrides = {"reasoning_effort": "medium"}
    api_kwargs = {"model": "moonshotai/kimi-k3", "reasoning_effort": "medium"}
    with patch("agent.models_dev.get_model_capabilities", return_value=None):
        assert _default_reasoning_present(agent, api_kwargs) is False


def test_gate_still_defers_with_other_overrides():
    """request_overrides carrying only unrelated keys (e.g. speed) must not disable the
    deferral — the payload's reasoning_effort is still the profile default."""
    from agent.turn_api_request import _default_reasoning_present
    agent = _Agent()
    agent.request_overrides = {"speed": "fast"}
    api_kwargs = {"model": "moonshotai/kimi-k3", "reasoning_effort": "medium"}
    with patch("agent.models_dev.get_model_capabilities", return_value=None):
        assert _default_reasoning_present(agent, api_kwargs) is True


def test_reapply_fills_the_profile_default_when_the_plugin_left_it_bare():
    from agent.turn_api_request import _reapply_default_reasoning
    agent = _Agent()
    api_kwargs = {"model": "moonshotai/kimi-k3", "messages": [{"role": "user", "content": "hi"}]}
    with patch("agent.models_dev.get_model_capabilities", return_value=None):
        out = _reapply_default_reasoning(agent, api_kwargs)
    assert out.get("reasoning_effort") == "medium"
    assert agent._wire_reasoning_config == {"enabled": True, "effort": "medium"}


def test_reapply_does_not_record_default_when_profile_reapply_fails():
    from unittest.mock import Mock

    from agent.turn_api_request import _reapply_default_reasoning
    agent = _Agent()
    api_kwargs = {"model": "moonshotai/kimi-k3", "messages": [{"role": "user", "content": "hi"}]}
    profile = Mock()
    profile.build_api_kwargs_extras.side_effect = RuntimeError("profile unavailable")
    with patch("agent.models_dev.get_model_capabilities", return_value=None), patch(
        "providers.get_provider_profile", return_value=profile
    ):
        out = _reapply_default_reasoning(agent, api_kwargs)
    assert "reasoning_effort" not in out
    assert agent._wire_reasoning_config is None


def test_reapply_leaves_a_plugin_pick_alone():
    from agent.turn_api_request import _reapply_default_reasoning
    agent = _Agent()
    api_kwargs = {"model": "moonshotai/kimi-k3", "messages": [{"role": "user", "content": "hi"}],
                  "reasoning_effort": "high"}
    with patch("agent.models_dev.get_model_capabilities", return_value=None):
        out = _reapply_default_reasoning(agent, api_kwargs)
    assert out.get("reasoning_effort") == "high"
    assert agent._wire_reasoning_config == {"enabled": True, "effort": "high"}


def test_wire_config_from_payload_round_trips():
    from agent.turn_api_request import _wire_config_from_payload
    assert _wire_config_from_payload({"reasoning_effort": "high"}) == {"enabled": True, "effort": "high"}
    assert _wire_config_from_payload({"reasoning_effort": "none"}) == {"enabled": True, "effort": "none"}
    assert _wire_config_from_payload({"model": "moonshotai/kimi-k3"}) is None
    # A nested reasoning body on the payload round-trips.
    assert _wire_config_from_payload({"extra_body": {"reasoning": {"enabled": True, "effort": "low"}}}) == {
        "enabled": True, "effort": "low"}
