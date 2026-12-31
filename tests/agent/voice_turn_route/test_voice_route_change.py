from types import SimpleNamespace

import pytest

from agent.voice_turn_route import end_voice_turn_route


@pytest.mark.parametrize("bound, capture", [(None, True), ("active", True), ("other", False)])
def test_review_reasoning_requires_the_original_voice_route(bound, capture):
    state = {"reasoning_config": {"effort": "high"}}
    if bound is not None:
        state["route"] = ("provider", bound, None, "chat")
    agent = SimpleNamespace(provider="provider", model="active", base_url=None, api_mode="chat",
                            _voice_route_state=state, _turn_received_provider_response=True,
                            reasoning_config={"effort": "low"}, _voice_review_reasoning=None)
    end_voice_turn_route(agent)
    assert (agent._voice_review_reasoning is not None) is capture
    assert agent.reasoning_config == {"effort": "high"}
