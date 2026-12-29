"""A viewer hears that the model has answered before the end-of-turn work runs, and only then."""
from types import SimpleNamespace

import pytest

from agent import conversation_loop


@pytest.mark.parametrize("final_response, interrupted, expected", [
    ("All done.", False, ["finishing", "finalize"]),
    # No answer yet: the finalizer may still ask the model for a summary.
    (None, False, ["finalize"]),
    ("Stopped.", True, ["finalize"]),
])
def test_finishing_is_announced_before_end_of_turn_work(monkeypatch, final_response, interrupted, expected):
    order = []

    def finalize_turn(agent, *, final_response, interrupted):
        order.append("finalize")
        return {"final_response": final_response}

    monkeypatch.setattr(conversation_loop, "finalize_turn", finalize_turn)
    agent = SimpleNamespace(_fire_turn_finishing=lambda: order.append("finishing"))
    state = SimpleNamespace(final_response=final_response, interrupted=interrupted)
    assert conversation_loop._finalize_from_state(agent, state) == {"final_response": final_response}
    assert order == expected


def test_local_viewer_gets_the_event_for_its_own_turn_only():
    from gateway import local_viewer_events
    from gateway.config import Platform
    from tests.gateway.test_local_viewer_events_turn import _turn

    published = []
    agent = SimpleNamespace(tool_gen_callback=None, _print_fn=None, thinking_callback=None, reaction_callback=None,
                            reasoning_callback=None, turn_finishing_callback=None)
    previous = local_viewer_events.wire(_turn(Platform.LOCAL, published), agent)
    agent.turn_finishing_callback()
    assert published == [("turn.finishing", {})]
    local_viewer_events.restore(agent, previous)
    assert agent.turn_finishing_callback is None
