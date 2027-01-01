"""An opened thinking block is announced before any of its text exists, on both native wires."""
from types import SimpleNamespace

from agent.codex_runtime import _consume_codex_event_stream


def test_codex_reasoning_item_is_announced_before_its_text():
    seen = []
    events = [
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "rs_1"}},
        {"type": "response.reasoning_summary_text.delta", "output_index": 0, "item_id": "rs_1", "delta": "plan"},
        {"type": "response.output_item.added", "output_index": 1,
         "item": {"type": "message", "id": "msg_1", "role": "assistant", "content": []}},
        {"type": "response.output_text.delta", "output_index": 1, "item_id": "msg_1", "delta": "hi"},
        {"type": "response.completed", "response": {"status": "completed"}},
    ]
    _consume_codex_event_stream(
        events, model="m", on_reasoning_started=lambda: seen.append("started"),
        on_reasoning_delta=lambda t: seen.append(t), on_text_delta=lambda t: seen.append(t))
    assert seen == ["started", "plan", "hi"]


def test_viewer_hears_thinking_started_while_reasoning_text_is_hidden():
    from gateway import local_viewer_events
    from gateway.config import Platform
    from tests.gateway.test_local_viewer_events_turn import _turn

    published = []
    agent = SimpleNamespace(tool_gen_callback=None, _print_fn=None, thinking_callback=None, reaction_callback=None,
                            reasoning_callback=None, reasoning_started_callback=None)
    previous = local_viewer_events.wire(_turn(Platform.LOCAL, published), agent)
    agent.reasoning_started_callback()
    assert published == [("reasoning.started", {})]
    assert agent.reasoning_callback is None  # asking for the text would change the provider request
    local_viewer_events.restore(agent, previous)
    assert agent.reasoning_started_callback is None
