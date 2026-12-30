"""Native Mistral streams reasoning as typed ``thinking`` parts of ``delta.content``."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def _chunk(content=None, finish_reason=None):
    delta = SimpleNamespace(content=content, tool_calls=None, reasoning_content=None, reasoning=None)
    choice = SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], model=None, usage=None)


def _think(text, **extra):
    return _chunk(content=[{"type": "thinking", "thinking": [{"type": "text", "text": text}], **extra}])


@patch("run_agent.AIAgent._create_request_openai_client")
@patch("run_agent.AIAgent._close_request_openai_client")
def _stream(chunks, mock_close, mock_create):
    from run_agent import AIAgent

    reasoning_deltas, text_deltas = [], []
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = iter(chunks)
    mock_create.return_value = mock_client
    agent = AIAgent(
        api_key="test-key", base_url="https://api.mistral.ai/v1", model="mistral-large-4",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
        stream_delta_callback=lambda t: text_deltas.append(t),
        reasoning_callback=lambda t: reasoning_deltas.append(t),
    )
    agent.api_mode = "chat_completions"
    agent._interrupt_requested = False
    return agent._interruptible_streaming_api_call({}), reasoning_deltas, text_deltas


def test_mistral_thinking_parts_stream_as_reasoning():
    response, reasoning_deltas, text_deltas = _stream(
        [_think("Let me think"), _think(" about this"), _chunk(content="The answer is 42"), _chunk(finish_reason="stop")])

    assert reasoning_deltas == ["Let me think", " about this"]
    assert text_deltas == ["The answer is 42"]
    assert response.choices[0].message.reasoning_content == "Let me think about this"
    assert response.choices[0].message.content == "The answer is 42"


def test_signed_thinking_parts_never_become_plain_reasoning():
    """A signed block is a summary written by another model (#21944): no readable or replayed reasoning."""
    response, reasoning_deltas, text_deltas = _stream(
        [_think("summary", signature="sig"), _chunk(content="Done"), _chunk(finish_reason="stop")])

    assert reasoning_deltas == []
    assert text_deltas == ["Done"]
    assert getattr(response.choices[0].message, "reasoning_content", None) is None
    assert response.choices[0].message.content == "Done"
