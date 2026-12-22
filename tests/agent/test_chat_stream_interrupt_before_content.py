"""A local stop racing the first chunk must bypass provider retry handling."""

from types import SimpleNamespace
from unittest.mock import Mock

from agent import relay_llm
from agent.chat_completion_helpers import _StreamingCall


def test_interrupt_on_first_chat_chunk_closes_stream_without_retry(monkeypatch):
    agent = SimpleNamespace(
        api_mode="chat_completions",
        provider="openai",
        model="test-model",
        base_url="https://example.invalid/v1",
        _interrupt_requested=False,
        _stream_diag_init=dict,
        _touch_activity=Mock(),
    )
    closed = Mock()

    def chunks():
        try:
            agent._interrupt_requested = True
            yield SimpleNamespace(choices=[])
        finally:
            closed()

    stream = Mock(side_effect=lambda *args, **kwargs: chunks())
    monkeypatch.setattr(relay_llm, "stream", stream)
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "2")
    call = _StreamingCall(agent, {}, on_first_delta=None)
    handle_error = Mock(return_value=False)
    monkeypatch.setattr(call, "_handle_stream_error", handle_error)

    call._call()

    assert isinstance(call.result["error"], InterruptedError)
    assert call.result["response"] is None
    stream.assert_called_once()
    closed.assert_called_once()
    handle_error.assert_not_called()


def test_provider_interrupted_error_without_local_stop_uses_normal_handler(monkeypatch):
    agent = SimpleNamespace(api_mode="chat_completions", _interrupt_requested=False)
    call = _StreamingCall(agent, {}, on_first_delta=None)
    error = InterruptedError("provider read interrupted")
    monkeypatch.setattr(call, "_call_wire", Mock(side_effect=error))
    handle_error = Mock(return_value=False)
    monkeypatch.setattr(call, "_handle_stream_error", handle_error)
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "2")

    call._call()

    handle_error.assert_called_once_with(error, 0, 2)
