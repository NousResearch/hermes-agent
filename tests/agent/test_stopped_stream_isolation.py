"""A stopped reply never reaches the next one, and what the user already read of it is saved."""
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from agent.chat_completion_helpers import interruptible_streaming_api_call
from agent.codex_runtime import run_codex_stream


def _agent():
    from run_agent import AIAgent

    agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent._interrupt_requested = False
    agent.shown = []
    agent.stream_delta_callback = agent.shown.append
    return agent


@pytest.mark.parametrize("wire", ["bedrock", "chat"])
def test_a_stopped_request_answered_late_leaves_the_next_reply_alone(wire):
    """Stop ends the wait at once, but the provider may answer the old request seconds later."""
    agent = _agent()
    sent, answer, read = threading.Event(), threading.Event(), threading.Event()

    def late(events):
        def call(**_kwargs):
            sent.set()
            answer.wait(30)

            def stream():
                yield from events
                read.set()
            return {"stream": stream()} if wire == "bedrock" else stream()
        return call

    client = MagicMock()
    if wire == "bedrock":
        agent.api_mode = "bedrock_converse"
        client.converse_stream = late([{"contentBlockDelta": {"delta": {"text": "OLD"}, "contentBlockIndex": 0}},
                                       {"messageStop": {"stopReason": "end_turn"}}])
        target = patch("agent.bedrock_adapter._get_bedrock_runtime_client", return_value=client)
    else:
        delta = SimpleNamespace(content="OLD", tool_calls=None, reasoning_content=None, reasoning=None)
        client.chat.completions.create = late([SimpleNamespace(
            choices=[SimpleNamespace(index=0, delta=delta, finish_reason="stop")], model="m", usage=None)])
        target = patch.object(type(agent), "_create_request_openai_client", return_value=client)

    before = set(threading.enumerate())
    with target:
        def stop():
            sent.wait(30)
            agent._interrupt_requested = True
        threading.Thread(target=stop).start()
        with pytest.raises(InterruptedError):
            interruptible_streaming_api_call(agent, {"modelId": "m", "messages": []})
        agent._interrupt_requested = False  # the next turn starts
        token = agent._claim_stream_writer()
        workers = set(threading.enumerate()) - before
        answer.set()
        deadline = time.monotonic() + 30
        while any(w.is_alive() for w in workers) and time.monotonic() < deadline:
            time.sleep(0.02)

    assert not any(w.is_alive() for w in workers)
    assert agent._stream_writer_is_current(token), "the stopped request took the display from the running reply"
    agent._fire_stream_delta("NEW")
    assert agent.shown == ["NEW"]


def test_stop_during_a_reconnect_saves_the_text_the_user_had_read():
    from agent.turn_api_call import handle_api_interrupt

    agent = _agent()
    agent._persist_session = lambda *a: None
    calls = []

    def create(**_kwargs):
        calls.append(1)
        if len(calls) > 1:  # reconnected, and the user pressed Stop before any new word
            raise InterruptedError("stopped")

        def dropped():
            yield SimpleNamespace(type="response.output_text.delta", delta="Half an answer.")
            raise httpx.RemoteProtocolError("peer closed connection")
        return dropped()

    with pytest.raises(InterruptedError):
        run_codex_stream(agent, {"model": "test/model"}, client=SimpleNamespace(responses=SimpleNamespace(create=create)))
    messages = [{"role": "user", "content": "hi"}]
    handle_api_interrupt(agent, _retry=SimpleNamespace(), thinking_spinner=None, messages=messages,
                         conversation_history=[], api_start_time=time.time(), interrupted=False, final_response=None)

    assert messages[-1]["role"] == "assistant" and messages[-1]["content"] == "Half an answer."
    # The next request can share the call number (a correction refunds it): it must not get this text back.
    agent._current_streamed_assistant_text = ""
    agent._carry_shown_text(restore=True)
    assert agent._current_streamed_assistant_text == ""
