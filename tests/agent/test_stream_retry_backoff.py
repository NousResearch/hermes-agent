"""Stream-level reconnects back off exponentially and stay interruptible (#60029)."""
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from agent import chat_completion_helpers as cch


def _bare_call(agent):
    call = object.__new__(cch._StreamingCall)
    call.agent = agent
    call.api_kwargs = {}
    call.result = {}
    call.clients = SimpleNamespace(diag={}, close_once=MagicMock())
    call._request_cancelled = {"value": False}
    call.deltas_were_sent = {"yes": False}
    call.first_delta_fired = {"done": False}
    call.provider_tool_in_flight = {"yes": False}
    call._cancel_current_stream_attempt = MagicMock()
    call.last_chunk_time = {"t": 0.0}
    return call


def _agent(**kw):
    return SimpleNamespace(
        _interrupt_requested=False,
        _stream_options_unsupported=False,
        _emit_stream_drop=MagicMock(),
        _is_provider_stream_parse_error=lambda e: False,
        **kw,
    )


@pytest.mark.real_retry_backoff
def test_transient_drops_retry_with_capped_exponential_backoff():
    """Each reconnect waits 1s, 2s, 4s, 4s — including Anthropic SDK connection errors."""
    anthropic = pytest.importorskip("anthropic")

    waits = []
    call = _bare_call(_agent())
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    errors = [anthropic.APIConnectionError(request=req), httpx.ConnectError("reset"),
              httpx.ReadError("reset"), httpx.RemoteProtocolError("closed")]
    with patch.object(cch, "_wait_stream_retry_backoff", lambda agent, delay, **kw: waits.append(delay) or True):
        for attempt, err in enumerate(errors):
            assert call._handle_stream_error(err, attempt, max_retries=10) is True
    assert waits == [1.0, 2.0, 4.0, 4.0]
    assert call.last_chunk_time["t"] > 0.0  # stale clock restarted after the backoff
    assert "error" not in call.result


def test_rejected_certificate_is_not_reconnected():
    """The SDK wraps a failed certificate check like a dropped connection; reconnecting repeats it."""
    anthropic = pytest.importorskip("anthropic")
    agent = _agent()
    call = _bare_call(agent)
    error = anthropic.APIConnectionError(request=httpx.Request("POST", "https://127.0.0.1/v1/messages"))
    error.__cause__ = httpx.ConnectError(
        "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate (_ssl.c:1082)")

    assert call._handle_stream_error(error, 0, max_retries=2) is False
    assert call.result["error"] is error


@pytest.mark.real_retry_backoff
@pytest.mark.parametrize("stop", ["interrupt", "request_cancelled"])
def test_backoff_wait_returns_immediately_on_interrupt(stop):
    """/stop and a cancelled request (a failed monitor aborts it) both end the backoff."""
    agent = _agent()
    call = _bare_call(agent)
    fire = ((lambda: setattr(agent, "_interrupt_requested", True)) if stop == "interrupt"
            else (lambda: call._request_cancelled.__setitem__("value", True)))
    threading.Timer(0.2, fire).start()
    start = time.monotonic()
    call._retry_after_drop(httpx.ConnectError("x"), 5, 10, mid_tool_call=False, reason="t")
    assert time.monotonic() - start < 1.0


def _one_shot_agent(printed):
    """A real agent shown the way ``hermes chat -q`` shows it: each delta is printed, but refused as a delivery."""
    from run_agent import AIAgent

    def display(text):
        if text:
            printed.append(text)
        raise RuntimeError("this viewer is owed the final reply")

    return AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
                   skip_context_files=True, skip_memory=True, stream_delta_callback=display)


def _chunk(content=None, finish_reason=None):
    delta = SimpleNamespace(content=content, tool_calls=None, reasoning_content=None, reasoning=None)
    return SimpleNamespace(model="test/model", usage=None, choices=[
        SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)])


@pytest.mark.parametrize("cut, breaks", [("The Ear", 1), (" \n", 0)], ids=["text-on-screen", "nothing-visible"])
def test_reconnected_answer_is_set_apart_from_text_already_printed(cut, breaks):
    """The request is sent again from the start, so its answer must not run on from the cut text. The notice is
    for the screen only: the reply itself never carries it."""
    from agent.i18n import t

    def dropped():
        yield _chunk(cut)
        raise httpx.RemoteProtocolError("peer closed connection")

    printed: list[str] = []
    agent = _one_shot_agent(printed)
    client = MagicMock()
    client.chat.completions.create.side_effect = [dropped(), iter([_chunk("Whole answer."), _chunk(finish_reason="stop")])]
    with patch.object(agent, "_create_request_openai_client", return_value=client), \
            patch.object(cch, "_wait_stream_retry_backoff"):
        response = agent._interruptible_streaming_api_call({})

    notice = f"\n\n{t('cli.stream.reply_restarted')}\n\n"
    assert "".join(printed).strip() == (cut + notice * breaks + "Whole answer.").strip()
    assert response.choices[0].message.content == "".join(agent._unshown_answer_parts) == "Whole answer."


def test_answer_of_a_repeated_call_is_set_apart_too():
    """A wire that gives up after printing text raises to the turn's own retry (Codex Responses, Bedrock)."""
    from agent.i18n import t

    printed: list[str] = []
    agent = _one_shot_agent(printed)
    calls = []

    def call(*_args, **_kwargs):
        calls.append(1)
        if len(calls) == 1:
            agent._fire_stream_delta("The Ear")
            raise httpx.RemoteProtocolError("peer closed connection")
        agent._fire_stream_delta("Whole answer.")
        message = SimpleNamespace(role="assistant", content="Whole answer.", tool_calls=None, reasoning_content=None)
        return SimpleNamespace(id="r", model="test/model", usage=None,
                               choices=[SimpleNamespace(index=0, message=message, finish_reason="stop")])

    with patch.object(agent, "_interruptible_streaming_api_call", side_effect=call), \
            patch("agent.turn_api_error.interruptible_backoff_sleep", return_value=None):
        result = agent.run_conversation("hi")

    assert "".join(printed) == f"The Ear\n\n{t('cli.stream.reply_restarted')}\n\nWhole answer."
    assert result["final_response"] == "Whole answer."
