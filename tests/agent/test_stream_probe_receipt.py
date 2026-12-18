"""A completed unmask-probe reply is booked once: by the loop when returned, else (interrupt or failed
replay after the probe) as a discarded receipt on the caller thread. Usage-less probes book nothing.
The probe is held under its own typed key naming the failed attempt, also across a caller handoff."""
import threading

import httpx
import openai
import pytest
from openai._models import construct_type
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk
from types import SimpleNamespace as NS

from agent.chat_completion_stream_monitor import ProbeReceiptKey
from tests.agent import test_run_agent_providers_streaming as streaming

agent, _mock_plugin_discovery = streaming.agent, streaming._mock_plugin_discovery  # shared fixtures
FULL = dict(prompt_tokens=17, completion_tokens=3, total_tokens=20)


def _usage(u):
    return construct_type(type_=ChatCompletionChunk, value=dict(
        id="c", created=1, object="chat.completion.chunk", model="test/model", choices=[], usage=u)).usage


@pytest.mark.parametrize("inline", [False, True], ids=["thread", "inline"])
@pytest.mark.parametrize("opening,probe_usage,replay,expect", [
    ("trailer", FULL, "interrupt", [2, 28, 5]),
    ("preopen", FULL, "interrupt", [1, 17, 3]),
    ("preopen", FULL, "raise", [1, 17, 3]),  # replay failed: the paid reply is discarded, not lost
    ("preopen", {}, "interrupt", [0, 0, 0]),  # empty probe usage: nothing invented
    ("preopen", dict(prompt_tokens=17, completion_tokens=-1), "interrupt", [0, 0, 0]),  # malformed
    ("trailer", FULL, "ok", [2, 28, 5]),  # returned: the loop books it, no duplicate
    ("preopen", FULL, "ok", [1, 17, 3]),
    ("preopen", None, "ok", [1, 0, 0]),  # usage-less returned reply: the loop's count only
], ids=["trailer_int", "preopen_int", "preopen_replay_fail", "empty_int", "malformed_int", "trailer_ok", "preopen_ok", "none_ok"])
def test_probe_reply_booked_once(agent, monkeypatch, inline, opening, probe_usage, replay, expect):
    import agent.chat_completion_helpers as h
    import agent.turn_usage as tu
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "1")
    monkeypatch.setattr(h, "should_use_direct_api_call", lambda a: inline)
    agent._stream_5xx_probe_ts = None
    caller, posts, booked_on = threading.current_thread(), [], []
    orig_record = tu.record_response_usage

    def record(a, r, **kw):
        booked_on.append(threading.current_thread() is caller)
        return orig_record(a, r, **kw)
    monkeypatch.setattr(tu, "record_response_usage", record)

    def stats():
        return [agent.session_api_calls, agent.session_prompt_tokens, agent.session_completion_tokens]

    def stream():
        yield construct_type(type_=ChatCompletionChunk, value=dict(id="c", created=1, object="chat.completion.chunk",
                             model="test/model", choices=[], usage=dict(prompt_tokens=11, completion_tokens=2, total_tokens=13)))
        yield NS(model="test/model", choices=[], error_type="503", error_message="busy")

    def create(**kw):
        posts.append(bool(kw.get("stream")))
        if kw.get("stream"):
            if opening == "preopen":
                raise openai.InternalServerError("opaque", response=httpx.Response(
                    500, request=httpx.Request("POST", "http://x.invalid")), body=None)
            return stream()
        r = streaming._mock_response(content="probe", finish_reason="stop")
        r.usage = None if probe_usage is None else _usage(probe_usage)
        return r
    agent.client.chat.completions.create.side_effect = create
    orig_replay, orig_hold, held_keys = h._StreamingCall._replay_final_response, h._StreamingCall._hold_receipt, []

    def hold(self, key, trailer):
        held_keys.append((key, self.stream_attempt_state["current"]))
        return orig_hold(self, key, trailer)
    monkeypatch.setattr(h._StreamingCall, "_hold_receipt", hold)

    def replay_hook(self, final):
        if replay == "interrupt":
            self.agent._interrupt_requested = True  # a stop arriving inside the replay callbacks
        elif replay == "raise":
            raise RuntimeError("replay failed")
        return orig_replay(self, final)
    monkeypatch.setattr(h._StreamingCall, "_replay_final_response", replay_hook)
    try:
        r = agent._interruptible_streaming_api_call({"model": "test/model", "messages": []})
        assert replay == "ok" and r.choices[0].message.content == "probe"
        tu.record_response_usage(agent, r, messages=[], api_call_count=1, api_duration=0.1,
                                 compression_attempts=0, max_compression_attempts=0)
    except (InterruptedError, openai.InternalServerError, RuntimeError):
        assert replay != "ok"
    assert posts == [True, False]  # no new request
    assert stats() == expect
    assert all(booked_on)  # every booking on the caller thread
    probe_keys = [(key, current) for key, current in held_keys if not isinstance(key, int)]
    assert [key for key, _ in probe_keys] == [ProbeReceiptKey(1)] == [ProbeReceiptKey(c) for _, c in probe_keys]
