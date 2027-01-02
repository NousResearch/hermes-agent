"""Vertex / Google OpenAI-compat streaming thought chunks route to reasoning, not content."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from openai import OpenAI

from agent.auxiliary_client import _ChatStreamAccumulator
from agent.chat_completion_helpers import build_assistant_message, interruptible_streaming_api_call
from agent.chat_completion_helpers_relay import RelayChatAccumulator
from agent.transports.chat_completions import ChatCompletionsTransport
from run_agent import AIAgent

_MODEL = "google/gemini-4-neon"
_THOUGHT = {"google": {"thought": True}}


def _serve_sse(deltas: list[dict], finish: str):
    """Loopback stand-in speaking Vertex's OpenAI-compat chunk shape (thoughts flagged per delta)."""
    chunks = [
        {"id": "vertex-1", "object": "chat.completion.chunk", "created": 1, "model": _MODEL,
         "choices": [{"index": 0, "delta": d, "finish_reason": finish if i == len(deltas) - 1 else None}]}
        for i, d in enumerate(deltas)
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _agent(base_url: str, text: list[str], reasoning: list[str]) -> AIAgent:
    return AIAgent(api_key="local-test", base_url=base_url, provider="vertex", model=_MODEL, platform="subagent",
                   quiet_mode=True, skip_memory=True, skip_context_files=True, enabled_toolsets=[],
                   save_trajectories=False, stream_delta_callback=text.append, reasoning_callback=reasoning.append)


@pytest.mark.parametrize("collector", ["main", "relay", "aux"])
def test_vertex_thought_parts_reach_reasoning_only(collector):
    """Flagged thought text never reaches visible content; it joins (never replaces) reasoning already on the
    delta; an explicit ``thought: false`` part and the text-turn signature are left alone."""
    deltas = [
        {"role": "assistant", "content": "**Estimating Progress**\n\nStep 1.", "extra_content": _THOUGHT},
        {"role": "assistant", "content": " and its thought part.", "reasoning_content": "**Checking Result**\n\nOwn",
         "extra_content": _THOUGHT},
        {"role": "assistant", "content": "Final ", "extra_content": {"google": {"thought": False}}},
        {"role": "assistant", "content": "answer."},
        {"role": "assistant", "content": "", "extra_content": {"google": {"thought_signature": "SIG_TEXT"}}},
    ]
    sep = "" if collector == "aux" else "\n\n"  # aux joins raw parts; the others re-insert block separators
    want = f"**Estimating Progress**\n\nStep 1.{sep}**Checking Result**\n\nOwn and its thought part."
    server, thread = _serve_sse(deltas, "stop")
    base_url = f"http://127.0.0.1:{server.server_port}/v1"
    kwargs = {"model": _MODEL, "messages": [{"role": "user", "content": "hi"}]}
    try:
        if collector == "main":
            text: list[str] = []
            reasoning: list[str] = []
            agent = _agent(base_url, text, reasoning)
            response = interruptible_streaming_api_call(agent, kwargs)
            msg = response.choices[0].message
            assert ("".join(text), "".join(reasoning)) == ("Final answer.", want)
            assert (msg.content, msg.reasoning_content) == ("Final answer.", want)
            assert msg.extra_content == {"google": {"thought_signature": "SIG_TEXT"}}
            normalized = ChatCompletionsTransport().normalize_response(response)
            stored = build_assistant_message(agent, normalized, normalized.finish_reason)
            assert (stored["content"], stored["reasoning"]) == ("Final answer.", want)
        elif collector == "relay":
            acc = RelayChatAccumulator()
            with OpenAI(api_key="local-test", base_url=base_url) as client:
                with client.chat.completions.create(**kwargs, stream=True) as stream:
                    for chunk in stream:
                        acc.observe(chunk.model_dump(mode="json"))
            msg = acc.finalize()["choices"][0]["message"]
            assert (msg["content"], msg["reasoning_content"]) == ("Final answer.", want)
        else:
            acc = _ChatStreamAccumulator(model=_MODEL)
            with OpenAI(api_key="local-test", base_url=base_url) as client:
                with client.chat.completions.create(**kwargs, stream=True) as stream:
                    for chunk in stream:
                        acc.feed(chunk)
            msg = acc.finish().choices[0].message
            assert (msg.content, msg.reasoning) == ("Final answer.", want)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_vertex_thought_and_tool_call_in_same_delta_preserves_both():
    deltas = [
        {"role": "assistant", "content": "**Calling Tool**\n\nFetching weather.", "extra_content": _THOUGHT,
         "tool_calls": [{"index": 0, "id": "call_combo", "type": "function",
                         "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                         "extra_content": {"google": {"thought_signature": "SIG_COMBO"}}}]},
        {"role": "assistant", "content": ""},
    ]
    server, thread = _serve_sse(deltas, "tool_calls")
    try:
        text: list[str] = []
        reasoning: list[str] = []
        agent = _agent(f"http://127.0.0.1:{server.server_port}/v1", text, reasoning)
        response = interruptible_streaming_api_call(agent, {"model": _MODEL, "messages": [{"role": "user", "content": "hi"}]})
        msg = response.choices[0].message
        assert text == [] and msg.content is None
        assert "".join(reasoning) == msg.reasoning_content == "**Calling Tool**\n\nFetching weather."
        assert [tc.function.name for tc in msg.tool_calls] == ["get_weather"]
        assert msg.tool_calls[0].extra_content == {"google": {"thought_signature": "SIG_COMBO"}}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
