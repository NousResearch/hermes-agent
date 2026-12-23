"""A streamed reply that carries several opaque reasoning blobs keeps the first one.

Claude on GitHub Copilot's chat-completions endpoint streams one ``reasoning_opaque`` per thinking
block, and a single reply can hold two blocks. With claude-opus-5.6, replaying only the last blob makes
the API reject the next request ("The `thinking` block that preceded this one when it was created is
missing"), while replaying the first one is accepted.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent import reasoning_carriers
from agent.chat_completion_helpers import interruptible_streaming_api_call
from run_agent import AIAgent

_MODEL = "claude-opus-5.6"


@pytest.fixture
def declaring_profile(monkeypatch):
    """The keys a provider profile declares (``message_carrier_opaque`` / ``message_carrier_text``)."""
    keys = (("reasoning_opaque",), ("reasoning_text",))
    monkeypatch.setattr(reasoning_carriers, "declared_carrier_keys", lambda: keys)
    return keys


def _serve_sse(deltas: list[dict], finish: str):
    chunks = [
        {"id": "c-1", "object": "chat.completion.chunk", "created": 1, "model": _MODEL,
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


def _stream(deltas: list[dict], finish: str = "tool_calls"):
    server, thread = _serve_sse(deltas, finish)
    try:
        agent = AIAgent(api_key="local-test", base_url=f"http://127.0.0.1:{server.server_port}/v1", provider="custom",
                        model=_MODEL, platform="subagent", quiet_mode=True, skip_memory=True,
                        skip_context_files=True, enabled_toolsets=[], save_trajectories=False)
        try:
            kwargs = {"model": _MODEL, "messages": [{"role": "user", "content": "hi"}]}
            return interruptible_streaming_api_call(agent, kwargs).choices[0].message
        finally:
            agent.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _call(index: int, call_id: str) -> dict:
    return {"tool_calls": [{"index": index, "id": call_id, "type": "function",
                            "function": {"name": "terminal", "arguments": "{}"}}]}


def test_two_thinking_blocks_keep_the_first_opaque_blob(declaring_profile):
    """The order Copilot streams a two-block reply in: text, blob, text, blob, then the tool calls."""
    msg = _stream([
        {"role": "assistant", "reasoning_text": "First I check the logs."},
        {"reasoning_opaque": "BLOB-1"},
        {"reasoning_text": " Then the power events."},
        {"reasoning_opaque": "BLOB-2"},
        _call(0, "call_a"),
        _call(1, "call_b"),
    ])
    assert msg.reasoning_opaque == "BLOB-1"
    assert msg.reasoning_text == "First I check the logs. Then the power events."
    assert [tc.id for tc in msg.tool_calls] == ["call_a", "call_b"]


def test_one_thinking_block_is_unchanged(declaring_profile):
    msg = _stream([
        {"role": "assistant", "reasoning_text": "Only one thought."},
        {"reasoning_opaque": "BLOB-ONLY"},
        {"content": "Done."},
    ], finish="stop")
    assert (msg.reasoning_opaque, msg.reasoning_text, msg.content) == ("BLOB-ONLY", "Only one thought.", "Done.")
