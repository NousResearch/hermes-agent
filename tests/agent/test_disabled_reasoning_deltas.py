"""Regression tests for dropping streamed reasoning deltas when reasoning is disabled (#171205)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from openai import OpenAI
from openai.types.chat import ChatCompletion

from agent.chat_completion_helpers import (
    build_assistant_message,
    interruptible_streaming_api_call,
    is_reasoning_disabled,
)
from agent.chat_completion_helpers_relay import RelayChatAccumulator
from agent.transports.chat_completions import ChatCompletionsTransport
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session


@pytest.mark.parametrize(
    ("api_kwargs", "agent_rc", "expected"),
    [
        ({"reasoning_effort": "none"}, None, True),
        ({"reasoning_effort": "NONE"}, None, True),
        ({"reasoning_effort": "medium"}, {"enabled": False, "effort": "none"}, False),
        ({"extra_body": {"reasoning": {"enabled": False}}}, None, True),
        ({"extra_body": {"reasoning": {"effort": "none"}}}, None, True),
        ({"extra_body": {"thinking": {"type": "disabled"}}}, None, True),
        ({"extra_body": {"enable_thinking": False}}, None, True),
        ({}, {"enabled": False, "effort": "none"}, True),
        ({}, {"effort": "medium"}, False),
        ({}, None, False),
    ],
)
def test_is_reasoning_disabled_cases(api_kwargs, agent_rc, expected):
    agent = SimpleNamespace(reasoning_config=agent_rc) if agent_rc is not None else None
    assert is_reasoning_disabled(api_kwargs, agent) is expected


@pytest.mark.parametrize("collector", ["main", "relay"])
@pytest.mark.parametrize("reasoning_effort", ["none", "medium"])
def test_disabled_reasoning_drops_streamed_deltas_and_persistence(tmp_path, collector, reasoning_effort):
    deltas = [
        {"role": "assistant", "reasoning_content": "Internal hidden thought"},
        {"reasoning": "More hidden reasoning", "reasoning_details": [{"type": "reasoning.text", "text": "Detail thought"}]},
        {"content": "Visible final answer"},
    ]
    seen_reasoning_callbacks = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            _ = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for index, delta in enumerate(deltas):
                chunk = {
                    "id": "local-proof",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": "stop" if index == len(deltas) - 1 else None,
                        }
                    ],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"
    agent = AIAgent(
        api_key="local-test",
        base_url=base_url,
        provider="custom",
        model="test-model",
        platform="subagent",
        quiet_mode=True,
        skip_memory=True,
        skip_context_files=True,
        enabled_toolsets=[],
        save_trajectories=False,
        reasoning_callback=seen_reasoning_callbacks.append,
    )
    if reasoning_effort == "none":
        agent.reasoning_config = {"enabled": False, "effort": "none"}
    kwargs = {
        "model": "test-model",
        "reasoning_effort": reasoning_effort,
        "messages": [{"role": "user", "content": "hi"}],
    }
    try:
        if collector == "main":
            response = interruptible_streaming_api_call(agent, kwargs)
        else:
            acc = RelayChatAccumulator(suppress_reasoning=is_reasoning_disabled(kwargs, agent))
            with OpenAI(api_key="local-test", base_url=base_url) as client:
                with client.chat.completions.create(**kwargs, stream=True) as stream:
                    for chunk in stream:
                        acc.observe(chunk.model_dump(mode="json"))
            recorded = acc.finalize()
            recorded["choices"][0]["index"] = 0
            response = ChatCompletion.model_validate(
                {"id": "local-proof", "created": 1, "object": "chat.completion", **recorded}
            )

        assert response.choices[0].message.content == "Visible final answer"
        normalized = ChatCompletionsTransport().normalize_response(response)
        message = build_assistant_message(agent, normalized, normalized.finish_reason)

        with open_persistence(profile_scope(home=tmp_path)) as db:
            seed_session(db, "reasoning-none-proof", "cli")
            db.messages.append_batch("reasoning-none-proof", [NewMessage.from_live(message)])
        with open_persistence(profile_scope(home=tmp_path)) as db:
            replay = conversation(db, "reasoning-none-proof")

        if reasoning_effort == "none":
            assert getattr(response.choices[0].message, "reasoning_content", None) is None
            assert getattr(response.choices[0].message, "reasoning_details", None) is None
            assert seen_reasoning_callbacks == []
            assert not message.get("reasoning")
            assert message.get("reasoning_content") is None
            assert message.get("reasoning_details") is None
            assert not replay[0].get("reasoning")
            assert replay[0].get("reasoning_content") is None
        else:
            assert "Internal hidden thought" in (getattr(response.choices[0].message, "reasoning_content", "") or "")
            assert replay[0].get("reasoning_content")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
