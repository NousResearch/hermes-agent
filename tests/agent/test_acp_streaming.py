"""Live ACP streaming: updates reach the OpenAI stream before turn completion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agent.acp_client import ACPClient

_SERVER = '''import json, os, sys, time

mode, sentinel = sys.argv[1], sys.argv[2]


def send(obj):
    print(json.dumps(obj), flush=True)


def notify(kind, text):
    send({"jsonrpc": "2.0", "method": "session/update",
          "params": {"update": {"sessionUpdate": kind, "content": {"text": text}}}})


def wait_sentinel():
    deadline = time.time() + 5
    while not os.path.exists(sentinel) and time.time() < deadline:
        time.sleep(0.02)


USAGE = {"stopReason": "end_turn",
         "usage": {"inputTokens": 11, "outputTokens": 4, "totalTokens": 15}}

for line in sys.stdin:
    req = json.loads(line)
    method, rid = req.get("method"), req.get("id")
    reply = {"jsonrpc": "2.0", "id": rid}
    if method == "initialize":
        reply["result"] = {"protocolVersion": 1}
    elif method == "session/new":
        reply["result"] = {"sessionId": "s1", "configOptions": [{
            "id": "model", "category": "model", "currentValue": "open-model",
            "options": [{"value": "open-model"}]}]}
    elif method == "session/prompt":
        if mode == "text":
            notify("agent_message_chunk", "Bonjour ")
            wait_sentinel()
            notify("agent_message_chunk", "monde")
        elif mode == "reasoning":
            notify("agent_thought_chunk", "penser ")
            wait_sentinel()
            notify("agent_thought_chunk", "encore")
            notify("agent_message_chunk", "ok")
        elif mode == "tool":
            notify("agent_message_chunk", "Avant <tool_")
            wait_sentinel()
            notify("agent_message_chunk",
                   'call>{"id":"c1","type":"function","function":{"name":"read_file",'
                   '"arguments":"{\\\\"path\\\\":\\\\"/tmp/x\\\\"}"}}</tool_call> apres')
        reply["result"] = USAGE
    else:
        reply["result"] = {}
    send(reply)
'''


def _client_and_stream(tmp_path: Path, mode: str):
    script = tmp_path / "stream_agent.py"
    script.write_text(_SERVER, encoding="utf-8")
    sentinel = tmp_path / "continue"
    client = ACPClient(command=sys.executable, args=[str(script), mode, str(sentinel)], acp_cwd=str(tmp_path))
    stream = client.chat.completions.create(
        model="open-model", messages=[{"role": "user", "content": "hi"}], stream=True, timeout=30)
    return client, stream, sentinel


def _text(chunks):
    return "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)


def test_text_updates_stream_before_turn_result_and_usage_follows(tmp_path):
    client, stream, sentinel = _client_and_stream(tmp_path, "text")
    iterator = iter(stream)
    first = next(iterator)
    assert first.choices[0].delta.content == "Bonjour "
    assert first.choices[0].finish_reason is None
    sentinel.write_text("go")
    rest = list(iterator)
    chunks = [first, *rest]
    client.close()
    assert _text(chunks) == "Bonjour monde"
    finishes = [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason]
    assert finishes == ["stop"]
    usage_chunks = [c for c in chunks if c.usage is not None]
    assert len(usage_chunks) == 1
    assert (usage_chunks[0].usage.prompt_tokens, usage_chunks[0].usage.completion_tokens,
            usage_chunks[0].usage.total_tokens) == (11, 4, 15)
    assert usage_chunks[0].choices == []


def test_reasoning_chunks_stream_as_reasoning_content(tmp_path):
    client, stream, sentinel = _client_and_stream(tmp_path, "reasoning")
    iterator = iter(stream)
    first = next(iterator)
    assert first.choices[0].delta.reasoning_content == "penser "
    sentinel.write_text("go")
    chunks = [first, *list(iterator)]
    client.close()
    reasoning = "".join((c.choices[0].delta.reasoning_content or "") for c in chunks if c.choices)
    assert reasoning == "penser encore"
    assert _text(chunks) == "ok"


def test_split_tool_call_block_is_not_streamed_as_content(tmp_path):
    client, stream, sentinel = _client_and_stream(tmp_path, "tool")
    iterator = iter(stream)
    first = next(iterator)
    assert first.choices[0].delta.content == "Avant "
    sentinel.write_text("go")
    chunks = [first, *list(iterator)]
    client.close()
    content = _text(chunks)
    assert content == "Avant  apres"
    assert "<tool_call>" not in content and "</tool_call>" not in content
    finish = [c.choices[0] for c in chunks if c.choices and c.choices[0].finish_reason]
    assert finish[-1].finish_reason == "tool_calls"
    deltas = [tc for c in chunks if c.choices for tc in (c.choices[0].delta.tool_calls or [])]
    assert [(tc.id, tc.function.name, tc.function.arguments) for tc in deltas] == [
        ("c1", "read_file", '{"path":"/tmp/x"}')]
    assert any(c.usage is not None and c.usage.total_tokens == 15 for c in chunks)
