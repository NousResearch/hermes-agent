"""Offline contract only: the archive operation is not a shipped provider."""
import json
from types import SimpleNamespace

import httpx
import pytest

from agent.compaction.turn.provider import PrefixAdapter, ProviderCompaction
from agent.transports.chat_completions import ChatCompletionsTransport


class ArchiveTransport(ChatCompletionsTransport):
    """Synthetic archive API using plain chat messages, no Responses fields."""

    def automatic_compaction(self, agent):
        if agent.base_url.rstrip("/") == "https://archive.invalid/v1":
            return ProviderCompaction(prefix=self.archive)

    def archive(self, agent, system):
        def build(rows, trigger):
            return self.build_kwargs(agent.model, rows)

        def compact(rows, body):
            answer = httpx.post(agent.base_url.rstrip("/") + "/archive", json=body).json()
            rows[-1]["archive"] = answer["archive"]
            return rows

        def discard(rows):
            return [{k: v for k, v in row.items() if k != "archive"} for row in rows]

        return PrefixAdapter(build, compact, lambda rows, body: body["messages"][0]["content"] == "ARCHIVED", discard)

    def build_kwargs(self, model, messages, tools=None, **params):
        for i, row in enumerate(messages):
            if row.get("archive"):
                messages = [{"role": "system", "content": row["archive"]}, *messages[i + 1:]]
                break
        return super().build_kwargs(model, messages, tools, **params)


def test_only_complete_turns_are_candidates():
    from agent.compaction.turn.prefix import _closed_boundaries

    ask = {"role": "user", "content": "inspect"}
    final = {"role": "assistant", "content": "done"}
    steer = {**ask, "display_kind": "steer"}
    calls = {"role": "assistant", "tool_calls": [{"id": "A"}, {"id": "B"}]}
    output = {"role": "tool", "tool_call_id": "A", "content": "ok"}
    assert _closed_boundaries([ask, final, steer, final, ask], 4) == [4]
    assert not _closed_boundaries([ask, calls, output, final, ask], 4)
    assert not _closed_boundaries([ask, calls, output, output, final, ask], 5)
    assert _closed_boundaries([ask, calls, output, {**output, "tool_call_id": "B"}, final, ask], 5) == [5]


@pytest.mark.parametrize("supported,repeat", [(True, False), (False, False), (True, True)])
def test_prefix_only_transport(tmp_path, monkeypatch, supported, repeat):
    from agent import context_compressor
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = AIAgent(model="archive-test", api_mode="chat_completions", provider="custom",
                    base_url="https://archive.invalid/v1", api_key="test-key", quiet_mode=True,
                    skip_context_files=True, skip_memory=True, enabled_toolsets=[])
    agent.context_compressor.context_length = 128000
    if supported:
        agent._transport_cache = {"chat_completions": ArchiveTransport()}
    events = []
    payloads = []

    def send(client, request, **kwargs):
        body = json.loads(request.content)
        payloads.append(body)
        if request.url.path.endswith("/archive"):
            events.append("archive")
            return httpx.Response(200, request=request, json={"archive": "ARCHIVED"})
        if not events or repeat and events == ["overflow", "archive"]:
            events.append("overflow")
            return httpx.Response(400, request=request, json={"error": {
                "type": "invalid_request_error", "code": "context_length_exceeded",
                "message": "maximum context length exceeded"}})
        events.append("answer")
        event = {"id": "test", "model": agent.model, "created": 1, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}]}
        return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"},
                              content="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")

    def summarize(**kwargs):
        events.append("local")
        msg = SimpleNamespace(content="## Completed Actions\nArchived the earlier review. " * 10)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    monkeypatch.setattr(context_compressor, "call_llm", summarize)
    monkeypatch.setattr(httpx.Client, "send", send)
    history = [row for i in range(30) for row in (
        {"role": "user", "content": f"review {i}"},
        {"role": "assistant", "content": f"report {i}" + " abc" * 900},
    )]
    result = agent.run_conversation("NEW_ASK", conversation_history=history)
    expected = ["overflow", "archive" if supported else "local", "answer"]
    if repeat:
        expected[2:2] = ["overflow", "local"]
        assert "ARCHIVED" not in str(payloads[-1])
    assert events == expected, result.get("error")
    assert result["final_response"] == "OK"
    assert "context_management" not in str(payloads) and "compaction_trigger" not in str(payloads)
    assert str(payloads[-1]).count("NEW_ASK") == 1
    if supported:
        assert "NEW_ASK" not in str(payloads[1]) and "report 29" in str(payloads[1])
        assert "ARCHIVED" in str(payloads[2]) and "report 0" not in str(payloads[2])
        if not repeat:
            assert "report 0" in str(result["messages"])
