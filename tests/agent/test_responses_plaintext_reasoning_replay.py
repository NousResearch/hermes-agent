"""Plaintext ``reasoning_text`` from a third-party Responses endpoint is replayed to that endpoint only."""

import json
from types import SimpleNamespace

import pytest

from agent.chat_completion_helpers import build_assistant_message
from agent.transports.codex import ResponsesApiTransport

SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
GATEWAY = "https://gateway.example/v1"


def _stored_turn(transport, base_url, model):
    """One tool-calling response from ``base_url``, normalized, stored and reloaded as JSON (``--resume``)."""
    transport.build_kwargs(model, [{"role": "user", "content": "go"}], base_url=base_url)
    response = transport.normalize_response(SimpleNamespace(status="completed", output=[
        SimpleNamespace(type="reasoning", id="rs_0", encrypted_content=None,
                        summary=[SimpleNamespace(type="summary_text", text="short")],
                        content=[SimpleNamespace(type="reasoning_text", text=f"full thought {SECRET}")]),
        SimpleNamespace(type="function_call", id="fc_1", call_id="call_1", name="terminal", arguments="{}",
                        status="completed"),
    ]))
    agent = SimpleNamespace(
        _extract_reasoning=lambda m: m.reasoning, _strip_think_blocks=lambda t: t, verbose_logging=False,
        reasoning_callback=None, stream_delta_callback=None, _stream_callback=None, api_mode="codex_responses",
        _needs_thinking_reasoning_pad=lambda: False,
        _derive_responses_function_call_id=lambda call_id, item_id=None: item_id)
    row = json.loads(json.dumps(build_assistant_message(agent, response, "tool_calls")))
    return [{"role": "user", "content": "go"}, row, {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]


def _wire(transport, history, base_url, model):
    kwargs = transport.build_kwargs(model, history, base_url=base_url)
    return transport.preflight_kwargs(kwargs)["input"]


@pytest.mark.parametrize("minted_by, base_url, model, replayed", [
    (GATEWAY, GATEWAY + "/", "kimi-k3", True),
    (GATEWAY, "https://other.example/v1", "kimi-k3", False),
    (GATEWAY, GATEWAY, "qwen3.5", False),
    (GATEWAY, "https://api.openai.com/v1", "kimi-k3", False),
    # Official routes keep encrypted-only replay even for an open-weight model that returns plaintext.
    *((url, url, "kimi-k3", False) for url in (
        "https://us.api.openai.com/v1", "https://api.x.ai/v1", "https://res.openai.azure.com/openai/v1",
        "https://res.services.ai.azure.com/openai/v1", "https://res.openai.azure.us/openai/v1",
        "https://api.githubcopilot.com")),
])
def test_plaintext_reasoning_replays_only_to_its_issuer(monkeypatch, minted_by, base_url, model, replayed):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    history = _stored_turn(ResponsesApiTransport(), minted_by, "kimi-k3")
    assert SECRET not in json.dumps(history)
    wire = _wire(ResponsesApiTransport(), history, base_url, model)
    assert [i["type"] for i in wire] == ["message", *["reasoning"] * replayed, "function_call", "function_call_output"]
    if replayed:
        (part,) = wire[1]["content"]
        # vLLM < 0.22 answers 400 to a reasoning input item without the id it minted.
        assert wire[1] == {"type": "reasoning", "id": "rs_0", "summary": [], "content": [part]}
        assert part["type"] == "reasoning_text" and part["text"].startswith("full thought")
