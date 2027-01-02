"""Anthropic OAuth auxiliary client must strip the ``mcp__`` wire prefix for offered tools (#170495).

On the Anthropic OAuth route, ``build_anthropic_kwargs`` rewrites every offered tool name to
``mcp__<name>``. ``AnthropicTransport.normalize_response`` reverses that prefix by checking
``tool_names`` (the names offered on the request) before consulting Hermes' global tool registry.
``_AnthropicCompletionsAdapter.create`` previously omitted ``tool_names``, so unregistered tools
(such as MCP-server tools passed through ``SamplingHandler`` / ``call_llm(task="mcp", tools=...)``)
came back with the ``mcp__`` prefix still attached.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import agent.anthropic_adapter as adapter_mod
import agent.auxiliary_client as aux


def _fake_response(tool_name: str, tool_input: dict | None = None) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="toolu_1", name=tool_name, input=tool_input or {})
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    return SimpleNamespace(content=[block], stop_reason="tool_use", model="claude-haiku-5-5", usage=usage)


def _stub_create(monkeypatch, response: SimpleNamespace) -> dict:
    seen: dict = {}

    def _fake_create(client, kwargs, **_):
        seen["wire_tools"] = [t.get("name") for t in (kwargs.get("tools") or [])]
        return response

    monkeypatch.setattr(adapter_mod, "create_anthropic_message", _fake_create)
    return seen


def _openai_tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Tool {name}",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}},
        },
    }


def test_oauth_auxiliary_unprefixes_unregistered_offered_tool(monkeypatch):
    """Issue #170495 reproduction: offered unregistered tool ``lookup_order`` round-trips cleanly."""
    seen = _stub_create(monkeypatch, _fake_response("mcp__lookup_order", {"order_id": "A-4711"}))
    adapter = aux._AnthropicCompletionsAdapter(
        object(), "claude-haiku-5-5", is_oauth=True, base_url="https://api.anthropic.com"
    )

    resp = adapter.create(
        model="claude-haiku-5-5",
        messages=[{"role": "user", "content": "Look up A-4711"}],
        tools=[_openai_tool("lookup_order")],
        max_tokens=64,
    )

    assert seen["wire_tools"] == ["mcp__lookup_order"]
    assert [tc.function.name for tc in resp.choices[0].message.tool_calls] == ["lookup_order"]


@pytest.mark.parametrize(
    ("offered_name", "wire_name"),
    [
        ("mcp_server_lookup", "mcp__server_lookup"),
        ("mcp__already_prefixed", "mcp__already_prefixed"),
    ],
)
def test_oauth_auxiliary_preserves_offered_mcp_prefix_variants(monkeypatch, offered_name, wire_name):
    """Offered tools starting with ``mcp_`` or ``mcp__`` resolve back to the exact offered spelling."""
    seen = _stub_create(monkeypatch, _fake_response(wire_name))
    adapter = aux._AnthropicCompletionsAdapter(
        object(), "claude-haiku-5-5", is_oauth=True, base_url="https://api.anthropic.com"
    )

    resp = adapter.create(
        model="claude-haiku-5-5",
        messages=[{"role": "user", "content": "Run tool"}],
        tools=[_openai_tool(offered_name)],
        max_tokens=64,
    )

    assert seen["wire_tools"] == [wire_name]
    assert [tc.function.name for tc in resp.choices[0].message.tool_calls] == [offered_name]


def test_oauth_auxiliary_unprefixes_selected_tool_among_multiple_offered(monkeypatch):
    """When multiple unregistered tools are offered, the called one resolves to its offered name."""
    seen = _stub_create(monkeypatch, _fake_response("mcp__b_tool"))
    adapter = aux._AnthropicCompletionsAdapter(
        object(), "claude-haiku-5-5", is_oauth=True, base_url="https://api.anthropic.com"
    )

    resp = adapter.create(
        model="claude-haiku-5-5",
        messages=[{"role": "user", "content": "Call b_tool"}],
        tools=[_openai_tool("a_tool"), _openai_tool("b_tool")],
        max_tokens=64,
    )

    assert seen["wire_tools"] == ["mcp__a_tool", "mcp__b_tool"]
    assert [tc.function.name for tc in resp.choices[0].message.tool_calls] == ["b_tool"]


def test_non_oauth_auxiliary_leaves_tool_names_untouched(monkeypatch):
    """Non-OAuth routes do not strip ``mcp__`` prefixes."""
    seen = _stub_create(monkeypatch, _fake_response("mcp__lookup_order"))
    adapter = aux._AnthropicCompletionsAdapter(
        object(), "claude-haiku-5-5", is_oauth=False, base_url="https://api.anthropic.com"
    )

    resp = adapter.create(
        model="claude-haiku-5-5",
        messages=[{"role": "user", "content": "Look up"}],
        tools=[_openai_tool("lookup_order")],
        max_tokens=64,
    )

    assert seen["wire_tools"] == ["lookup_order"]
    assert [tc.function.name for tc in resp.choices[0].message.tool_calls] == ["mcp__lookup_order"]
