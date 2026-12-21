"""A prewarmed agent serves the next turn only while what it was built from is unchanged."""
from __future__ import annotations

from types import SimpleNamespace

from gateway.session_prewarm import _key, prewarmed, take_prewarmed
from hermes_constants import get_hermes_home
from tools.registry import registry

CONFIG = {"model": {"default": "anthropic/claude-opus-5.5"}, "toolsets": ["all"]}


def _prewarmed_agent():
    agent = SimpleNamespace(client=None, base_url="", _build_system_prompt=lambda _message: "prompt")
    assert prewarmed(agent, False, _key(CONFIG)) == {"prewarmed": True}
    return agent


def _turn(config=CONFIG):
    return SimpleNamespace(user_config=dict(config))


def test_prewarmed_agent_is_taken_only_while_its_inputs_are_unchanged(monkeypatch):
    config_file = get_hermes_home() / "config.yaml"
    config_file.write_text("memory:\n  memory_char_limit: 2200\n")
    turn = SimpleNamespace()
    assert take_prewarmed(turn, _prewarmed_agent(), _turn()) is True
    assert turn._agent_origin == "prewarmed"
    # The turn's config differs (model, toolsets, plugins, MCP servers, memory)...
    assert take_prewarmed(SimpleNamespace(), _prewarmed_agent(), _turn({**CONFIG, "toolsets": ["web"]})) is False
    # ...or config.yaml was edited on disk, which the build also reads directly...
    agent = _prewarmed_agent()
    config_file.write_text("memory:\n  memory_char_limit: 2300\n")
    assert take_prewarmed(SimpleNamespace(), agent, _turn()) is False
    # ...or a tool registered meanwhile (an MCP server connecting, a plugin loading).
    agent = _prewarmed_agent()
    monkeypatch.setattr(registry, "_generation", registry._generation + 1)
    assert take_prewarmed(SimpleNamespace(), agent, _turn()) is False
    # An agent a turn already ran keeps main's reuse rules.
    assert take_prewarmed(SimpleNamespace(), SimpleNamespace(), _turn()) is True
