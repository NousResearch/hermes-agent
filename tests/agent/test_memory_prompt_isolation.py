"""Prompt isolation for #51797 must not break the #65429 memory-tool store.

Real agent initialization, memory handler and prompt cache boundary run offline;
the model client is a stub (no inference).
"""
import json
from types import SimpleNamespace

import pytest

from agent.system_prompt import invalidate_system_prompt
from run_agent import AIAgent
from tests.agent.test_skip_memory_store import _FakeOpenAI
from tools.memory_tool import memory_tool


def _prepare_turn(agent, text):
    from agent import conversation_loop as loop
    from agent.turn_context import build_turn_context
    return build_turn_context(
        agent, text, None, None, None, None, None,
        restore_or_build_system_prompt=loop._restore_or_build_system_prompt,
        install_safe_stdio=loop._install_safe_stdio,
        sanitize_surrogates=loop._sanitize_surrogates,
        summarize_user_message_for_log=loop._summarize_user_message_for_log,
        set_session_context=loop.set_session_context,
        set_current_write_origin=loop.set_current_write_origin,
    )


def _prepare_prompt(agent, text):
    return _prepare_turn(agent, text).active_system_prompt


@pytest.mark.parametrize("isolated", [False, True])
def test_memory_prompt_gate_preserves_store_and_cache(monkeypatch, tmp_path, isolated):
    home = tmp_path / "home"
    memories = home / "memories"
    memories.mkdir(parents=True)
    (memories / "MEMORY.md").write_text("memory-gate-sentinel\n", encoding="utf-8")
    (memories / "USER.md").write_text("user-gate-sentinel\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kw: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", _FakeOpenAI)
    agent = AIAgent(api_key="test-key", base_url="http://test", provider="openrouter",
                    api_mode="chat_completions", max_iterations=1, quiet_mode=True,
                    skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
                    skip_memory_prompt=isolated)
    try:
        assert agent._memory_store is not None
        assert agent._memory_manager is None
        first = _prepare_prompt(agent, "first probe")
        assert ("memory-gate-sentinel" in first) is not isolated
        assert ("user-gate-sentinel" in first) is not isolated
        result = json.loads(memory_tool(action="add", target="memory",
                                       content="persisted-tool-sentinel", store=agent._memory_store))
        assert result["success"] is True
        assert "persisted-tool-sentinel" in (memories / "MEMORY.md").read_text(encoding="utf-8")
        assert _prepare_prompt(agent, "second probe") == first
        invalidate_system_prompt(agent)  # sanctioned compression boundary
        rebuilt = _prepare_prompt(agent, "boundary probe")
        for sentinel in ("memory-gate-sentinel", "user-gate-sentinel", "persisted-tool-sentinel"):
            assert (sentinel in rebuilt) is not isolated
        from agent.compaction.ui.display import compute_session_context_breakdown
        shown = {row["id"]: row["tokens"] for row in compute_session_context_breakdown(agent)["categories"]}
        assert bool(shown.get("memory")) is not isolated
    finally:
        agent.close()


@pytest.mark.parametrize("isolated", [False, True])
def test_review_fork_preserves_memory_prompt_gate(isolated):
    from unittest.mock import patch
    from agent.background_review import build_cache_parity_fork
    from tests.agent.test_background_review_cache_parity import _make_agent_stub, _make_recorder_class

    parent = _make_agent_stub(AIAgent)
    parent.skip_memory_prompt = isolated
    with patch("run_agent.AIAgent", _make_recorder_class()):
        fork, _, _ = build_cache_parity_fork(parent, max_iterations=1)
        assert fork.skip_memory_prompt is isolated
        assert fork._cached_system_prompt == parent._cached_system_prompt


@pytest.mark.parametrize("isolated", [False, True])
def test_memory_prompt_gate_leaves_provider_tools_available(monkeypatch, tmp_path, isolated):
    from agent.memory_manager_tools import inject_memory_provider_tools
    from agent.system_prompt import _memory_parts

    manager = SimpleNamespace(
        build_system_prompt=lambda: "EXTERNAL_MEMORY_SENTINEL",
        get_all_tool_schemas=lambda: [{"name": "provider_recall", "parameters": {"type": "object"}}],
    )
    agent = SimpleNamespace(skip_memory_prompt=isolated, _memory_store=None,
                            _memory_manager=manager, tools=[], valid_tool_names=set(),
                            enabled_toolsets=["memory"], disabled_toolsets=None)
    assert inject_memory_provider_tools(agent) == 1
    assert "provider_recall" in agent.valid_tool_names
    assert ("EXTERNAL_MEMORY_SENTINEL" in " ".join(_memory_parts(agent))) is not isolated


@pytest.mark.parametrize("hidden,enabled,disabled,has_store", [
    (True, ["hermes-cli"], None, True),
    (True, None, None, True),
    (True, ["hermes-cli"], ["memory"], False),
    (True, ["file"], None, False),
    (False, ["hermes-cli"], None, False),  # skip_memory alone: as before, only a toolset named `memory` counts
])
def test_hidden_prompt_keeps_the_store_of_an_offered_memory_tool(monkeypatch, tmp_path, hidden, enabled, disabled, has_store):
    """A bundle offers the memory tool without naming its toolset: the tool must be able to save."""
    (tmp_path / "memories").mkdir()
    (tmp_path / "memories" / "MEMORY.md").write_text("bundle-sentinel\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", _FakeOpenAI)
    agent = AIAgent(api_key="test-key", base_url="http://test", provider="openrouter", api_mode="chat_completions",
                    max_iterations=1, quiet_mode=True, skip_context_files=True, skip_memory=True,
                    skip_memory_prompt=hidden, enabled_toolsets=enabled, disabled_toolsets=disabled)
    try:
        assert ("memory" in agent.valid_tool_names) is (enabled != ["file"] and not disabled)
        assert (agent._memory_store is not None) is has_store
        assert agent._memory_manager is None
        assert "bundle-sentinel" not in _prepare_prompt(agent, "probe")
        if has_store:
            assert json.loads(memory_tool(action="add", target="memory", content="saved-from-bundle",
                                          store=agent._memory_store))["success"] is True
            assert "saved-from-bundle" in (tmp_path / "memories" / "MEMORY.md").read_text(encoding="utf-8")
    finally:
        agent.close()


def _bundle_agent(monkeypatch, home, config, **kwargs):
    (home / "memories").mkdir()
    (home / "memories" / "MEMORY.md").write_text("bundle-sentinel\n", encoding="utf-8")
    (home / "config.yaml").write_text(config, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", _FakeOpenAI)
    return AIAgent(api_key="test-key", base_url="http://test", provider="openrouter", api_mode="chat_completions",
                   max_iterations=1, quiet_mode=True, skip_context_files=True, **kwargs)


@pytest.mark.parametrize("enabled,disabled,saves", [
    (["hermes-cli"], None, True),
    (None, None, True),
    (["hermes-cli"], ["memory"], False),
])
def test_hidden_prompt_keeps_the_store_of_a_deferred_memory_tool(monkeypatch, tmp_path, enabled, disabled, saves):
    """A memory tool the model reaches through ``tool_call`` saves like one it is offered directly."""
    agent = _bundle_agent(monkeypatch, tmp_path, "tools:\n  tool_search:\n    enabled: 'on'\n    defer: [memory, todo_list]\n",
                          skip_memory=True, skip_memory_prompt=True, enabled_toolsets=enabled, disabled_toolsets=disabled)
    try:
        assert "memory" not in agent.valid_tool_names and "tool_call" in agent.valid_tool_names
        assert (agent._memory_store is not None) is saves
        assert "bundle-sentinel" not in _prepare_prompt(agent, "probe")
        call = SimpleNamespace(id="call-1", type="function", function=SimpleNamespace(
            name="tool_call", arguments=json.dumps({"name": "memory", "arguments": {
                "target": "memory", "operations": [{"action": "add", "content": "saved-through-the-bridge"}]}})))
        agent._execute_tool_calls(SimpleNamespace(content="", tool_calls=[call]), [], "task-1")
        assert ("saved-through-the-bridge" in (tmp_path / "memories" / "MEMORY.md").read_text(encoding="utf-8")) is saves
    finally:
        agent.close()


@pytest.mark.parametrize("hidden,enabled,due", [
    (True, ["hermes-cli"], False),
    (True, None, False),
    (True, ["memory"], True),  # named by the user: reviewed before the prompt setting existed, and still is
    (False, ["hermes-cli"], True),
])
def test_a_store_kept_for_an_offered_tool_starts_no_automatic_review(monkeypatch, tmp_path, hidden, enabled, due):
    agent = _bundle_agent(monkeypatch, tmp_path, "memory:\n  nudge_interval: 1\n",
                          skip_memory=hidden, skip_memory_prompt=hidden, enabled_toolsets=enabled)
    try:
        assert agent._memory_store is not None
        assert _prepare_turn(agent, "probe").should_review_memory is due
    finally:
        agent.close()
