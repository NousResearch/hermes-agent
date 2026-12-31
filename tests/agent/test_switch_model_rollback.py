"""Regression test for #33175: switch_model() must roll back to the pre-swap
state if the client rebuild raises.

Before the fix, ``agent.model`` and ``agent.provider`` were assigned BEFORE
the client rebuild was attempted, with no try/except to restore them on
failure.  An exception during ``build_anthropic_client`` / OpenAI client
construction left the agent with the new model+provider name but the OLD
client — producing HTTP 400s like "claude-sonnet-4-6 is not supported on
openai-codex" on the next turn.

These tests exercise both branches (openai_chat_completions and
anthropic_messages) and assert that every mutated field returns to its
pre-swap value when the rebuild raises.
"""

import shutil
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent

def _make_agent_openrouter():
    """Agent on openrouter (openai-compatible) with sentinel client + kwargs."""
    agent = AIAgent.__new__(AIAgent)

    agent.provider = "openrouter"
    agent.model = "x-ai/grok-4"
    agent.base_url = "https://openrouter.ai/api/v1"
    agent.api_key = "or-key-original"
    agent.api_mode = "chat_completions"
    agent.client = MagicMock(name="OriginalOpenRouterClient")
    agent._client_kwargs = {
        "api_key": "or-key-original",
        "base_url": "https://openrouter.ai/api/v1",
    }
    agent.context_compressor = None
    agent._anthropic_api_key = ""
    agent._anthropic_base_url = None
    agent._anthropic_client = None
    agent._is_anthropic_oauth = False
    agent._cached_system_prompt = "cached"
    agent._primary_runtime = {}
    agent._fallback_activated = False
    agent._fallback_index = 0
    agent._fallback_chain = []
    agent._fallback_model = None
    agent._config_context_length = None
    agent.runtime_capabilities = {"native_compaction": False}

    return agent

def _make_agent_anthropic():
    """Agent on native anthropic with a sentinel anthropic client."""
    agent = AIAgent.__new__(AIAgent)

    agent.provider = "anthropic"
    agent.model = "claude-sonnet-4-5"
    agent.base_url = "https://api.anthropic.com"
    agent.api_key = "sk-ant-original"
    agent.api_mode = "anthropic_messages"
    agent.client = None
    agent._client_kwargs = {}
    agent.context_compressor = None
    agent._anthropic_api_key = "sk-ant-original"
    agent._anthropic_base_url = "https://api.anthropic.com"
    agent._anthropic_client = MagicMock(name="OriginalAnthropicClient")
    agent._is_anthropic_oauth = False
    agent._cached_system_prompt = "cached"
    agent._primary_runtime = {}
    agent._fallback_activated = False
    agent._fallback_index = 0
    agent._fallback_chain = []
    agent._fallback_model = None
    agent._config_context_length = None
    agent.runtime_capabilities = {"native_compaction": False}

    return agent

def test_openai_client_rebuild_failure_rolls_back_to_original_state():
    """When OpenAI client construction fails, every mutated field must restore."""
    agent = _make_agent_openrouter()

    original_client = agent.client
    original_kwargs = dict(agent._client_kwargs)

    # _create_openai_client raises mid-swap (simulates bad key / network error)
    def boom(*_a, **_kw):
        raise RuntimeError("simulated client build failure")

    agent._create_openai_client = boom

    with patch("hermes_cli.timeouts.get_provider_request_timeout", return_value=None):
        with pytest.raises(RuntimeError, match="simulated client build failure"):
            agent.switch_model(
                new_model="openai/gpt-5",
                new_provider="openai-codex",
                api_key="codex-key-new",
                base_url="https://chatgpt.com/backend-api/codex/responses",
                api_mode="chat_completions",
            )

    # Core invariant: agent state is unchanged from before the call
    assert agent.model == "x-ai/grok-4"
    assert agent.provider == "openrouter"
    assert agent.base_url == "https://openrouter.ai/api/v1"
    assert agent.api_mode == "chat_completions"
    assert agent.api_key == "or-key-original"
    assert agent.client is original_client
    assert agent._client_kwargs == original_kwargs
    assert agent.runtime_capabilities == {"native_compaction": False}

def test_anthropic_client_rebuild_failure_rolls_back_to_original_state():
    """When build_anthropic_client raises, every mutated field must restore."""
    agent = _make_agent_anthropic()

    original_anthropic_client = agent._anthropic_client
    original_anthropic_key = agent._anthropic_api_key
    original_anthropic_base = agent._anthropic_base_url

    with (
        patch(
            "agent.anthropic_adapter.build_anthropic_client",
            side_effect=RuntimeError("simulated anthropic build failure"),
        ),
        patch(
            "agent.anthropic_credentials.resolve_anthropic_token",
            return_value="sk-ant-resolved",
        ),
        patch("agent.anthropic_credentials._is_oauth_token", return_value=False),
        patch("hermes_cli.timeouts.get_provider_request_timeout", return_value=None),
    ):
        with pytest.raises(RuntimeError, match="simulated anthropic build failure"):
            agent.switch_model(
                new_model="claude-opus-4-6",
                new_provider="opencode-zen",
                api_key="zen-key-new",
                base_url="https://opencode.example/v1",
                api_mode="anthropic_messages",
            )

    # Anthropic-specific state restored
    assert agent._anthropic_client is original_anthropic_client
    assert agent._anthropic_api_key == original_anthropic_key
    assert agent._anthropic_base_url == original_anthropic_base

    # Core state also restored
    assert agent.model == "claude-sonnet-4-5"
    assert agent.provider == "anthropic"
    assert agent.base_url == "https://api.anthropic.com"
    assert agent.api_mode == "anthropic_messages"
    assert agent.api_key == "sk-ant-original"

def test_cross_branch_anthropic_to_openai_rebuild_failure_rolls_back():
    """Switching from anthropic_messages to chat_completions: failure must
    restore the anthropic state, not leave the agent half-converted."""
    agent = _make_agent_anthropic()

    original_anthropic_client = agent._anthropic_client

    def boom(*_a, **_kw):
        raise RuntimeError("openai client failed")

    agent._create_openai_client = boom

    with patch("hermes_cli.timeouts.get_provider_request_timeout", return_value=None):
        with pytest.raises(RuntimeError, match="openai client failed"):
            agent.switch_model(
                new_model="x-ai/grok-4",
                new_provider="openrouter",
                api_key="or-key-new",
                base_url="https://openrouter.ai/api/v1",
                api_mode="chat_completions",
            )

    # Anthropic client preserved (not nulled by the openai branch)
    assert agent._anthropic_client is original_anthropic_client
    assert agent.model == "claude-sonnet-4-5"
    assert agent.provider == "anthropic"
    assert agent.api_mode == "anthropic_messages"
    assert agent.base_url == "https://api.anthropic.com"



@pytest.fixture
def external_switch_agent(monkeypatch, tmp_path):
    """Two process providers using distinct executable paths and argv tails."""
    import providers
    from providers.base import ProviderProfile

    suffix = Path(sys.executable).suffix
    old_command = str(tmp_path / f"old-agent{suffix}")
    new_command = sys.executable
    shutil.copy2(sys.executable, old_command)
    server = tmp_path / "fake_destination_agent.py"
    server.write_text(
        """import json, sys
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    result = {}
    if method == "initialize":
        result = {"protocolVersion": 1}
    elif method == "session/new":
        result = {"sessionId": "s1"}
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "new provider"}}}}), flush=True)
        result = {"stopReason": "end_turn"}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
""",
        encoding="utf-8",
    )
    new_args = [str(server)]

    profiles = {
        "test-old-process": ProviderProfile(
            name="test-old-process", auth_type="external_process",
            process_command=old_command, process_args=("old",), use_builtin_acp=True,
        ),
        "test-new-process": ProviderProfile(
            name="test-new-process", auth_type="external_process",
            process_command=new_command, process_args=tuple(new_args), use_builtin_acp=True,
        ),
    }
    get_profile = providers.get_provider_profile
    monkeypatch.setattr(providers, "get_provider_profile", lambda name: profiles.get(name) or get_profile(name))
    monkeypatch.setattr("agent.custom_entry_pool.load_route_pool", lambda *_: None)

    agent = _make_agent_openrouter()
    agent.provider = agent.requested_provider = "test-old-process"
    agent.base_url = "acp://old"
    agent.api_key = "test-old-process"
    agent.acp_command = old_command
    agent.acp_args = ["old"]
    agent._client_kwargs = {
        "api_key": agent.api_key, "base_url": agent.base_url,
        "command": old_command, "args": ["old"],
    }
    return agent, new_command, new_args


def test_process_switch_updates_inherited_child_launch(external_switch_agent):
    from agent.acp_client import ACPClient
    from agent.subagents.config import _resolve_child_runtime

    agent, new_command, new_args = external_switch_agent
    agent.switch_model(
        "new-model", "test-new-process", api_key="test-new-process",
        base_url="acp://new", api_mode="chat_completions", capabilities={},
    )
    child = _resolve_child_runtime(
        agent, {}, agent.api_key, model=None, override_provider=None,
        override_base_url=None, override_api_key=None, override_api_mode=None,
        override_acp_command=None, override_acp_args=None,
    )
    assert child["provider"] == "test-new-process"
    assert (child["acp_command"], child["acp_args"]) == (new_command, new_args)
    assert (agent._client_kwargs["command"], agent._client_kwargs["args"]) == (new_command, new_args)

    # Exercise both actual subprocess transports without a hosted model or credentials.
    parent_completion = agent.client.chat.completions.create(
        model="acp", messages=[{"role": "user", "content": "hello"}], timeout=15,
    )
    assert parent_completion.choices[0].message.content == "new provider"
    client = ACPClient(command=child["acp_command"], args=child["acp_args"], acp_cwd=str(Path(new_args[0]).parent))
    try:
        completion = client.chat.completions.create(
            model="acp", messages=[{"role": "user", "content": "hello"}], timeout=15,
        )
        assert completion.choices[0].message.content == "new provider"
    finally:
        client.close()

    # A model-only switch on this route keeps its actual launch settings.
    agent.switch_model(
        "another-model", "test-new-process", api_key="test-new-process",
        base_url="acp://new", api_mode="chat_completions", capabilities={},
    )
    assert (agent.acp_command, agent.acp_args) == (new_command, new_args)


def test_process_switch_failure_restores_old_launch(external_switch_agent, monkeypatch):
    agent, new_command, new_args = external_switch_agent
    old_command, old_args, old_client = agent.acp_command, agent.acp_args[:], agent.client

    def fail_build(kwargs, **_):
        assert (kwargs["command"], kwargs["args"]) == (new_command, new_args)
        raise RuntimeError("destination client failed")

    monkeypatch.setattr(agent, "_create_openai_client", fail_build)
    with pytest.raises(RuntimeError, match="destination client failed"):
        agent.switch_model(
            "new-model", "test-new-process", api_key="test-new-process",
            base_url="acp://new", api_mode="chat_completions", capabilities={},
        )

    assert agent.provider == "test-old-process"
    assert agent.client is old_client
    assert (agent.acp_command, agent.acp_args) == (old_command, old_args)
    assert (agent._client_kwargs["command"], agent._client_kwargs["args"]) == (old_command, old_args)


def test_switch_from_process_to_http_clears_launch(external_switch_agent, monkeypatch):
    agent, _, _ = external_switch_agent
    monkeypatch.setattr(agent, "_create_openai_client", lambda *_a, **_kw: MagicMock())
    agent.switch_model(
        "http-model", "openrouter", api_key="test-key",
        base_url="https://openrouter.ai/api/v1", api_mode="chat_completions", capabilities={},
    )
    assert agent.acp_command is None
    assert agent.acp_args == []
    assert "command" not in agent._client_kwargs
    assert "args" not in agent._client_kwargs
