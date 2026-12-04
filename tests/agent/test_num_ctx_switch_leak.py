"""Switching models must refresh the local served context window."""
import pytest
from unittest.mock import patch
from agent.agent_runtime_helpers import _snapshot_switch_state, _update_switch_compressor


def _make_agent(cfg, base_url="http://localhost:11434/v1", probed=262144):
    with (
        patch("pm.environments._payload_manifest", return_value=None),
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("hermes_cli.config.load_config_readonly", return_value=cfg),
        patch("agent.model_metadata.get_model_context_length", return_value=probed),
    ):
        from run_agent import AIAgent
        return AIAgent(
            model="gemma3:27b", api_key="ollama", base_url=base_url,
            quiet_mode=True, skip_context_files=True, skip_memory=True,
        )


def test_local_to_hosted_switch_clears_stale_num_ctx():
    agent = _make_agent({"agent": {}, "model": {"ollama_num_ctx": 66048}})
    assert agent._ollama_num_ctx == 66048
    agent.model = "glm-4.6"
    agent.provider = "custom"
    agent.base_url = "https://api.example.test/v1"
    with patch("agent.model_metadata.get_model_context_length", return_value=272000):
        _update_switch_compressor(agent, None, 272000, _snapshot_switch_state(agent))
    assert agent._ollama_num_ctx is None
    assert agent.context_compressor.context_length == 272000


def test_local_to_local_switch_reprobes_new_model():
    agent = _make_agent({"agent": {}, "model": {"ollama_num_ctx": 66048}})
    assert agent._ollama_num_ctx == 66048
    agent.model = "qwen3:32b"
    with (
        patch("agent.model_metadata.get_model_context_length", return_value=262144),
        patch("agent.agent_init_ollama.query_ollama_num_ctx", return_value=32768),
    ):
        _update_switch_compressor(agent, None, 262144, _snapshot_switch_state(agent))
    assert agent._ollama_num_ctx == 32768
    assert agent.context_compressor.context_length == 32768


def test_hosted_to_configured_local_restores_explicit_num_ctx():
    cfg = {"agent": {}, "model": {"default": "gemma3:27b", "ollama_num_ctx": 66048}}
    agent = _make_agent(cfg)
    assert agent._ollama_num_ctx == 66048
    agent.model = "glm-4.6"
    agent.provider = "custom"
    agent.base_url = "https://api.example.test/v1"
    with patch("agent.model_metadata.get_model_context_length", return_value=272000):
        _update_switch_compressor(agent, None, 272000, _snapshot_switch_state(agent))
    assert agent._ollama_num_ctx is None
    agent.model = "gemma3:27b"
    agent.base_url = "http://localhost:11434/v1"
    with (
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("agent.model_metadata.get_model_context_length", return_value=262144),
        patch("agent.agent_init_ollama.query_ollama_num_ctx", return_value=32768),
    ):
        _update_switch_compressor(agent, None, 262144, _snapshot_switch_state(agent))
    assert agent._ollama_num_ctx == 66048
    assert agent.context_compressor.context_length == 66048


def test_other_local_model_cannot_inherit_configured_default_num_ctx():
    cfg = {"agent": {}, "model": {"default": "gemma3:27b", "ollama_num_ctx": 66048}}
    agent = _make_agent(cfg)
    agent.model = "qwen3:32b"
    with (
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("agent.model_metadata.get_model_context_length", return_value=262144),
        patch("agent.agent_init_ollama.query_ollama_num_ctx", return_value=32768),
    ):
        _update_switch_compressor(agent, None, 262144, _snapshot_switch_state(agent))
    assert agent._ollama_num_ctx == 32768
    assert agent.context_compressor.context_length == 32768


def test_failed_probe_rolls_back_switch_and_compressor():
    cfg = {"agent": {}, "model": {"default": "gemma3:27b", "ollama_num_ctx": 66048}}
    agent = _make_agent(cfg)
    before = _snapshot_switch_state(agent)
    old_length = agent.context_compressor.context_length
    agent.model = "qwen3:32b"
    with (
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("agent.model_metadata.get_model_context_length", return_value=262144),
        patch("agent.agent_init_ollama._configure_ollama_num_ctx", side_effect=RuntimeError("probe failed")),
        pytest.raises(RuntimeError, match="probe failed"),
    ):
        _update_switch_compressor(agent, None, 262144, before)
    assert agent.model == "gemma3:27b"
    assert agent._ollama_num_ctx == 66048
    assert agent.context_compressor.context_length == old_length
