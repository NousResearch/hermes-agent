"""Fallback routes must not inherit another route's served context window."""
from types import SimpleNamespace
from unittest.mock import patch

from agent.chat_completion_helpers import _update_fallback_context_compressor
from agent.primary_runtime_snapshot import _build_primary_runtime_snapshot
from agent.agent_runtime_helpers import _apply_primary_runtime_fields


class Compressor:
    def __init__(self):
        self.context_length = 66048
        self.model = "old-model"

    def update_model(self, *, model, context_length, **kwargs):
        self.model = model
        self.context_length = context_length


def _agent(model, base_url, provider):
    return SimpleNamespace(
        model=model, base_url=base_url, provider=provider,
        api_key="test-key", api_mode="chat_completions", quiet_mode=True,
        _ollama_num_ctx=66048, _config_context_length=None,
        _custom_providers=[], context_compressor=Compressor(),
        requested_provider=provider, _client_kwargs={}, _use_prompt_caching=False,
        _use_native_cache_layout=False, reasoning_config={}, request_overrides={},
        _compression_feasibility_checked=False,
    )


def test_hosted_fallback_clears_previous_local_num_ctx():
    agent = _agent("glm-4.6", "https://example.test/v1", "custom")
    with (
        patch("pm.environments._payload_manifest", return_value=None),
        patch("hermes_cli.config.load_config", return_value={"agent": {}, "model": {}}),
        patch("agent.model_metadata.get_model_context_length", return_value=272000),
    ):
        _update_fallback_context_compressor(agent)
    assert agent._ollama_num_ctx is None
    assert agent.context_compressor.context_length == 272000


def test_local_fallback_uses_its_own_served_window():
    agent = _agent("qwen3:32b", "http://localhost:11434/v1", "custom")
    with (
        patch("pm.environments._payload_manifest", return_value=None),
        patch("hermes_cli.config.load_config", return_value={"agent": {}, "model": {}}),
        patch("agent.model_metadata.get_model_context_length", return_value=262144),
        patch("agent.agent_init_ollama.query_ollama_num_ctx", return_value=32768),
    ):
        _update_fallback_context_compressor(agent)
    assert agent._ollama_num_ctx == 32768
    assert agent.context_compressor.context_length == 32768


def test_primary_snapshot_restores_served_window_after_fallback():
    agent = _agent("gemma3:27b", "http://localhost:11434/v1", "custom")
    agent.context_compressor.context_length = 66048
    agent.context_compressor.threshold_tokens = 56140
    rt = _build_primary_runtime_snapshot(agent, agent.api_mode)
    agent._ollama_num_ctx = None
    agent.model = "glm-4.6"
    agent.base_url = "https://example.test/v1"
    agent.context_compressor.context_length = 272000
    _apply_primary_runtime_fields(agent, rt)
    assert agent._ollama_num_ctx == 66048
    assert rt["compressor_context_length"] == 66048
