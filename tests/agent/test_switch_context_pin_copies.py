"""Repro: subq 4M context must not survive a switch to a smaller Codex window.

Screenshot symptom: footer reads ``gpt-6.2-sol · 512K/4M · 13%`` after switching
away from a 4M subq-savant session — the denominator (and the compression
threshold derived from it) stays at the old route's 4M.

Exercises the three live paths that re-point a running agent at a new route:
in-place ``switch_model``, fallback ``bind_route_entry``, and the TUI
turn-start live-config re-apply.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import ContextCompressor
from agent.route_binding import RouteEntryClient, bind_route_entry
from run_agent import AIAgent

PIN_4M = 4_000_000
CODEX_CTX = 500_000
SUBQ_URL = "https://api.subq.ai/v1"
CODEX_URL = "https://chatgpt.com/backend-api/codex"

CFG = {
    "model": {
        "default": "particle-ai/particle-1:free",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "context_length": PIN_4M,
    },
    "custom_providers": [
        {
            "name": "Api.subq.ai",
            "base_url": SUBQ_URL,
            "model": "subq-savant-latest",
            "models": {
                "subq-savant-latest": {"context_length": PIN_4M},
                "subq-savant-1.4": {"context_length": PIN_4M},
            },
        }
    ],
}


def _resolve_side_effect(*_args, **kwargs):
    """Mirror get_model_context_length step 0: an explicit pin wins outright."""
    pin = kwargs.get("config_context_length")
    return int(pin) if isinstance(pin, int) and pin > 0 else CODEX_CTX


def _make_agent():
    agent = AIAgent.__new__(AIAgent)
    agent.model = "subq-savant-latest"
    agent.provider = "custom:api.subq.ai"
    agent.base_url = SUBQ_URL
    agent.api_key = "sk-subq"
    agent.api_mode = "chat_completions"
    agent.client = MagicMock()
    agent.quiet_mode = True
    agent._config_context_length = PIN_4M
    agent._custom_providers = CFG["custom_providers"]
    agent._primary_runtime = {}
    agent._fallback_chain = [{"provider": "openai-codex", "model": "gpt-6.2-sol"}]
    agent._fallback_index = 0
    agent._create_openai_client = lambda *_a, **_k: MagicMock()
    agent.context_compressor = ContextCompressor(
        model="subq-savant-latest", threshold_percent=0.50, base_url=SUBQ_URL,
        api_key="sk-subq", provider="custom:api.subq.ai", quiet_mode=True,
        config_context_length=PIN_4M, custom_providers=CFG["custom_providers"],
    )
    assert agent.context_compressor.context_length == PIN_4M  # resolved on subq
    return agent


def test_switch_model_to_codex_drops_4m_window():
    agent = _make_agent()
    with (
        patch("hermes_cli.config.load_config", return_value=CFG),
        patch("hermes_cli.config.load_config_readonly", return_value=CFG),
        patch("agent.model_metadata.get_model_context_length", side_effect=_resolve_side_effect),
    ):
        agent.switch_model("gpt-6.2-sol", "openai-codex", api_key="sk-codex", base_url=CODEX_URL)
    assert agent._config_context_length is None
    assert agent.context_compressor._config_context_length is None
    assert agent.context_compressor.context_length == CODEX_CTX


def test_fallback_bind_to_codex_drops_4m_window():
    agent = _make_agent()
    route = RouteEntryClient(
        client=SimpleNamespace(base_url=CODEX_URL), model="gpt-6.2-sol",
        api_mode_explicit=False, api_mode="codex_responses", pool_choice=None,
    )
    agent._anthropic_prompt_cache_policy = lambda **_kw: (False, False)
    agent._ensure_lmstudio_runtime_loaded = lambda *_a, **_k: None
    agent._read_reasoning_echo_from_config = lambda: False
    agent.request_overrides = {}
    with (
        patch("agent.route_binding.resolve_route_entry_client", return_value=route),
        patch("agent.route_verdicts.save_primary_route_verdicts", lambda *a, **k: None),
        patch("agent.route_verdicts.reset_route_verdicts", lambda *a, **k: None),
        patch("agent.client_lifecycle._swap_fallback_clients", lambda *a, **k: None),
        patch("agent.chat_completion_helpers._rebind_fallback_credential_pool", lambda *a, **k: None),
        patch("agent.agent_runtime_helpers.sync_credential_pool_entry_id", lambda *a, **k: None),
        patch("hermes_cli.config.load_config", return_value={"model": {}}),
        patch("agent.model_metadata.get_model_context_length", side_effect=_resolve_side_effect),
    ):
        bound = bind_route_entry(agent, agent._fallback_chain[0], "openai-codex", "gpt-6.2-sol")
    assert bound is not None
    assert agent._config_context_length is None
    assert agent.context_compressor._config_context_length is None
    assert agent.context_compressor.context_length == CODEX_CTX
    # A later forced re-resolution (e.g. TUI live-config drop) must not resurrect 4M.
    agent.context_compressor._resolved_context_length = None
    with patch("agent.context_compressor.get_model_context_length", side_effect=_resolve_side_effect):
        assert agent.context_compressor.context_length == CODEX_CTX


def test_tui_live_config_reapply_keeps_codex_window():
    from tui_gateway.session_compression import _apply_live_compression_config

    agent = _make_agent()
    with (
        patch("hermes_cli.config.load_config", return_value=CFG),
        patch("hermes_cli.config.load_config_readonly", return_value=CFG),
        patch("agent.model_metadata.get_model_context_length", side_effect=_resolve_side_effect),
    ):
        agent.switch_model("gpt-6.2-sol", "openai-codex", api_key="sk-codex", base_url=CODEX_URL)
    with patch("agent.context_compressor.get_model_context_length", side_effect=_resolve_side_effect):
        _apply_live_compression_config(agent, CFG)
        assert agent.context_compressor.context_length == CODEX_CTX


def test_switch_model_to_codex_real_resolver():
    """Unmocked get_model_context_length: the codex window must come from its own route."""
    cfg = {
        "model": {
            "default": "stealth/tinsel-alpha",
            "provider": "nous",
            "base_url": "https://inference-api.nousresearch.com/v1",
            "context_length": PIN_4M,
        },
        "custom_providers": CFG["custom_providers"],
    }
    agent = _make_agent()
    with (
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("hermes_cli.config.load_config_readonly", return_value=cfg),
    ):
        agent.switch_model("gpt-6.2-sol", "openai-codex", api_key="sk-codex", base_url=CODEX_URL)
    assert agent.context_compressor.context_length == 500_000


def test_failed_switch_rollback_restores_compressor_pin_and_window():
    """A switch that fails during compressor re-resolution rolls the agent back — the
    compressor's pin copy and resolved window must roll back with it, not keep the
    destination route's values under the restored model."""
    agent = _make_agent()
    with (
        patch("hermes_cli.config.load_config", return_value=CFG),
        patch("hermes_cli.config.load_config_readonly", return_value=CFG),
        patch(
            "agent.model_metadata.get_model_context_length",
            side_effect=RuntimeError("probe down"),
        ),
        pytest.raises(RuntimeError),
    ):
        agent.switch_model("gpt-6.2-sol", "openai-codex", api_key="sk-codex", base_url=CODEX_URL)
    assert agent.model == "subq-savant-latest"
    assert agent._config_context_length == PIN_4M
    assert agent.context_compressor._config_context_length == PIN_4M
    assert agent.context_compressor.model == "subq-savant-latest"
    assert agent.context_compressor.context_length == PIN_4M


def test_primary_runtime_reinstall_restores_pins():
    """Reinstalling the primary snapshot after a fallback bind restores both pin copies
    the snapshot recorded (the bind cleared them)."""
    from agent.primary_runtime_snapshot import _build_primary_runtime_snapshot
    from agent.route_binding import reinstall_runtime_snapshot

    agent = _make_agent()
    agent.api_mode = "chat_completions"
    agent.requested_provider = agent.provider
    agent._client_kwargs = {}
    agent._use_prompt_caching = False
    agent._use_native_cache_layout = False
    agent.reasoning_config = None
    rt = _build_primary_runtime_snapshot(agent, "chat_completions")
    assert rt["config_context_length"] == PIN_4M
    assert rt["compressor_config_context_length"] == PIN_4M

    # Simulate the fallback bind's cleared state, then reinstall the primary.
    from agent.agent_init import set_config_context_length

    set_config_context_length(agent, None)
    agent.model, agent.provider = "gpt-6.2-sol", "openai-codex"
    agent._rebuild_primary_client = lambda *a, **k: None
    agent._anthropic_prompt_cache_policy = lambda **_kw: (False, False)
    with patch("agent.route_verdicts.reset_route_verdicts", lambda *a, **k: None):
        reinstall_runtime_snapshot(agent, rt)
    assert agent._config_context_length == PIN_4M
    assert agent.context_compressor._config_context_length == PIN_4M
    assert agent.context_compressor.context_length == PIN_4M
