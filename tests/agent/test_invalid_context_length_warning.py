"""Tests that invalid context_length values in config produce visible warnings."""

import logging
from unittest.mock import patch

def _build_agent(model_cfg, custom_providers=None, model=None):
    """Build an AIAgent with the given model config."""
    cfg = {"model": model_cfg}
    if custom_providers is not None:
        cfg["custom_providers"] = custom_providers

    base_url = model_cfg.get("base_url", "")

    with (
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("hermes_cli.config.load_config_readonly", return_value=cfg),
        patch("agent.model_metadata.get_model_context_length", return_value=128_000),
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        from run_agent import AIAgent

        agent = AIAgent(
            model=model or model_cfg.get("default") or "anthropic/claude-opus-4.6",
            api_key="test-key-1234567890",
            base_url=base_url,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    return agent

def _invalid_warnings(caplog):
    return [r.getMessage() for r in caplog.records
            if r.name == "run_agent" and r.levelno == logging.WARNING and "Invalid" in r.getMessage()]


def test_valid_integer_context_length_no_warning(caplog):
    """Plain integer context_length should work silently."""
    with caplog.at_level(logging.WARNING, logger="run_agent"):
        agent = _build_agent({"default": "gpt5.4", "provider": "custom",
                              "base_url": "http://localhost:4000/v1",
                              "context_length": 256000})
    assert agent._config_context_length == 256000
    assert _invalid_warnings(caplog) == []

def test_string_k_suffix_context_length_warns(caplog):
    """context_length: '256K' should warn the user clearly."""
    with caplog.at_level(logging.WARNING, logger="run_agent"):
        agent = _build_agent({"default": "gpt5.4", "provider": "custom",
                              "base_url": "http://localhost:4000/v1",
                              "context_length": "256K"})
    assert agent._config_context_length is None
    assert len([m for m in _invalid_warnings(caplog) if "256K" in m]) == 1
