"""#53347 — model.allow_context_below_minimum opt-in below the 64K floor.

Hermes normally refuses a context window under MINIMUM_CONTEXT_LENGTH (64K). A 16 GB
box serving a 32K local model is a legitimate deployment, so an explicit opt-in accepts
a *declared* small window with a warning. A merely detected small window must still
fail: only a value the user wrote down counts as consent.
"""

from unittest.mock import patch

import pytest


def _build_agent(cfg, probed_ctx, base_url="http://localhost:11434/v1"):
    """Construct a real AIAgent with config + probed window mocked (same shape as
    tests/agent/test_ollama_num_ctx.py::_build_agent)."""
    import agent.context_compressor as cc_mod

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("hermes_cli.config.load_config_readonly", return_value=cfg),
        patch("agent.model_metadata.get_model_context_length", return_value=probed_ctx),
        patch.object(cc_mod, "get_model_context_length", return_value=probed_ctx),
    ):
        from run_agent import AIAgent

        return AIAgent(
            model="qwen2.5:7b",
            api_key="ollama",
            base_url=base_url,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )


class TestBelowFloorRefusalByDefault:
    def test_explicit_window_below_floor_still_refused_without_flag(self):
        with pytest.raises(ValueError, match="below the minimum"):
            _build_agent(
                {"agent": {}, "model": {"context_length": 32768}},
                probed_ctx=32768,
            )

    def test_flag_false_is_refused(self):
        with pytest.raises(ValueError, match="below the minimum"):
            _build_agent(
                {"agent": {}, "model": {"context_length": 32768, "allow_context_below_minimum": False}},
                probed_ctx=32768,
            )


class TestExplicitOptIn:
    def test_bool_true_admits_explicit_window_and_warns(self, caplog):
        import logging

        from agent.agent_init_ollama import _BELOW_FLOOR_WARNED

        _BELOW_FLOOR_WARNED.clear()  # module-level dedupe: don't let an earlier test swallow the warning
        caplog.set_level(logging.WARNING)
        agent = _build_agent(
            {"agent": {}, "model": {"context_length": 32768, "allow_context_below_minimum": True}},
            probed_ctx=32768,
        )
        assert agent._allow_context_below_minimum is True
        assert agent.context_compressor.context_length == 32768
        assert "allow_context_below_minimum is on" in caplog.text, caplog.text

    def test_yaml_string_true_is_coerced(self):
        agent = _build_agent(
            {"agent": {}, "model": {"context_length": 32768, "allow_context_below_minimum": "true"}},
            probed_ctx=32768,
        )
        assert agent._allow_context_below_minimum is True

    def test_local_num_ctx_counts_as_an_explicit_window(self):
        agent = _build_agent(
            {"agent": {}, "model": {"ollama_num_ctx": 32768, "allow_context_below_minimum": True}},
            probed_ctx=32768,
        )
        assert agent._allow_context_below_minimum is True

    def test_detected_window_alone_cannot_opt_in(self):
        """No explicit model.context_length / ollama_num_ctx: the flag must not consent
        for a window only the probe reported (a stale probe would silently downgrade)."""
        with pytest.raises(ValueError, match="below the minimum"):
            _build_agent(
                {"agent": {}, "model": {"allow_context_below_minimum": True}},
                probed_ctx=32768,
            )

    def test_hosted_route_detected_window_cannot_opt_in(self):
        with pytest.raises(ValueError, match="below the minimum"):
            _build_agent(
                {"agent": {}, "model": {"allow_context_below_minimum": True}},
                probed_ctx=32768,
                base_url="https://openrouter.ai/api/v1",
            )
