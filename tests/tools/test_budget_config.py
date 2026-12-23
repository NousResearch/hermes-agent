"""Unit tests for tools/results.py.

Covers default values, resolve_threshold() priority chain
(pinned > tool_overrides > registry > default), immutability,
and the PINNED_THRESHOLDS escape-hatch for read_file.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.model_metadata import CHARS_PER_TOKEN
from agent.tool_executor import _budget_for_agent
from tools.results import (
    DEFAULT_BUDGET,
    DEFAULT_RESULT_SIZE_CHARS,
    PINNED_THRESHOLDS,
    BudgetConfig,
    budget_for_context_window,
    enforce_turn_budget,
)


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# BudgetConfig defaults
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Immutability (frozen=True)
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Custom construction
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# resolve_threshold() priority chain
# ---------------------------------------------------------------------------


class TestResolveThreshold:
    """Priority: pinned > tool_overrides > registry > default."""

    def test_pinned_wins_over_override(self):
        """Even if tool_overrides contains read_file, pinned value wins."""
        cfg = BudgetConfig(tool_overrides={"read_file": 1})
        result = cfg.resolve_threshold("read_file")
        assert result == float("inf")

    def test_tool_override_wins_over_default(self):
        """tool_overrides should be returned before falling back to registry."""
        cfg = BudgetConfig(tool_overrides={"my_tool": 42})
        result = cfg.resolve_threshold("my_tool")
        assert result == 42


    @patch("tools.results.registry")
    def test_registry_value_capped_at_default(self, mock_registry):
        """A scaled-down budget caps an oversized registry value (#23767).

        web/terminal/x_search register max_result_size_chars=100_000; a small
        model's scaled budget must not be re-inflated by that.
        """
        mock_registry.get_max_result_size.return_value = 100_000
        cfg = BudgetConfig(default_result_size=30_000)
        assert cfg.resolve_threshold("web_search") == 30_000


    @patch("tools.results.registry")
    def test_default_budget_unchanged_for_100k_tool(self, mock_registry):
        """Default budget keeps 100K registry tools at 100K (no behavior change)."""
        mock_registry.get_max_result_size.return_value = 100_000
        cfg = BudgetConfig()  # default_result_size == 100_000
        assert cfg.resolve_threshold("web_search") == 100_000


# ---------------------------------------------------------------------------
# budget_for_context_window() — context-aware scaling (#23767)
# ---------------------------------------------------------------------------


class TestBudgetForContextWindow:
    """Scaling the tool-output budget to the active model's context window."""

    def test_none_returns_default(self):
        assert budget_for_context_window(None) is DEFAULT_BUDGET

    def test_zero_or_negative_returns_default(self):
        assert budget_for_context_window(0) is DEFAULT_BUDGET
        assert budget_for_context_window(-5) is DEFAULT_BUDGET


    def test_scaled_budget_constrains_oversized_result(self):
        """A 279K-char result against a 65K model exceeds the scaled per-result
        threshold, so it will be persisted/truncated rather than sent whole."""
        cfg = budget_for_context_window(65_536)
        huge_len = 279_549
        threshold = cfg.resolve_threshold("mcp_firecrawl_firecrawl_search")
        assert threshold < huge_len
        assert cfg.default_result_size < huge_len

    @pytest.mark.parametrize("window, used", [(200_000, 156_000), (128_000, 90_000), (64_000, 40_000), (1_000_000, 780_000)])
    def test_full_round_fits_a_filled_context(self, window, used):
        """Even at 1.5x the estimator's tokens per char, a full round leaves 15% of the window free."""
        cfg = budget_for_context_window(window, used)
        assert used + cfg.turn_budget / CHARS_PER_TOKEN * 1.5 <= window * 0.85
        assert cfg.default_result_size <= cfg.turn_budget

    @pytest.mark.parametrize("window, used", [(200_000, 0), (200_000, -1), (200_000, 60_000), (1_000_000, 700_000)])
    def test_unknown_usage_or_ample_room_keeps_the_window_budget(self, window, used):
        assert budget_for_context_window(window, used) == budget_for_context_window(window)

    def test_overfull_context_keeps_a_usable_result(self):
        cfg = budget_for_context_window(200_000, 199_000)
        assert cfg.default_result_size > cfg.preview_size
        assert cfg.turn_budget >= cfg.default_result_size


def _agent_with_usage(prompt, completion=0, window=200_000):
    engine = SimpleNamespace(context_length=window, last_prompt_tokens=prompt, last_completion_tokens=completion)
    return SimpleNamespace(context_compressor=engine)


def test_executor_budget_counts_the_last_prompt_and_reply():
    assert _budget_for_agent(_agent_with_usage(150_000, 6_000)) == budget_for_context_window(200_000, 156_000)
    # -1 is the just-compacted sentinel: the reply count beside it belongs to the old transcript.
    assert _budget_for_agent(_agent_with_usage(-1, 6_000)) == budget_for_context_window(200_000)
    assert _budget_for_agent(SimpleNamespace(context_compressor=SimpleNamespace(context_length=200_000))) == budget_for_context_window(200_000)


def test_nearly_full_chat_spills_a_round_that_an_empty_one_keeps(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def round_size(prompt):
        batch = [{"role": "tool", "name": "terminal", "tool_call_id": f"c{i}", "content": "x" * 45_000} for i in range(4)]
        enforce_turn_budget(batch, config=_budget_for_agent(_agent_with_usage(prompt)))
        return sum(len(row["content"]) for row in batch)

    assert round_size(20_000) == 180_000
    assert 156_000 + round_size(156_000) / CHARS_PER_TOKEN * 1.5 <= 170_000


# ---------------------------------------------------------------------------
# MCP-prefix threshold (mcp_result_size)
# ---------------------------------------------------------------------------


class TestMcpPrefixThreshold:
    """mcp_* tools get the tighter 50K default, config-overridable."""

    def test_default_mcp_threshold_is_tighter_than_generic(self):
        from tools.results import DEFAULT_MCP_RESULT_SIZE_CHARS
        assert DEFAULT_MCP_RESULT_SIZE_CHARS < DEFAULT_RESULT_SIZE_CHARS
        assert DEFAULT_BUDGET.resolve_threshold("mcp_composio_search_tools") == DEFAULT_MCP_RESULT_SIZE_CHARS

    def test_non_mcp_tools_keep_generic_default(self):
        assert DEFAULT_BUDGET.resolve_threshold("some_random_tool") == DEFAULT_RESULT_SIZE_CHARS

    def test_pinned_wins_over_mcp_prefix(self):
        with patch.dict(PINNED_THRESHOLDS, {"mcp_pinned_tool": float("inf")}):
            assert DEFAULT_BUDGET.resolve_threshold("mcp_pinned_tool") == float("inf")

    def test_tool_override_wins_over_mcp_prefix(self):
        cfg = BudgetConfig(tool_overrides={"mcp_special": 75_000})
        assert cfg.resolve_threshold("mcp_special") == 75_000

    def test_mcp_threshold_capped_by_scaled_default(self):
        """On a small model the scaled default_result_size caps the MCP value."""
        cfg = BudgetConfig(default_result_size=20_000, mcp_result_size=50_000)
        assert cfg.resolve_threshold("mcp_anything") == 20_000


    def test_config_override_via_hermes_home(self, tmp_path, monkeypatch):
        (tmp_path / "config.yaml").write_text(
            "tool_budget:\n  mcp_result_size_chars: 30000\n"
        )
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        cfg = budget_for_context_window(None)
        assert cfg.resolve_threshold("mcp_composio_multi_execute") == 30_000
        # Generic tools are untouched by the MCP knob.
        assert cfg.default_result_size == DEFAULT_RESULT_SIZE_CHARS

    def test_config_override_survives_window_scaling(self, tmp_path, monkeypatch):
        (tmp_path / "config.yaml").write_text(
            "tool_budget:\n  mcp_result_size_chars: 30000\n"
        )
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        cfg = budget_for_context_window(200_000)
        assert cfg.mcp_result_size == 30_000

    def test_malformed_config_falls_back_to_default(self, tmp_path, monkeypatch):
        (tmp_path / "config.yaml").write_text("tool_budget: not-a-mapping\n")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from tools.results import DEFAULT_MCP_RESULT_SIZE_CHARS
        cfg = budget_for_context_window(None)
        assert cfg.resolve_threshold("mcp_x_y") == DEFAULT_MCP_RESULT_SIZE_CHARS

    def test_scaled_small_window_caps_mcp_threshold(self, tmp_path, monkeypatch):
        """A tiny model's scaled default_result_size caps even the MCP value."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))  # no config.yaml
        cfg = budget_for_context_window(16_384)  # scaled default < 50K
        assert cfg.default_result_size < 50_000
        assert cfg.resolve_threshold("mcp_tool") == cfg.default_result_size
