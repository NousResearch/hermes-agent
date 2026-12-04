"""MiniMax-M4 / M3.1-Flash thinking on MiniMax's Anthropic-compatible endpoint.

These families take the adaptive contract: thinking is mandatory — an explicit
``thinking.type="disabled"`` or ``output_config.effort="none"`` answers HTTP 400
"requires adaptive thinking" — and depth is tuned ONLY by
``output_config.effort``. Pairing an effort with the legacy
``thinking.type="enabled"`` + ``budget_tokens`` block returns HTTP 200 with no
thinking block at all, so the effort has to be emitted alone.

M3 and M2.x keep the legacy manual-thinking path (M3 ignores
``output_config.effort``).
"""

from __future__ import annotations

import pytest

from agent.anthropic_adapter import build_anthropic_kwargs

MESSAGES = [{"role": "user", "content": "hello"}]
MINIMAX_BASE_URL = "https://api.minimax.io/anthropic"

EFFORT_ONLY_MODELS = ["MiniMax-M4", "minimax-m4", "MiniMax-M3.1-Flash", "minimax-m3.1"]
LEGACY_MINIMAX_MODELS = ["MiniMax-M3", "minimax-m3", "MiniMax-M2.7", "minimax-m2.7"]


def _kwargs(model: str, reasoning_config: dict | None, base_url: str | None = MINIMAX_BASE_URL):
    return build_anthropic_kwargs(
        model=model,
        messages=MESSAGES,
        tools=None,
        max_tokens=4096,
        reasoning_config=reasoning_config,
        base_url=base_url,
    )


class TestEffortOnlyFamilies:
    """M4 / M3.1-Flash: ``output_config.effort`` alone, never a ``thinking`` block."""

    @pytest.mark.parametrize("model", EFFORT_ONLY_MODELS)
    def test_effort_is_emitted_alone(self, model: str) -> None:
        kwargs = _kwargs(model, {"enabled": True, "effort": "high"})
        assert kwargs["output_config"] == {"effort": "high"}
        assert "thinking" not in kwargs
        # Manual-budget side effects: temperature would be rejected and the
        # inflated max_tokens is meaningless without a budget.
        assert "temperature" not in kwargs
        assert kwargs["max_tokens"] == 4096

    @pytest.mark.parametrize("model", EFFORT_ONLY_MODELS)
    @pytest.mark.parametrize(
        "reasoning_config",
        [{"enabled": False}, {"enabled": False, "effort": "high"}, {"effort": "none"}],
    )
    def test_disable_degrades_to_low_instead_of_a_dead_turn(
        self, model: str, reasoning_config: dict
    ) -> None:
        """Both a disable and ``effort="none"`` answer HTTP 400 upstream."""
        kwargs = _kwargs(model, reasoning_config)
        assert kwargs["output_config"] == {"effort": "low"}
        assert "thinking" not in kwargs

    @pytest.mark.parametrize(
        "effort,expected",
        [
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "max"),
            ("ultra", "max"),
            ("minimal", "low"),
        ],
    )
    def test_effort_dial_passes_through(self, effort: str, expected: str) -> None:
        assert _kwargs("MiniMax-M4", {"effort": effort})["output_config"] == {"effort": expected}

    @pytest.mark.parametrize("effort", ["off", "bogus", None])
    def test_unusable_effort_falls_back_to_medium(self, effort) -> None:
        assert _kwargs("MiniMax-M4", {"effort": effort})["output_config"] == {"effort": "medium"}

    def test_no_reasoning_config_sends_no_thinking(self) -> None:
        kwargs = _kwargs("MiniMax-M4", None)
        assert "thinking" not in kwargs
        assert "output_config" not in kwargs


class TestLegacyMiniMaxFamiliesAreUnchanged:
    """M3 / M2.x stay on the manual-thinking path."""

    @pytest.mark.parametrize("model", LEGACY_MINIMAX_MODELS)
    def test_manual_thinking_is_still_sent(self, model: str) -> None:
        kwargs = _kwargs(model, {"enabled": True, "effort": "medium"})
        assert kwargs["thinking"]["type"] == "enabled"
        assert kwargs["thinking"]["budget_tokens"] > 0
        assert "output_config" not in kwargs

    @pytest.mark.parametrize("model", LEGACY_MINIMAX_MODELS)
    def test_disable_path_is_untouched(self, model: str) -> None:
        """Non-Claude families never got an explicit disable; keep it that way."""
        assert "thinking" not in _kwargs(model, {"enabled": False})


class TestOtherFamiliesAreUntouched:
    def test_claude_adaptive_still_sends_adaptive_plus_effort(self) -> None:
        kwargs = _kwargs("claude-opus-5-5", {"effort": "high"}, base_url=None)
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert kwargs["output_config"] == {"effort": "high"}

    def test_legacy_claude_still_sends_budget_tokens(self) -> None:
        kwargs = _kwargs("claude-3-5-sonnet", {"effort": "medium"}, base_url=None)
        assert kwargs["thinking"]["type"] == "enabled"
        assert kwargs["thinking"]["budget_tokens"] > 0

    def test_haiku_still_gets_nothing(self) -> None:
        assert "thinking" not in _kwargs("claude-haiku-4-5", {"effort": "high"}, base_url=None)
