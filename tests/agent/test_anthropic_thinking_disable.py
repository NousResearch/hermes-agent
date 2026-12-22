"""'Thinking off' on the native Anthropic Messages wire.

Adaptive Claude models (4.6+) think by DEFAULT.  Omitting the ``thinking``
parameter is therefore NOT a disable — it leaves the upstream default in
place and the model keeps thinking, which is exactly what a user who turned
thinking off is trying to stop paying for.  The disable has to be sent:

    thinking: {"type": "disabled"}

Reasoning-mandatory families (claude-fable, claude-mythos, claude-opus-5-5)
reject that with an HTTP 400, so they keep the omission — a
silently-ignored disable is a much better failure than a dead turn.

Legacy manual-thinking Claude (<= 4.5) needs no disable at all: thinking is
opt-in there via ``budget_tokens``, so sending nothing already means off.

Sibling contract on the chat_completions wire: hermes-agent#90412.
"""

from __future__ import annotations

import pytest

from agent.anthropic_adapter import build_anthropic_kwargs

MESSAGES = [{"role": "user", "content": "hello"}]

# Portal ids and their bare Anthropic equivalents: the disable verdict is a
# property of the model family, not of which route serves it.
ADAPTIVE_DISABLEABLE = [
    "anthropic/claude-opus-5",
    "claude-opus-4-6",
]


def _kwargs(model: str, reasoning_config: dict | None, **extra):
    return build_anthropic_kwargs(
        model=model,
        messages=MESSAGES,
        tools=None,
        max_tokens=4096,
        reasoning_config=reasoning_config,
        **extra,
    )


class TestThinkingOffIsSentExplicitly:
    @pytest.mark.parametrize("model", ADAPTIVE_DISABLEABLE)
    def test_adaptive_models_receive_an_explicit_disable(self, model: str) -> None:
        """The whole point: omission would leave thinking ON for these."""
        kwargs = _kwargs(model, {"enabled": False})
        assert kwargs["thinking"] == {"type": "disabled"}

    @pytest.mark.parametrize("model", ADAPTIVE_DISABLEABLE)
    def test_disable_carries_no_effort_dial(self, model: str) -> None:
        """``output_config.effort`` describes how hard to think — meaningless
        alongside a disable, and it is what the enable path sets."""
        kwargs = _kwargs(model, {"enabled": False, "effort": "high"})
        assert kwargs["thinking"] == {"type": "disabled"}
        assert "output_config" not in kwargs

    @pytest.mark.parametrize("model", ["qwen3.8-flash", "qwen3.8-max", "alibaba/qwen3.8-max", "qwen-3.8-max"])
    def test_qwen38_family_on_anthropic_compatible_endpoints_accepts_disable(self, model: str) -> None:
        """Qwen3.8 behind Anthropic-compatible endpoints (DashScope token-plan and mirrors) thinks
        server-side when the parameter is omitted and accepts an explicit disable (probed live on
        qwen3.8-flash / qwen3.8-max, tool_use unaffected) — the same bill-the-user trap as
        adaptive Claude."""
        assert _kwargs(model, {"enabled": False})["thinking"] == {"type": "disabled"}

    @pytest.mark.parametrize("model", ["qwen3-max", "qwen3.85-max", "qwen2.5-max", "qwq-32b"])
    def test_other_qwen_generations_keep_the_omission(self, model: str) -> None:
        """Only the probed Qwen3.8 family gets the disable; older generations and lookalikes don't."""
        assert "thinking" not in _kwargs(model, {"enabled": False})

    @pytest.mark.parametrize("model", ["anthropic/claude-fable-5", "claude-opus-5-5", "anthropic/claude-opus-5.5",
                                       "claude-mythos-5-1", "anthropic/claude-mythos-5.1",
                                       "claude-fable-5-2",
                                       "claude-opus-5-6", "anthropic/claude-opus-5.6",
                                       "claude-sonnet-5-6", "anthropic/claude-sonnet-5.6"])
    def test_mandatory_thinking_models_keep_the_omission(self, model: str) -> None:
        """Fable, Mythos, Opus 5.5/5.6 and Sonnet 5.6 answer a disable with HTTP 400, so don't send one."""
        assert "thinking" not in _kwargs(model, {"enabled": False})
        assert "thinking" not in _kwargs(model, {"enabled": False}, preserve_dots=True)

    @pytest.mark.parametrize("model", ["claude-sonnet-5-5", "anthropic/claude-sonnet-5.5"])
    def test_between_tools_is_the_off_switch_where_disabled_400s(self, model: str) -> None:
        """Sonnet 5.5 400s on ``disabled``; its documented lowest setting is ``between_tools``.
        Sonnet 5 still takes the plain disable."""
        assert _kwargs(model, {"enabled": False})["thinking"] == {"type": "between_tools"}
        assert _kwargs("claude-sonnet-5", {"enabled": False})["thinking"] == {"type": "disabled"}

    def test_legacy_manual_thinking_models_keep_the_omission(self) -> None:
        """Pre-4.6 thinking is opt-in via budget_tokens: absence IS off."""
        kwargs = _kwargs("claude-sonnet-4-5", {"enabled": False})
        assert "thinking" not in kwargs

    def test_haiku_keeps_the_omission(self) -> None:
        """Haiku is legacy-manual, so absence already means off."""
        kwargs = _kwargs("anthropic/claude-haiku-4.5", {"enabled": False})
        assert "thinking" not in kwargs

    def test_kimi_keeps_its_documented_omission(self) -> None:
        """Kimi speaks the adaptive contract but is out of scope here (#13848)."""
        kwargs = _kwargs(
            "kimi-k2.5", {"enabled": False}, base_url="https://api.kimi.com/coding"
        )
        assert "thinking" not in kwargs


class TestEnablePathIsUnchanged:
    """The disable branch must not disturb the thinking-ON contract."""

    def test_adaptive_enable_still_sends_adaptive_plus_effort(self) -> None:
        kwargs = _kwargs("anthropic/claude-opus-5", {"enabled": True, "effort": "high"})
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert kwargs["output_config"] == {"effort": "high"}

    def test_mandatory_model_still_thinks_when_asked_to(self) -> None:
        kwargs = _kwargs("anthropic/claude-fable-5", {"enabled": True, "effort": "max"})
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert kwargs["output_config"] == {"effort": "max"}

    def test_legacy_enable_still_sends_budget_tokens(self) -> None:
        kwargs = _kwargs("claude-sonnet-4-5", {"enabled": True, "effort": "high"})
        assert kwargs["thinking"]["type"] == "enabled"
        assert kwargs["thinking"]["budget_tokens"] > 0

    def test_haiku_still_never_gets_thinking_on_the_enable_path(self) -> None:
        kwargs = _kwargs("anthropic/claude-haiku-4.5", {"enabled": True, "effort": "high"})
        assert "thinking" not in kwargs

    def test_haiku_55_thinks_adaptively(self) -> None:
        """Haiku 5.5 is an adaptive-thinking model (Anthropic/Bedrock model tables); a blanket 'haiku'
        skip sent it no thinking at all."""
        kwargs = _kwargs("anthropic/claude-haiku-5.5", {"enabled": True, "effort": "high"})
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}

    def test_no_reasoning_config_sends_no_thinking_field(self) -> None:
        assert "thinking" not in _kwargs("anthropic/claude-opus-5", None)


class TestDisableVerdictHelper:
    """``_accepts_thinking_disable`` is the single source of the verdict."""


    def test_non_claude_models_are_left_alone(self) -> None:
        from agent.anthropic_adapter import _accepts_thinking_disable

        for model in ("minimax-m2.7", "qwen3-max", "kimi-k2.5"):
            assert _accepts_thinking_disable(model) is False, model

    def test_unknown_claude_releases_default_to_disableable(self) -> None:
        """Mirrors _supports_adaptive_thinking: new Claude gets the modern
        contract without a code change."""
        from agent.anthropic_adapter import _accepts_thinking_disable

        assert _accepts_thinking_disable("anthropic/claude-opus-6") is True
