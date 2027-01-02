"""MiniMax-M4 output limit on the Anthropic-Messages path: 262,144, not the family 131,072.

``_ANTHROPIC_OUTPUT_LIMITS`` carries one ``minimax`` family entry (131,072), so every
MiniMax model on an Anthropic-compatible endpoint gets capped at half of MiniMax-M4's
real 262,144-token output ceiling. The specific ``minimax-m4`` key must win the longest-
substring match for M4 while the family default keeps holding for M3 / M3.1-Flash.
"""

from agent.anthropic_adapter import _get_anthropic_max_output, build_anthropic_kwargs


class TestMiniMaxM4OutputLimit:
    def test_m4_resolves_to_its_own_limit(self):
        assert _get_anthropic_max_output("MiniMax-M4") == 262_144

    def test_m3_keeps_family_default(self):
        assert _get_anthropic_max_output("MiniMax-M3") == 131_072

    def test_m3_1_flash_keeps_family_default(self):
        # Dots normalize to hyphens, so the M3.1 id resolves through the family key too.
        assert _get_anthropic_max_output("MiniMax-M3.1-Flash") == 131_072

    def test_unset_max_tokens_reaches_the_wire_as_262k(self):
        kwargs = build_anthropic_kwargs(
            model="MiniMax-M4",
            messages=[{"role": "user", "content": "hi"}],
            tools=None, max_tokens=None, reasoning_config=None,
            context_length=1_000_000, base_url="https://api.minimaxi.com/anthropic",
        )
        assert kwargs["max_tokens"] == 262_144
