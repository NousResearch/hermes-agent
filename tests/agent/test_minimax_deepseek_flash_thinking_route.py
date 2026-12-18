"""MiniMax serves DeepSeek-Flash under its OWN thinking contract, not DeepSeek's.

MiniMax's China endpoint (``api.minimaxi.com/anthropic``) serves ``DeepSeek-Flash``
alongside its own models, and returns SIGNED thinking blocks for it -- which it also
accepts back unchanged on later turns.  The DeepSeek model-name heuristic therefore
must not claim that route, or Hermes strips the model's own signed thinking from every
prior assistant turn (silently dropping the model's prior-turn reasoning on each
multi-turn tool loop).

The DeepSeek endpoint itself keeps its unsigned-only contract: there the blocks are
never signed, so they must still be stripped.
"""

from agent.anthropic_thinking_policy import (
    anthropic_thinking_route,
    route_replays_prior_thinking,
)

MINIMAX_CN = "https://api.minimaxi.com/anthropic"
MINIMAX_GLOBAL = "https://api.minimax.io/anthropic"
DEEPSEEK = "https://api.deepseek.com/anthropic"


def test_minimax_endpoint_claims_deepseek_flash():
    """MiniMax serves DeepSeek-Flash, so the MiniMax rule must win over the name heuristic."""
    assert anthropic_thinking_route(MINIMAX_CN, "DeepSeek-Flash") == "minimax"
    assert anthropic_thinking_route(MINIMAX_GLOBAL, "DeepSeek-Flash") == "minimax"


def test_minimax_endpoint_replays_prior_thinking_for_deepseek_flash():
    """The signed blocks MiniMax returns are kept on prior assistant turns."""
    assert route_replays_prior_thinking(
        anthropic_thinking_route(MINIMAX_CN, "DeepSeek-Flash"), "DeepSeek-Flash"
    )


def test_deepseek_endpoint_keeps_its_unsigned_only_contract():
    """api.deepseek.com never signs, so its blocks are still stripped there."""
    assert anthropic_thinking_route(DEEPSEEK, "DeepSeek-Flash") == "deepseek"
    assert not route_replays_prior_thinking(
        anthropic_thinking_route(DEEPSEEK, "DeepSeek-Flash"), "DeepSeek-Flash"
    )


def test_minimax_own_models_are_unaffected():
    """MiniMax's first-party models keep the MiniMax contract."""
    for model in ("MiniMax-M4", "MiniMax-M3.1-Flash", "MiniMax-M3"):
        assert anthropic_thinking_route(MINIMAX_CN, model) == "minimax"
        assert anthropic_thinking_route(MINIMAX_GLOBAL, model) == "minimax"
