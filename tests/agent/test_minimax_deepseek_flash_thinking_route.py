"""MiniMax serves DeepSeek-Flash under its OWN thinking contract, not DeepSeek's.

MiniMax's Anthropic-compatible endpoints serve ``DeepSeek-Flash`` alongside their own
models and return signed thinking blocks for it, so the DeepSeek model-name heuristic
must not claim that route: it would strip the model's prior-turn reasoning on every
multi-turn tool loop. api.deepseek.com itself keeps its unsigned-only contract.
"""

import pytest

from agent.anthropic_thinking_policy import anthropic_thinking_route, route_replays_prior_thinking

MINIMAX_URLS = ("https://api.minimaxi.com/anthropic", "https://api.minimax.io/anthropic")


@pytest.mark.parametrize("url", MINIMAX_URLS)
@pytest.mark.parametrize("model", ["DeepSeek-Flash", "deepseek-flash", "MiniMax-M4", "MiniMax-M3"])
def test_minimax_endpoint_keeps_its_contract_for_every_model_it_serves(url, model):
    route = anthropic_thinking_route(url, model)
    assert route == "minimax"
    assert route_replays_prior_thinking(route, model)


def test_deepseek_endpoint_keeps_its_unsigned_only_contract():
    route = anthropic_thinking_route("https://api.deepseek.com/anthropic", "DeepSeek-Flash")
    assert route == "deepseek"
    assert not route_replays_prior_thinking(route, "DeepSeek-Flash")
