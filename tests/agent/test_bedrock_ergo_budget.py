"""Amazon Ergo-1.0 on Converse: output budget and prompt caching.

Ergo always reasons and Converse bills reasoning as output, so Bedrock's own 4096 default returns a
turn with ``reasoningContent`` only, no text, and ``stopReason=max_tokens``. Measured against
``global.amazon.ergo-1.0`` in us-east-1 on 2026-12-04: 4096 and 8192 both ended that way on a hard
prompt, 16384 answered. The card states the floor and the ceiling, and lists cache read/write prices;
a cachePoint on the system block wrote 3,039 cache tokens on the same endpoint.

https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html
https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0-coding-tools.html
"""
from __future__ import annotations

import pytest

ERGO_IDS = ["amazon.ergo-1.0", "us.amazon.ergo-1.0", "global.amazon.ergo-1.0"]
MESSAGES = [{"role": "user", "content": "hello"}]


def _kwargs(model: str, max_tokens):
    from agent.bedrock_adapter import build_converse_kwargs
    return build_converse_kwargs(model, MESSAGES, max_tokens=max_tokens)


def _budget(model: str) -> tuple[int, int]:
    from agent.bedrock_adapter import bedrock_output_budget
    budget = bedrock_output_budget(model)
    assert budget, f"{model} has no card-stated output budget"
    return budget


class TestErgoOutputBudget:
    @pytest.mark.parametrize("model_id", ERGO_IDS)
    def test_unspecified_budget_sends_the_card_ceiling_instead_of_nothing(self, model_id):
        """main sent no maxTokens off Claude, which is Bedrock's 4096, not the model maximum."""
        sent = _kwargs(model_id, None)["inferenceConfig"].get("maxTokens")
        assert sent == _budget(model_id)[1]

    @pytest.mark.parametrize("model_id", ERGO_IDS)
    def test_a_budget_under_the_card_floor_is_raised_to_it(self, model_id):
        floor = _budget(model_id)[0]
        assert _kwargs(model_id, 1024)["inferenceConfig"]["maxTokens"] == floor
        assert _kwargs(model_id, 4096)["inferenceConfig"]["maxTokens"] == floor

    def test_the_floor_is_at_least_what_the_card_demands(self):
        """Card: "Set an output limit of at least 8,192 tokens"."""
        floor, ceiling = _budget("global.amazon.ergo-1.0")
        assert floor >= 8_192 and ceiling >= floor

    @pytest.mark.parametrize("requested", [32_768, 131_072])
    def test_a_budget_above_the_floor_is_passed_through_unchanged(self, requested):
        assert _kwargs("global.amazon.ergo-1.0", requested)["inferenceConfig"]["maxTokens"] == requested

    def test_other_vendors_keep_the_previous_behaviour(self):
        """No card row: an unspecified budget still omits maxTokens, a named one is not rewritten."""
        from agent.bedrock_adapter import bedrock_output_budget
        assert bedrock_output_budget("amazon.nova-2-lite-v1:0") is None
        assert "maxTokens" not in _kwargs("amazon.nova-2-lite-v1:0", None).get("inferenceConfig", {})
        assert _kwargs("amazon.nova-2-lite-v1:0", 1024)["inferenceConfig"]["maxTokens"] == 1024

    def test_claude_still_gets_its_own_ceiling(self):
        from agent.bedrock_adapter import claude_output_ceiling, converse_output_ceiling
        model = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
        assert converse_output_ceiling(model) == claude_output_ceiling(model)


class TestErgoPromptCaching:
    @pytest.mark.parametrize("model_id", ERGO_IDS)
    def test_ergo_is_on_the_cachepoint_allowlist(self, model_id):
        """The allowlist is fail-closed, so an unlisted model silently pays full price every turn."""
        from agent.bedrock_adapter import _model_supports_prompt_cache
        assert _model_supports_prompt_cache(model_id)

    def test_the_system_block_carries_a_cache_point(self):
        from agent.bedrock_adapter import build_converse_kwargs
        messages = [{"role": "system", "content": "you are a fixture"},
                    {"role": "user", "content": "hello"}]
        kwargs = build_converse_kwargs("global.amazon.ergo-1.0", messages, max_tokens=None)
        assert {"cachePoint": {"type": "default"}} in kwargs["system"]
