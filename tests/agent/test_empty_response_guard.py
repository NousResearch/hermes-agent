"""Tests for agent/empty_response_guard.py (NS-503).

The guard exists to stop the empty-retry loop re-billing large inputs for
deterministic empties (unsignaled provider refusals with zero output
tokens) while never tightening behaviour on ambiguous evidence.

Fail-open contract under test:
- Missing usage + no observed generation -> deterministic after two attempts.
- Missing usage + observed reasoning -> never deterministic.
- Any generated tokens (output or reasoning) -> never deterministic.
- Different model/provider/finish_reason across attempts -> not deterministic.
- Guard disabled via config (agent.empty_response_guard.enabled: false) ->
  everything falls back to defaults.
"""

from types import SimpleNamespace

from agent import empty_response_guard as guard


def _agent(**overrides):
    base = dict(
        model="anthropic/claude-fable-5",
        provider="nous",
        api_mode="chat_completions",
        base_url=None,
        api_key=None,
        _empty_content_retries=0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _response(prompt_tokens=25_900, completion_tokens=0, usage_present=True):
    if not usage_present:
        return SimpleNamespace(usage=None)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(usage=usage)


def _record_streak(
    agent, responses, finish_reasons=None, observed_generations=None
):
    """Record attempts the way the loop does: record, then increment."""
    finish_reasons = finish_reasons or ["stop"] * len(responses)
    observed_generations = observed_generations or [False] * len(responses)
    for resp, reason, observed_generation in zip(
        responses, finish_reasons, observed_generations
    ):
        guard.record_empty_attempt(
            agent,
            finish_reason=reason,
            response=resp,
            observed_generation=observed_generation,
        )
        agent._empty_content_retries += 1


class TestDeterministicEmpty:
    def test_two_zero_output_attempts_same_signature_is_deterministic(self):
        agent = _agent()
        _record_streak(agent, [_response(), _response()])
        assert guard.deterministic_empty(agent) is True

    def test_single_attempt_is_never_deterministic(self):
        """One empty could be a transient blip — retry #1 must always run."""
        agent = _agent()
        _record_streak(agent, [_response()])
        assert guard.deterministic_empty(agent) is False

    def test_missing_usage_without_observed_generation_is_deterministic(self):
        agent = _agent()
        _record_streak(
            agent,
            [_response(usage_present=False), _response(usage_present=False)],
        )
        assert guard.deterministic_empty(agent) is True

    def test_missing_usage_with_observed_reasoning_fails_open(self):
        agent = _agent()
        _record_streak(
            agent,
            [_response(usage_present=False), _response(usage_present=False)],
            observed_generations=[True, True],
        )
        assert guard.deterministic_empty(agent) is False

    def test_mixed_usage_presence_fails_open(self):
        agent = _agent()
        _record_streak(agent, [_response(), _response(usage_present=False)])
        assert guard.deterministic_empty(agent) is False

    def test_nonzero_output_tokens_fails_open(self):
        """Model generated something (whitespace, stripped think-blocks) —
        that's the flaky-but-recoverable class, keep full retries."""
        agent = _agent()
        _record_streak(
            agent,
            [_response(completion_tokens=42), _response(completion_tokens=42)],
        )
        assert guard.deterministic_empty(agent) is False

    def test_zero_then_nonzero_fails_open(self):
        agent = _agent()
        _record_streak(
            agent,
            [_response(completion_tokens=0), _response(completion_tokens=7)],
        )
        assert guard.deterministic_empty(agent) is False

    def test_signature_change_resets_determinism(self):
        """Fallback switched model mid-streak — new model deserves retries."""
        agent = _agent()
        guard.record_empty_attempt(agent, finish_reason="stop", response=_response())
        agent._empty_content_retries += 1
        agent.model = "other/model"
        guard.record_empty_attempt(agent, finish_reason="stop", response=_response())
        agent._empty_content_retries += 1
        assert guard.deterministic_empty(agent) is False

    def test_finish_reason_change_fails_open(self):
        agent = _agent()
        _record_streak(
            agent,
            [_response(), _response()],
            finish_reasons=["stop", "length"],
        )
        assert guard.deterministic_empty(agent) is False

    def test_new_streak_clears_history(self):
        """Counter reset to 0 (turn start / tool success / compaction /
        fallback) starts a fresh streak — prior attempts must not leak."""
        agent = _agent()
        _record_streak(agent, [_response(), _response()])
        assert guard.deterministic_empty(agent) is True

        agent._empty_content_retries = 0  # any existing reset site
        guard.record_empty_attempt(agent, finish_reason="stop", response=_response())
        agent._empty_content_retries += 1
        assert guard.deterministic_empty(agent) is False

    def test_guard_disabled_via_config(self):
        agent = _agent(_empty_guard_enabled=False)
        _record_streak(agent, [_response(), _response()])
        assert guard.deterministic_empty(agent) is False

    def test_reasoning_tokens_count_as_generation(self):
        """Reasoning-only responses are owned by the prefill path; the
        guard must not classify them as deterministic empties.

        Exercises the real _zero_output/normalize_usage path: a chat
        completions response with completion_tokens == 0 but
        completion_tokens_details.reasoning_tokens > 0 (hidden thinking,
        no visible text) counts as generation."""

        def _reasoning_only_response():
            usage = SimpleNamespace(
                prompt_tokens=25_900,
                completion_tokens=0,
                total_tokens=25_900,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=128),
            )
            return SimpleNamespace(usage=usage)

        agent = _agent()
        present, zero = guard._zero_output(agent, _reasoning_only_response())
        assert present is True
        assert zero is False  # reasoning tokens are real generation

        _record_streak(
            agent, [_reasoning_only_response(), _reasoning_only_response()]
        )
        assert guard.deterministic_empty(agent) is False


class TestEmptyRetryBudget:
    def test_a_large_prompt_gets_one_retry_on_any_route(self):
        """Prompt size decides, so an unpriced or subscription route is guarded like a priced one."""
        for provider in ("nous", "custom", "openai-codex"):
            agent = _agent(provider=provider, model="unpriced-model")
            assert guard.empty_retry_budget(agent, _response(prompt_tokens=guard.LARGE_PROMPT_TOKENS)) == 1
            assert guard.empty_retry_budget(agent, _response(prompt_tokens=guard.LARGE_PROMPT_TOKENS - 1)) == 3

    def test_unknown_usage_keeps_the_normal_budget(self):
        for response in (_response(usage_present=False), SimpleNamespace(usage=object())):
            assert guard.empty_retry_budget(_agent(), response) == guard.DEFAULT_EMPTY_RETRY_BUDGET

    def test_guard_disabled_keeps_default_budget(self):
        agent = _agent(_empty_guard_enabled=False)
        assert guard.empty_retry_budget(agent, _response(prompt_tokens=900_000)) == guard.DEFAULT_EMPTY_RETRY_BUDGET


def test_streak_input_tokens_add_up_and_reset_on_a_new_streak():
    agent = _agent()
    _record_streak(agent, [_response(prompt_tokens=100), _response(usage_present=False), _response(prompt_tokens=20)])
    assert guard.streak_input_tokens(agent) == 120
    agent._empty_content_retries = 0
    guard.record_empty_attempt(agent, finish_reason="stop", response=_response(prompt_tokens=7))
    assert guard.streak_input_tokens(agent) == 7


class TestZeroOutputExtraction:
    """_zero_output goes through the real normalize_usage path."""


    def test_anthropic_shape_zero_output(self):
        agent = _agent(api_mode="anthropic_messages")
        usage = SimpleNamespace(
            input_tokens=25_900,
            output_tokens=0,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        )
        present, zero = guard._zero_output(agent, SimpleNamespace(usage=usage))
        assert present is True
        assert zero is True

    def test_all_zero_usage_object_fails_open(self):
        """Proxies that emit an empty usage object (all fields absent →
        normalized to zeros) provide no evidence — must not classify."""
        agent = _agent()
        usage = SimpleNamespace()  # no token fields at all
        present, zero = guard._zero_output(agent, SimpleNamespace(usage=usage))
        assert present is False
        assert zero is False


class TestResolveGuardEnabled:
    """resolve_guard_enabled reads the agent.empty_response_guard config.yaml section; malformed input → on."""

    def test_missing_or_malformed_section_uses_the_default(self):
        for section in (None, [], {}, {"enabled": 7}):
            assert guard.resolve_guard_enabled(section) is guard.DEFAULT_GUARD_ENABLED

    def test_yaml_string_bool(self):
        assert guard.resolve_guard_enabled({"enabled": "false"}) is False
        assert guard.resolve_guard_enabled({"enabled": "true"}) is True

    def test_an_older_config_with_the_retired_dollar_threshold_still_loads(self):
        assert guard.resolve_guard_enabled({"enabled": False, "cost_threshold_usd": 5}) is False

    def test_default_config_schema_matches(self):
        from hermes_cli.config_defaults import DEFAULT_CONFIG

        section = DEFAULT_CONFIG["agent"]["empty_response_guard"]
        assert guard.resolve_guard_enabled(section) is guard.DEFAULT_GUARD_ENABLED


class TestLeakedSpecialTokens:
    """A response whose only content is leaked tokenizer specials (Gemma ``<end_of_image>``)
    bills output tokens but is deterministic garbage: two in a row must trip the guard."""

    def test_helper_and_strip(self):
        from agent.agent_runtime_helpers import is_leaked_special_tokens_only, strip_think_blocks

        assert is_leaked_special_tokens_only("<end_of_image>")
        assert is_leaked_special_tokens_only(" <end_of_image>\n<|im_end|> <EOS> ")
        assert not is_leaked_special_tokens_only("")
        assert not is_leaked_special_tokens_only(None)
        assert not is_leaked_special_tokens_only("Done.<end_of_image>")
        assert strip_think_blocks(None, "<end_of_image>") == ""
        assert strip_think_blocks(None, "<think>x</think><end_of_image>") == ""
        assert strip_think_blocks(None, "Hi <end_of_image>") == "Hi <end_of_image>"

    def test_leaked_tokens_with_billed_output_is_deterministic(self):
        agent = _agent()
        for _ in range(2):
            guard.record_empty_attempt(
                agent, finish_reason="stop", response=_response(completion_tokens=3),
                observed_generation=False, leaked_special_tokens=True,
            )
            agent._empty_content_retries += 1
        assert guard.deterministic_empty(agent) is True

    def test_billed_output_without_flag_keeps_budget(self):
        agent = _agent()
        _record_streak(agent, [_response(completion_tokens=3)] * 2)
        assert guard.deterministic_empty(agent) is False

    def test_flag_ignored_when_reasoning_observed(self):
        agent = _agent()
        for _ in range(2):
            guard.record_empty_attempt(
                agent, finish_reason="stop", response=_response(completion_tokens=3),
                observed_generation=True, leaked_special_tokens=True,
            )
            agent._empty_content_retries += 1
        assert guard.deterministic_empty(agent) is False

    def test_retry_empty_switches_after_two_end_of_image_stops(self, monkeypatch):
        from agent import turn_empty_response as ter

        monkeypatch.setattr(ter, "interruptible_backoff_sleep", lambda *a, **k: None)
        agent = _agent(_buffer_diagnostic_status=lambda *_: None)
        resp = _response(completion_tokens=3)
        kw = dict(messages=[], conversation_history=None, api_call_count=1,
                  observed_generation=False, final_response="<end_of_image>")

        action, _, deterministic = ter._retry_empty(agent, resp, "stop", True, **kw)
        assert (action, deterministic) == ("continue", False)
        action, _, deterministic = ter._retry_empty(agent, resp, "stop", True, **kw)
        # Second identical garbage stop: no third paid retry, caller goes to fallback.
        assert (action, deterministic) == (None, True)
        assert agent._empty_content_retries == 1
