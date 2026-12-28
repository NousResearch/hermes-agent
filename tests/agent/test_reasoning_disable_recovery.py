"""Main-loop recovery for a route that rejects a reasoning disable by field name (#114460).

The classifier maps the rejection to ``reasoning_mandatory``; ``recover_after_classification``
drops the disable once; a SECOND rejection in the same turn means the configured reasoning
controls themselves are refused, so the settle path takes the fallback chain instead of
replaying the identical request until ``max_retries``.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_retry_state import TurnRetryState

_REVERSED_400 = "reasoning_effort 'none' unsupported; use minimal|low|medium|high|xhigh"


class _FakeApiError(Exception):
    def __init__(self, status_code, message):
        super().__init__(f"Error code: {status_code} - {{'error': {{'message': {message!r}}}}}")
        self.status_code = status_code
        self.message = message
        self.body = {"error": {"message": message, "type": "invalid_request_error"}}


class _Agent:
    log_prefix = ""
    verbose = False
    provider = "custom"
    model = "chat-only"
    base_url = "http://relay.example/v1"
    _fallback_chain = [object()]
    _fallback_index = 0
    _credential_pool = None

    def __init__(self):
        self.activated = []
        self._reasoning_disable_rejected = False

    def _recover_with_credential_pool(self, **kwargs):
        return False, False

    def _has_pending_fallback(self):
        return True

    def _try_activate_fallback(self, **kwargs):
        self.activated.append(True)
        return True

    def _summarize_api_error(self, error):
        return str(error)

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _settle(disable_drop_attempted, spent_on=None):
    from agent.route_verdicts import route_visit
    from agent.turn_api_error import settle_unrecovered_error

    agent = _Agent()
    err = _FakeApiError(400, _REVERSED_400)
    classified = classify_api_error(err, provider="custom", model=agent.model)
    assert classified.reason == FailoverReason.reasoning_mandatory
    spent = spent_on if spent_on is not None else (route_visit(agent) if disable_drop_attempted else None)
    retry = SimpleNamespace(
        reasoning_mandatory_retry_visit=spent, image_shrink_retry_attempted=False,
        provider_stale_refresh_attempted=False, primary_recovery_attempted=False,
        restart_with_redirected_messages=False,
    )
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), patch(
        "agent.conversation_loop._arm_fallback_restart", lambda agent, msgs, prompt, retry: prompt
    ), patch("agent.turn_api_error.compute_error_backoff", lambda *a, **k: 0), patch(
        "agent.turn_api_error.interruptible_backoff_sleep", lambda *a, **k: None
    ):
        verdict = settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=retry, status_code=400, error_msg=str(err),
            is_context_length_error=False, is_rate_limited=False, _is_zai_coding_overload=False,
            _provider="custom", _base="http://relay.example/v1", _model=agent.model, messages=[],
            api_messages=[], api_kwargs={}, active_system_prompt="", conversation_history=None,
            approx_tokens=10, retry_count=0, max_retries=3, compression_attempts=0, api_call_count=1,
        )
    return agent, verdict


def test_spent_disable_drop_falls_back_instead_of_replaying_the_request():
    agent, verdict = _settle(disable_drop_attempted=True)
    assert verdict.action == "break"
    assert agent.activated == [True]

    # Control: before the drop has run the verdict stays retryable (the rung gets its shot;
    # the one-shot drop itself is pre-existing ``turn_recovery`` behaviour, not asserted here).
    agent, verdict = _settle(disable_drop_attempted=False)
    assert verdict.action == "fallthrough"
    assert agent.activated == []

    # A drop spent on another endpoint (a mid-call rotation or refresh moved the route) does not
    # count here: this endpoint's rejection still gets its own repair instead of the fallback chain.
    agent, verdict = _settle(disable_drop_attempted=True, spent_on=-1)
    assert verdict.action == "fallthrough"
    assert agent.activated == []


# #100536: a Responses relay rejects an unsupported reasoning LEVEL (``reasoning.effort: max`` on
# an ENABLED config) with a message-less structured 400. The classifier routes it to
# reasoning_mandatory; the rung must drop the effort for the retry instead of resending it.
_STRUCTURED_LEVEL_400 = (
    "Error code: 400 - {'error': {'param': 'reasoning.effort', "
    "'error_code': 'invalid_reasoning_effort', 'retryable': False}}"
)


class _WireAgent(_Agent):
    api_mode = "chat_completions"
    base_url = "http://relay.example/v1"
    request_overrides = None

    def __init__(self, reasoning_config):
        super().__init__()
        self.reasoning_config = reasoning_config
        self.notices = []
        # ``_Agent.__getattr__`` fabricates callables for unknown names; wire flags must read False.
        self._ephemeral_reasoning_off = False
        self._reasoning_effort_rejected = False
        self._reasoning_effort_levels = ()
        self._fast_until = 0.0
        self.service_tier = None

    def _vprint(self, line, **kwargs):
        self.notices.append(line)


def _wire_reasoning_config(agent):
    """What the main-loop request builder hands the transport as ``reasoning_config``."""
    from agent.chat_completion_helpers import _build_api_kwargs_for_mode

    def _capture(agent, api_messages, tools_for_api, reasoning_config, request_overrides, cache_scope_id):
        return {"reasoning_config": reasoning_config}

    with patch("agent.chat_completion_helpers._build_chat_completions_kwargs", _capture):
        return _build_api_kwargs_for_mode(agent, [], [])["reasoning_config"]


def _recover(agent, message, retry=None, expect_retry=True, status=400):
    from agent.turn_recovery import recover_after_classification

    err = _FakeApiError(status, message)
    classified = classify_api_error(err, provider="custom", model=agent.model)
    assert classified.reason == FailoverReason.reasoning_mandatory
    retry = retry if retry is not None else TurnRetryState()
    with patch("hermes_cli.models_reasoning_caps.refresh_reasoning_caps_async", lambda provider: None):
        retry_now, _ = recover_after_classification(
            agent, err, classified, retry, status_code=status, error_context={}, messages=[], api_messages=[],
        )
    assert retry_now is expect_retry
    return agent


def test_rejected_reasoning_level_retries_without_the_effort():
    agent = _WireAgent({"enabled": True, "effort": "max"})
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "max"}  # the request that 400ed
    _recover(agent, _STRUCTURED_LEVEL_400)
    assert _wire_reasoning_config(agent) is None, "retry must not resend reasoning.effort=max"
    assert any("rejects reasoning effort max" in n for n in agent.notices)
    assert not any("rejects disabling reasoning" in n for n in agent.notices)

    # Control: a rejected DISABLE keeps the existing contract — the user's own enabled config
    # goes out verbatim on the retry and the notice names the disable.
    agent = _WireAgent({"enabled": True, "effort": "high"})
    agent._ephemeral_reasoning_off = True
    assert _wire_reasoning_config(agent) == {"enabled": False, "effort": "none"}  # the request that 400ed
    _recover(agent, _REVERSED_400)
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "high"}
    assert any("rejects disabling reasoning" in n for n in agent.notices)


# #164122: llama-server checks the level against the model's chat template and lists the ones it
# accepts. The retry (and every later request on the route) takes the nearest listed level, never
# a stronger one, instead of dropping reasoning to the template default.
_LLAMACPP_TEMPLATE_400 = (
    "Error code: 400 - {'error': {'code': 400, 'message': 'reasoning_effort \"medium\" is not supported "
    "by the chat template, supported levels: low, high, xhigh', 'type': 'invalid_request_error'}}"
)


def test_rejection_listing_levels_retries_at_the_nearest_listed_level():
    agent = _WireAgent({"enabled": True, "effort": "medium"})
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "medium"}  # the request that 400ed
    _recover(agent, _LLAMACPP_TEMPLATE_400)
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "low"}
    assert any("using low (it accepts low, high, xhigh)" in n for n in agent.notices)
    agent.reasoning_config = {"enabled": True, "effort": "max"}  # a later /reasoning pick on the same route
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "xhigh"}
    agent.reasoning_config = {"enabled": False, "effort": "none"}  # a disable passes through untouched
    assert _wire_reasoning_config(agent) == {"enabled": False, "effort": "none"}
    from agent.route_verdicts import reset_route_verdicts
    agent.reasoning_config = {"enabled": True, "effort": "medium"}
    reset_route_verdicts(agent)  # another route: the listed levels were that route's, not this one's
    assert (agent._reasoning_effort_levels, _wire_reasoning_config(agent)) == ((), {"enabled": True, "effort": "medium"})


def test_listed_level_is_one_the_entry_clamp_keeps(monkeypatch):
    """A model whose own level list (managed catalog; a declared one on #164699) lacks a listed level
    retries at a level both accept: the entry clamp would remap ``low`` back to the rejected ``medium``."""
    from agent.reasoning_effort import clamp_chat_reasoning
    monkeypatch.setattr("hermes_cli.local_runtime.capabilities.managed_reasoning_efforts",
                        lambda provider, base_url, model: ("medium", "high"))
    agent = _WireAgent({"enabled": True, "effort": "medium"})
    assert clamp_chat_reasoning(_wire_reasoning_config(agent), agent.model, agent.base_url)["effort"] == "medium"  # 400s
    _recover(agent, _LLAMACPP_TEMPLATE_400.replace("low, high, xhigh", "low, high"))
    assert clamp_chat_reasoning(_wire_reasoning_config(agent), agent.model, agent.base_url) == {"enabled": True, "effort": "high"}


def test_unsupported_levels_list_is_not_read_as_accepted():
    from agent.reasoning_effort import rejection_listed_efforts
    assert rejection_listed_efforts("reasoning_effort 'high' rejected, unsupported levels: medium, low") == ()
    assert rejection_listed_efforts("unsupported levels: medium; supported levels: low, high") == ("low", "high")


# #165192: vLLM names the accepted levels in a structured ``supported`` list instead of prose.
_VLLM_TEMPLATE_400 = (
    "Error code: 400 - {'error': {'message': \"reasoning_effort: 'max' is not a level this model's chat "
    "template takes. It takes 'low', 'high' and 'xhigh'; 'none' and 'minimal' turn thinking off\", "
    "'type': 'invalid_request_error', 'param': 'reasoning_effort', 'code': 'unsupported_value', "
    "'supported': ['none', 'minimal', 'low', 'high', 'xhigh']}}"
)


def test_structured_supported_list_retries_at_the_nearest_listed_level():
    agent = _WireAgent({"enabled": True, "effort": "max"})
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "max"}  # the request that 400ed
    _recover(agent, _VLLM_TEMPLATE_400)
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "xhigh"}
    agent.reasoning_config = {"enabled": True, "effort": "medium"}  # a later pick the server lacks
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "low"}

def test_refused_listed_level_drops_reasoning_once():
    """A server that lists a level and then refuses it too: the retry at that learned level 400s, so
    the next one omits the reasoning fields (route default) and the turn answers; nothing after."""
    agent = _WireAgent({"enabled": True, "effort": "max"})
    retry = TurnRetryState()
    _wire_reasoning_config(agent)
    _recover(agent, _VLLM_TEMPLATE_400, retry)
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "xhigh"}  # refused as well
    _recover(agent, _VLLM_TEMPLATE_400, retry)
    assert _wire_reasoning_config(agent) is None
    _recover(agent, _VLLM_TEMPLATE_400, retry, expect_retry=False)  # one drop per route visit


def test_supported_list_needs_the_json_key_and_whole_level_tokens():
    from agent.reasoning_effort import rejection_listed_efforts
    assert rejection_listed_efforts("reasoning_effort values not supported: ['max', 'xhigh']") == ()  # the refused ones
    assert rejection_listed_efforts('{"error": {"supported": ["chat", "low-latency"]}}') == ()
    assert rejection_listed_efforts("supported levels: low-latency, high") == ("high",)
    assert rejection_listed_efforts('{"error": {"message": "x", "supported": ["LOW", "high"]}}') == ("low", "high")


# #170660: vLLM's Qwen4 reasoning parser refuses a level with a Python tuple of the accepted names and
# spells the disable "off".
_QWEN4_TUPLE_400 = (
    "Error code: 400 - {'error': {'message': \"unsupported reasoning_effort value: 'medium', "
    "expected one of ('xhigh', 'high', 'low', 'off')\", 'type': 'invalid_request_error', "
    "'param': 'reasoning_effort', 'code': 400}}"
)


def test_expected_one_of_tuple_lists_off_as_none():
    from agent.reasoning_effort import rejection_listed_efforts
    assert rejection_listed_efforts(
        "unsupported reasoning_effort value: 'medium', expected one of ('xhigh', 'high', 'low', 'off')"
    ) == ("xhigh", "high", "low", "none")
    assert rejection_listed_efforts("expected one of (chat, low-latency)") == ()


def test_qwen4_tuple_listing_retries_at_the_nearest_listed_level():
    agent = _WireAgent({"enabled": True, "effort": "medium"})
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "medium"}  # the request that 400ed
    _recover(agent, _QWEN4_TUPLE_400)
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "low"}
    assert any("using low (it accepts xhigh, high, low, none)" in n for n in agent.notices)


@pytest.mark.parametrize("asked,sent,message", [
    ("max", "xhigh", "Unsupported value: 'reasoning_effort' does not support 'max' with this model. "
                     "Supported values are: 'low', 'medium', 'high', and 'xhigh'."),
    ("xhigh", "high", "\\\\'reasoning_effort\\\\' must be one of: \\\\'low\\\\', \\\\'medium\\\\', \\\\'high\\\\'"),
    ("xhigh", "high", "`reasoning_effort` must be one of `low`, `medium`, or `high`"),
    ("medium", "low", "Invalid value for reasoning_effort: medium. Supported values: [low, high]. Got 'medium'"),
    ("max", "high", "body.reasoning_effort: Input should be 'low', 'medium' or 'high'"),
    # The refused level is no accepted one, and another field's list is not this field's.
    ("max", "high", "'max' is not a valid value: 'max'. supported levels: low, high"),
    ("max", "high", "reasoning_effort: valid values are low, medium, high, max is not supported"),
    ("max", "medium", "verbosity: supported values are: low, medium, high; reasoning_effort: supported levels: low, medium"),
])
def test_vendor_wordings_of_the_accepted_list_pick_the_nearest_lower_level(asked, sent, message):
    from agent.reasoning_effort import clamp_effort, rejection_listed_efforts
    assert clamp_effort(asked, rejection_listed_efforts(message)) == sent


@pytest.mark.parametrize("message", [
    "body.reasoning_effort: Input should be 'low', 'medium' or 'high'",
    "[{'type': 'literal_error', 'loc': ('body', 'reasoning_effort'), 'msg': \"Input should be 'low', 'medium' or 'high'\"}]"])
@pytest.mark.parametrize("status", [400, 422])
def test_pydantic_rejection_without_a_param_field_retries_at_the_nearest_level(message, status):
    agent = _WireAgent({"enabled": True, "effort": "max"})
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "max"}  # the request that was refused
    _recover(agent, message, status=status)
    assert _wire_reasoning_config(agent) == {"enabled": True, "effort": "high"}


def test_refused_or_unrelated_lists_are_not_accepted_levels():
    from agent.reasoning_effort import rejection_listed_efforts
    assert rejection_listed_efforts("reasoning_effort: not supported values: 'max', 'xhigh'") == ()
    assert rejection_listed_efforts("unsupported values: 'max', 'xhigh'") == ()
    assert rejection_listed_efforts("'tool_choice' must be one of none-such, auto. Got 'high'") == ()


def test_refused_floor_retry_on_a_learned_route_is_not_dropped():
    """Levels learned on an earlier turn do not make a floor-effort retry a clamp: once the disable's
    floor step is refused too, the rung is spent as on main (no drop to the route default)."""
    agent = _WireAgent({"enabled": True, "effort": "high"})
    agent._reasoning_effort_levels = ("low", "high")
    agent._ephemeral_reasoning_off = True
    retry = TurnRetryState()
    _wire_reasoning_config(agent)  # the disable that 400s
    _recover(agent, "Reasoning is mandatory for this endpoint and cannot be disabled", retry)
    agent._wire_reasoning_config = {"enabled": True, "effort": "low"}  # the floor retry, refused as well
    _recover(agent, "Reasoning is mandatory for this endpoint and cannot be disabled", retry, expect_retry=False)
    assert not vars(agent).get("_reasoning_effort_rejected")
