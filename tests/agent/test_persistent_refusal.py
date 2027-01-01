"""A Persistent request the endpoint refuses ends the turn after that one request and turns the level off."""
from types import SimpleNamespace

import pytest

from agent import codex_persistent_turn as cpt
from agent import codex_service_tiers as tiers
from agent.turn_api_error import handle_api_error
from agent.turn_response_check import check_api_response

BUDGET = {"instructions": "Work until done.", "deadline_template": "Deadline: {{ deadline }}.",
          "budget_seconds": 86400, "refresh_interval_seconds": 43200}
CATALOG = {"slug": "gpt-6.3-astra", "supported_reasoning_levels": [{"effort": "max"}, {"effort": "persistent"}],
           "model_messages": {"persistent_instructions": "Catalog persistent text.", "persistent_turn_budget": BUDGET}}
T0 = 1_700_000_000.0
ENDPOINT_400 = 'level "disabled" not supported, valid levels: low, medium, high, xhigh, max'


class ApiError(Exception):
    def __init__(self, status_code, message, code=None, param=None):
        super().__init__(f"Error code: {status_code} - {{'error': {{'message': {message!r}}}}}")
        self.status_code, self.message = status_code, message
        self.body = {"error": {"message": message, "type": "invalid_request_error", "code": code, "param": param}}


class Meta:
    def __init__(self):
        self.rows = {}

    def get(self, key):
        return self.rows.get(key)

    def set(self, key, value):
        self.rows[key] = value


class Agent:
    """Only what the two loop phases read before a refusal ends the turn; anything else fails the test."""
    log_prefix = ""
    provider, api_mode, api_key = "openai-codex", "codex_responses", "tok"
    base_url, model = "https://chatgpt.com/backend-api/codex", "gpt-6.3-astra"
    session_id = "s1"
    thinking_callback = None
    quiet_mode = True
    verbose_logging = False

    def __init__(self):
        self.reasoning_config = {"enabled": True, "effort": "persistent"}
        self.persistence = SimpleNamespace(state_meta=Meta())
        self.persisted = []
        self.error_hooks = []

    def _flush_status_buffer(self):
        pass

    def _persist_session(self, messages, history):
        self.persisted.append(list(messages))

    def _summarize_api_error(self, error):
        return str(error)

    def _invoke_api_request_error_hook(self, **fields):
        self.error_hooks.append(fields)


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setattr(tiers, "persistent_messages_for_model",
                        lambda token, base, model: tiers._advertised_persistent_messages(CATALOG))
    from hermes_cli import config
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"agent": {"reasoning_effort": "high"}})
    return Agent()


def user(text):
    return {"role": "user", "content": [{"type": "input_text", "text": text}]}


def answer(text):
    return {"role": "assistant", "content": [{"type": "output_text", "text": text}]}


def req(items, effort="disabled"):
    return {"model": "gpt-6.3-astra", "input": [dict(i) for i in items],
            "reasoning": {"effort": effort, "summary": "auto"}}


def dev_texts(kwargs):
    return [i["content"][0]["text"] for i in kwargs["input"] if i.get("role") == "developer"]


def error_phase(agent, error, api_kwargs):
    return handle_api_error(
        agent, api_error=error, _retry=None, thinking_spinner=None, messages=[{"role": "user", "content": "hi"}],
        api_messages=[], api_kwargs=api_kwargs, system_message=None, active_system_prompt="",
        conversation_history=None, approx_tokens=10, retry_count=0, max_retries=3, compression_attempts=0,
        max_compression_attempts=3, api_call_count=1, api_request_id="r", api_start_time=0.0,
        effective_task_id="t", turn_id="turn")


@pytest.mark.parametrize("error", [
    ApiError(400, ENDPOINT_400),
    ApiError(400, "Invalid value: 'disabled'.", code="invalid_value", param="reasoning.effort"),
    ApiError(400, "Reasoning is mandatory for this endpoint and cannot be disabled."),
    ApiError(403, "This reasoning level isn't available.", code="reasoning_effort_not_allowed"),
    ApiError(422, "Unsupported value for reasoning effort: disabled"),
    ApiError(None, ENDPOINT_400),  # a stream ``error`` frame carries no status
    ApiError(400, "Unsupported parameter: 'reasoning.effort' is not supported with this model."),
    ApiError(400, "reasoning_effort 'disabled' is not one of the valid levels"),
    ApiError(400, "Unsupported parameter: 'reasoning.experimental.persistent' is not supported with this model.",
             code="unsupported_parameter", param="reasoning.experimental.persistent"),
    ApiError(400, "This model accepts another reasoning effort. Valid levels: low, medium, high."),
])
def test_refusal_of_the_reasoning_setting_is_recognised(error):
    assert cpt._refuses_reasoning_setting(error)


@pytest.mark.parametrize("error", [
    ApiError(408, "stream error: stream disconnected before completion: stream closed before response.completed"),
    ApiError(504, "<html><body>504 Gateway Time-out</body></html>"),
    ApiError(507, "exceeded request buffer limit while retrying upstream"),
    ApiError(500, ENDPOINT_400),
    ApiError(400, "Image input is disabled for this model."),
    ApiError(400, "Invalid value for 'input[4].type': expected one of 'message', 'reasoning'."),
    ApiError(400, 'Include a hosted clock ({"type":"clock"}) in tools when using persistent reasoning.'),
    ApiError(429, "Rate limit reached. Please try again in 3600s."),
    # A tool of the request that has a ``reasoning_effort`` parameter of its own, quoted by a schema error.
    ApiError(400, "Invalid schema for function 'cronjob': In context=('properties', 'reasoning_effort'), "
                  "'additionalProperties' is required to be supplied and to be false.",
             code="invalid_function_parameters", param="tools[3].function.parameters"),
    ApiError(400, "Invalid 'tools[3].function.parameters.properties.reasoning_effort': unknown keyword 'x-hint'."),
    ApiError(400, "Invalid 'metadata.log_level': valid levels: debug, info, warning."),
])
def test_other_failures_are_not_a_refusal(error):
    assert not cpt._refuses_reasoning_setting(error)


def test_refused_first_request_ends_the_turn_without_recovery(agent):
    kwargs = cpt.apply_codex_persistent_turn(req([user("hi")]), agent, now=T0)
    assert len(dev_texts(kwargs)) == 2
    verdict = error_phase(agent, ApiError(400, ENDPOINT_400), kwargs)
    # ``return``: no retry, no reasoning recovery, no other effort, no fallback provider was consulted
    # (the stub agent has none of the methods those paths call).
    assert verdict.action == "return"
    result = verdict.result
    assert result["failed"] is True and result["completed"] is False
    assert result["failure_reason"] == "persistent_rejected" and result["failure_retryable"] is False
    # The reply is the notice alone: the endpoint's own text stays in ``error`` (and the log), out of a chat.
    assert result["final_response"] == cpt.PERSISTENT_REJECTED_NOTICE
    assert "turned off for this chat" in result["final_response"] and "again" in result["final_response"]
    assert result["error"].startswith(cpt.PERSISTENT_REJECTED_NOTICE) and ENDPOINT_400 in result["error"]
    # Observers of failed requests hear about this one like any other.
    [hook] = agent.error_hooks
    assert (hook["status_code"], hook["retryable"], hook["reason"]) == (400, False, "persistent_rejected")
    assert hook["api_request_id"] == "r" and hook["api_kwargs"] is kwargs and ENDPOINT_400 in hook["error_message"]
    assert agent.persisted, "the refused message stays in the chat"
    # The level is the profile's ordinary effort now, never ``max`` and never ``disabled``.
    assert agent.reasoning_config == {"enabled": True, "effort": "high"}


def test_nothing_persistent_remains_when_no_persistent_request_was_accepted(agent):
    history = [user("hi")]
    kwargs = cpt.apply_codex_persistent_turn(req(history), agent, now=T0)
    assert error_phase(agent, ApiError(400, ENDPOINT_400), kwargs).action == "return"
    history += [answer("(refused)"), user("hi again")]
    resent = cpt.apply_codex_persistent_turn(req(history, effort="high"), agent, now=T0 + 60)
    assert dev_texts(resent) == [] and resent["input"] == history
    # A rebuilt agent (restart, eviction) reads the same from the durable ledger.
    rebuilt = Agent()
    rebuilt.persistence = agent.persistence
    again = cpt.apply_codex_persistent_turn(req(history, effort="high"), rebuilt, now=T0 + 120)
    assert dev_texts(again) == [] and again["input"] == history


def test_refusal_after_accepted_turns_keeps_the_prefix_and_sends_removal_notices(agent):
    history = [user("one")]
    first = cpt.apply_codex_persistent_turn(req(history), agent, now=T0)
    cpt.request_accepted(agent)  # the endpoint answered turn one
    history += [answer("done one"), user("two")]
    second = cpt.apply_codex_persistent_turn(req(history), agent, now=T0 + 60)
    assert len(dev_texts(second)) == 3  # turn two's own budget, not answered yet
    assert error_phase(agent, ApiError(400, ENDPOINT_400), second).action == "return"
    history += [answer("(refused)"), user("two again")]
    ordinary = cpt.apply_codex_persistent_turn(req(history, effort="high"), agent, now=T0 + 120)
    sent = ordinary["input"]
    assert sent[:len(first["input"])] == first["input"]  # what the endpoint accepted, byte for byte
    assert dev_texts(ordinary) == dev_texts(first) + [cpt.REMOVAL_NOTICE, cpt.BUDGET_REMOVAL_NOTICE]
    assert sent[-1] == history[-1] and sent[-2]["role"] == "developer"


def test_refusal_on_a_later_request_of_the_turn_keeps_what_was_accepted(agent):
    history = [user("one")]
    first = cpt.apply_codex_persistent_turn(req(history), agent, now=T0)
    cpt.request_accepted(agent)
    history += [{"type": "function_call", "call_id": "c", "name": "x", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c", "output": "ok"}]
    second = cpt.apply_codex_persistent_turn(req(history), agent, now=T0 + 60)
    assert second["input"][:3] == first["input"]
    assert error_phase(agent, ApiError(400, ENDPOINT_400), second).action == "return"
    ordinary = cpt.apply_codex_persistent_turn(req(history, effort="high"), agent, now=T0 + 120)
    assert ordinary["input"][:len(second["input"])] == second["input"]
    assert dev_texts(ordinary)[-2:] == [cpt.REMOVAL_NOTICE, cpt.BUDGET_REMOVAL_NOTICE]


def test_a_retried_request_still_counts_as_unanswered(agent):
    history = [user("hi")]
    cpt.apply_codex_persistent_turn(req(history), agent, now=T0)  # attempt one: a 504, retried unchanged
    retry = cpt.apply_codex_persistent_turn(req(history), agent, now=T0 + 5)
    assert error_phase(agent, ApiError(400, ENDPOINT_400), retry).action == "return"
    history += [answer("(refused)"), user("hi again")]
    assert dev_texts(cpt.apply_codex_persistent_turn(req(history, effort="high"), agent, now=T0 + 60)) == []


@pytest.mark.parametrize("flag", ["_provider_fallback_active", "_pre_agent_fallback"])
def test_an_answer_from_a_fallback_provider_accepts_nothing(agent, flag):
    """The Persistent request failed on its own route and a fallback provider answered the turn: that
    answer says nothing about the updates the endpoint never took. Refused later, they are taken back."""
    history = [user("hi")]
    cpt.apply_codex_persistent_turn(req(history), agent, now=T0)  # unanswered: the route was rate limited
    setattr(agent, flag, True)
    cpt.request_accepted(agent)  # the fallback provider's answer
    setattr(agent, flag, False)
    retry = cpt.apply_codex_persistent_turn(req(history), agent, now=T0 + 5)
    assert error_phase(agent, ApiError(400, ENDPOINT_400), retry).action == "return"
    history += [answer("(refused)"), user("hi again")]
    assert dev_texts(cpt.apply_codex_persistent_turn(req(history, effort="high"), agent, now=T0 + 60)) == []


def test_a_restore_from_a_fallback_does_not_bring_the_refused_level_back(monkeypatch):
    """After a model pick the agent keeps a snapshot of its route, level included, and returns to it when a
    fallback provider's turn is over. A refusal changes that level as well."""
    from hermes_cli import config
    from agent.primary_runtime_snapshot import _build_primary_runtime_snapshot
    from run_agent import AIAgent
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"agent": {"reasoning_effort": "high"}})
    real = AIAgent(provider="openai-codex", base_url=Agent.base_url, api_key="fake", api_mode="codex_responses",
                   model="gpt-6.3-astra", session_id="s2", quiet_mode=True, platform="cli", skip_memory=True,
                   reasoning_config={"enabled": True, "effort": "persistent"})
    try:
        real._primary_runtime = _build_primary_runtime_snapshot(real, real.api_mode)  # as a model pick stores it
        assert real._primary_runtime["reasoning_config"] == {"enabled": True, "effort": "persistent"}
        assert cpt.leave_refused_persistent(real, ApiError(400, ENDPOINT_400), req([user("hi")])) is not None
        assert real.reasoning_config == {"enabled": True, "effort": "high"}
        assert real._primary_runtime["reasoning_config"] == {"enabled": True, "effort": "high"}
        # A fallback ran the rest of the turn at a level of its own; the next turn returns to the snapshot.
        real.reasoning_config = {"enabled": True, "effort": "low"}
        real._fallback_activated, real._rate_limited_until = True, 0
        assert real._restore_primary_runtime()
        assert real.reasoning_config == {"enabled": True, "effort": "high"}
    finally:
        real.close()


def test_an_ordinary_request_with_the_same_error_is_left_to_the_usual_handling(agent):
    assert cpt.leave_refused_persistent(agent, ApiError(400, ENDPOINT_400), req([user("hi")], effort="high")) is None
    assert agent.reasoning_config == {"enabled": True, "effort": "persistent"}


def test_other_failures_of_a_persistent_request_keep_the_level_and_the_ledger(agent):
    kwargs = cpt.apply_codex_persistent_turn(req([user("hi")]), agent, now=T0)
    for error in (ApiError(408, "stream closed before response.completed"), ApiError(504, "<html>"),
                  ApiError(507, "exceeded request buffer limit while retrying upstream")):
        assert cpt.leave_refused_persistent(agent, error, kwargs) is None
    assert agent.reasoning_config == {"enabled": True, "effort": "persistent"}
    assert cpt.apply_codex_persistent_turn(req([user("hi")]), agent, now=T0 + 5)["input"] == kwargs["input"]


def test_profile_that_says_persistent_falls_back_to_the_unset_effort(agent, monkeypatch):
    from hermes_cli import config
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"agent": {"reasoning_effort": "persistent"}})
    kwargs = cpt.apply_codex_persistent_turn(req([user("hi")]), agent, now=T0)
    verdict = error_phase(agent, ApiError(400, ENDPOINT_400), kwargs)
    assert verdict.action == "return"
    assert agent.reasoning_config is None  # unset: the route sends the model's own default
    # Turning it off for this chat does not help the next new chat: the notice names the setting to change.
    notice = verdict.result["final_response"]
    assert notice.startswith(cpt.PERSISTENT_REJECTED_NOTICE) and "agent.reasoning_effort" in notice
    assert "new chat" in notice


def test_a_profile_with_another_level_is_not_sent_to_its_config(agent):
    kwargs = cpt.apply_codex_persistent_turn(req([user("hi")]), agent, now=T0)
    notice = error_phase(agent, ApiError(400, ENDPOINT_400), kwargs).result["final_response"]
    assert notice.startswith(cpt.PERSISTENT_REJECTED_NOTICE) and "agent.reasoning_effort" not in notice


def test_refusal_in_a_failed_response_body_ends_the_turn_the_same_way(agent):
    kwargs = cpt.apply_codex_persistent_turn(req([user("hi")]), agent, now=T0)
    response = SimpleNamespace(status="failed", error={"code": "invalid_request_error", "message": ENDPOINT_400})
    verdict = check_api_response(
        agent, response=response, _retry=None, thinking_spinner=None, messages=[{"role": "user", "content": "hi"}],
        api_messages=[], api_kwargs=kwargs, active_system_prompt="", conversation_history=None, finish_reason=None,
        retry_count=0, max_retries=3, compression_attempts=0, max_compression_attempts=3,
        length_continue_retries=0, truncated_response_parts=[], truncated_tool_call_retries=0,
        current_turn_user_idx=0, api_call_count=1, api_request_id="r", api_start_time=0.0,
        effective_task_id="t", turn_id="turn", _preflight_compression_blocked=False, _last_preflight_pressure=None)
    assert verdict.action == "return" and verdict.result["failure_reason"] == "persistent_rejected"
    assert agent.reasoning_config == {"enabled": True, "effort": "high"}
    assert verdict.result["final_response"] == cpt.PERSISTENT_REJECTED_NOTICE and ENDPOINT_400 in verdict.result["error"]
    assert [hook["reason"] for hook in agent.error_hooks] == ["persistent_rejected"]
    # A failed body that does not name the reasoning setting is not ours.
    other = SimpleNamespace(status="failed", error={"code": "server_error", "message": "upstream exploded"})
    assert cpt.refused_persistent_response(agent, other, kwargs) is None


def test_error_card_carries_the_notice():
    from agent.error_surface import build_error_surface_from_result
    surface = build_error_surface_from_result(
        cpt.refused_persistent_result((cpt.PERSISTENT_REJECTED_NOTICE, "HTTP 400: no"), [], 1),
        provider="openai-codex", model="gpt-6.3-astra")
    assert surface["code"] == "persistent_rejected" and surface["retryable"] is False
    assert surface["message"] == f"{cpt.PERSISTENT_REJECTED_NOTICE} (HTTP 400: no)"


def test_ordinary_effort_is_the_profiles_unless_that_is_persistent():
    from hermes_cli.reasoning_persistent import ordinary_reasoning_config
    assert ordinary_reasoning_config({"agent": {"reasoning_effort": "high"}}, "gpt-6.3-astra") == {
        "enabled": True, "effort": "high"}
    assert ordinary_reasoning_config({"agent": {"reasoning_effort": "persistent"}}, "gpt-6.3-astra") is None
    assert ordinary_reasoning_config({}, "gpt-6.3-astra") is None
    per_model = {"agent": {"reasoning_effort": "persistent", "reasoning_overrides": {"gpt-6.2-sol": "low"}}}
    assert ordinary_reasoning_config(per_model, "gpt-6.2-sol") == {"enabled": True, "effort": "low"}
    assert ordinary_reasoning_config(per_model, "gpt-6.3-astra") is None
