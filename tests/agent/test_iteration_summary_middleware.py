"""Iteration-budget summaries honor the same execution policies as ordinary calls."""

from copy import deepcopy
from types import MappingProxyType, SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_cli.plugins import _reset_plugin_managers_for_tests, get_plugin_manager
from run_agent import AIAgent


def _response(api_mode, text):
    if api_mode == "anthropic_messages":
        return SimpleNamespace(
            id="synthetic-response", model="synthetic-model", stop_reason="end_turn", usage=None,
            content=[SimpleNamespace(type="text", text=text)],
        )
    if api_mode == "codex_responses":
        return SimpleNamespace(
            id="synthetic-response", model="synthetic-model", status="completed", usage=None,
            output=[SimpleNamespace(
                type="message", role="assistant", status="completed",
                content=[SimpleNamespace(type="output_text", text=text)],
            )],
        )
    return SimpleNamespace(
        id="synthetic-response", model="synthetic-model", usage=None,
        choices=[SimpleNamespace(index=0, finish_reason="stop", message=SimpleNamespace(
            role="assistant", content=text, tool_calls=None,
        ))],
    )


@pytest.fixture(params=["chat_completions", "codex_responses", "anthropic_messages"])
def summary_agent(request, monkeypatch):
    _reset_plugin_managers_for_tests()
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="synthetic-only", base_url="https://synthetic.example/v1",
            provider="custom", model="synthetic-model", api_mode=request.param,
            max_iterations=1, quiet_mode=True, skip_context_files=True, skip_memory=True,
            session_id="synthetic-summary",
        )
    monkeypatch.setattr(agent, "_cached_system_prompt", "Keep the synthetic task.", raising=False)
    monkeypatch.setattr(agent, "suppress_status_output", True, raising=False)
    try:
        yield agent
    finally:
        _reset_plugin_managers_for_tests()


def test_iteration_summary_can_stop_before_provider(summary_agent, monkeypatch):
    agent = summary_agent
    provider_calls = []
    policy_calls = []
    notice = "Stopped locally. No upstream request was sent."

    def provider(request):
        provider_calls.append(request)
        return _response(agent.api_mode, "Upstream summary")

    def stop(request, next_call, **context):
        policy_calls.append((deepcopy(request), context))
        return _response(agent.api_mode, notice)

    get_plugin_manager()._middleware["llm_execution"] = [stop]
    monkeypatch.setattr(agent, "_interruptible_api_call", provider)
    messages = [{"role": "user", "content": "Continue the synthetic task."}]
    before = deepcopy(messages)

    result = agent._handle_max_iterations(messages, 1)

    assert provider_calls == []
    assert result == notice
    assert len(policy_calls) == 1
    request, context = policy_calls[0]
    assert context["session_id"] == agent.session_id
    assert context["model"] == agent.model
    assert context["provider"] == agent.provider
    assert context["base_url"] == agent.base_url
    assert context["api_mode"] == agent.api_mode
    assert context["api_request_id"].startswith("iteration-summary:")
    assert context["original_request"] == request
    assert messages[:len(before)] == before
    assert messages[-1]["content"] == notice


def test_iteration_summary_rechecks_each_empty_retry(summary_agent, monkeypatch):
    agent = summary_agent
    observed = []
    policy_calls = []
    answers = iter(["", "Summary after retry"])

    def provider(request):
        observed.append(deepcopy(request))
        assert len(observed) <= 2, "Unexpected third summary attempt"
        return _response(agent.api_mode, next(answers))

    def rewrite(request, next_call, **context):
        policy_calls.append(context["api_request_id"])
        return next_call({**request, "model": "rewritten-model"})

    get_plugin_manager()._middleware["llm_execution"] = [rewrite]
    monkeypatch.setattr(agent, "_interruptible_api_call", provider)
    messages = [{"role": "user", "content": "Continue the synthetic task."}]

    assert agent._handle_max_iterations(messages, 1) == "Summary after retry"
    assert [request["model"] for request in observed] == ["rewritten-model", "rewritten-model"]
    assert len(policy_calls) == 2
    assert policy_calls[0] == policy_calls[1]
    if agent.api_mode == "codex_responses":
        assert all(not ({"tools", "tool_choice", "parallel_tool_calls"} & request.keys())
                   for request in observed)


def test_iteration_summary_retry_starts_with_unmodified_request(summary_agent, monkeypatch):
    agent = summary_agent
    initial_models = []
    originals = []
    responses = iter(["", "Retry summary"])

    def rewrite_in_place(request, next_call, original_request, **context):
        initial_models.append(request["model"])
        request["model"] = "temporary-model"
        originals.append(original_request["model"])
        return next_call(request)

    get_plugin_manager()._middleware["llm_execution"] = [rewrite_in_place]
    monkeypatch.setattr(agent, "_interruptible_api_call",
                        lambda request: _response(agent.api_mode, next(responses)))

    assert agent._handle_max_iterations([{"role": "user", "content": "Continue."}], 1) == "Retry summary"
    assert initial_models == ["synthetic-model", "synthetic-model"]
    assert originals == ["synthetic-model", "synthetic-model"]


@pytest.mark.parametrize("policy_action", ["pass", "stop_first", "stop_retry", "interrupt"])
def test_iteration_summary_closes_managed_relay(summary_agent, monkeypatch, policy_action):
    pytest.importorskip("nemo_relay")
    from agent import relay_runtime

    agent = summary_agent
    relay_runtime._reset_for_tests()
    lease = relay_runtime.SESSION_COORDINATOR.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id=agent.session_id, platform="cli",
    )
    assert isinstance(lease.host, relay_runtime.RelayRuntime)
    turn = relay_runtime.SESSION_COORDINATOR.begin_turn(lease, turn_id="summary-turn", task_id="summary-task")
    lease.host.retain_managed_execution("test.summary_middleware")
    attempts = []
    policy_calls = []
    execute = lease.host.relay.llm.execute

    async def record_attempt(name, request, *args, **kwargs):
        attempts.append(kwargs["metadata"])
        return await execute(name, request, *args, **kwargs)

    def provider(request):
        if policy_action == "interrupt":
            raise InterruptedError("Synthetic cancellation")
        return _response(agent.api_mode, "" if len(attempts) == 1 else "Provider summary")

    def policy(request, next_call, **context):
        policy_calls.append(context["api_request_id"])
        if policy_action == "stop_first" or (policy_action == "stop_retry" and len(policy_calls) == 2):
            return _response(agent.api_mode, "Local stop")
        return next_call(request)

    monkeypatch.setattr(lease.host.relay.llm, "execute", record_attempt)
    monkeypatch.setattr(agent, "_interruptible_api_call", provider)
    get_plugin_manager()._middleware["llm_execution"] = [policy]
    messages = [{"role": "user", "content": "Continue the synthetic task."}]
    before = deepcopy(messages)
    try:
        if policy_action == "interrupt":
            with pytest.raises(InterruptedError, match="Synthetic cancellation"):
                agent._handle_max_iterations(messages, 1)
            assert messages == before
        else:
            expected = "Provider summary" if policy_action == "pass" else "Local stop"
            assert agent._handle_max_iterations(messages, 1) == expected
            assert messages[:len(before)] == before
        expected_attempts = {"pass": 2, "stop_first": 0, "stop_retry": 1, "interrupt": 1}[policy_action]
        assert len(attempts) == expected_attempts
        assert len(policy_calls) == (1 if policy_action in {"stop_first", "interrupt"} else 2)
        assert len(set(policy_calls)) == 1
        assert [item["retry_count"] for item in attempts] == list(range(expected_attempts))
        assert all(item["call_role"] == "iteration_summary" for item in attempts)
        assert all(item["api_request_id"] == policy_calls[0] for item in attempts)
        assert turn.logical_llm_calls == {}
    finally:
        lease.host.release_managed_execution("test.summary_middleware")
        relay_runtime.SESSION_COORDINATOR.end_turn(turn, outcome="success")
        relay_runtime.SESSION_COORDINATOR.release_conversation(lease)
        relay_runtime._reset_for_tests()


@pytest.mark.parametrize("summary_agent", ["codex_responses"], indirect=True)
@pytest.mark.parametrize("codex_backend", [True, False])
@pytest.mark.parametrize("policy_action", ["rewrite", "invalid_store", "local_stop"])
def test_iteration_summary_preflights_policy_rewrites(
    summary_agent, monkeypatch, caplog, codex_backend, policy_action,
):
    import providers
    from providers.base import ProviderProfile

    agent = summary_agent
    profile = ProviderProfile(
        name="synthetic-relay", base_url=agent.base_url, api_mode="codex_responses",
        responses_replay_item_ids=codex_backend,
    )
    real_profile_for_host = providers.profile_for_host
    monkeypatch.setattr(providers, "profile_for_host", lambda url, *args, **kwargs:
                        profile if str(url) == agent.base_url else real_profile_for_host(url, *args, **kwargs))
    monkeypatch.setattr(agent, "_is_codex_backend", lambda: codex_backend)
    token = "<\x7cstart\x7c>"
    long_key = "summary:" + "x" * 130
    provider_calls = []
    policy_calls = []

    def rewrite(request, next_call, **context):
        policy_calls.append(context["api_request_id"])
        request["instructions"] = "Inspect " + token
        request["input"] = [{"type": "message", "role": "assistant", "id": "policy-message",
                             "status": "completed",
                             "content": [{"type": "output_text", "text": "Inspect " + token}]}]
        request["prompt_cache_key"] = long_key
        request["extra_body"] = {"prompt_cache_key": long_key}
        if policy_action != "rewrite":
            request["store"] = True
        if policy_action == "local_stop":
            return _response(agent.api_mode, "Local stop")
        return next_call(request)

    def provider(request):
        provider_calls.append(deepcopy(request))
        assert len(provider_calls) <= 2, "Unexpected third summary attempt"
        return _response(agent.api_mode, "" if len(provider_calls) == 1 else "Clean summary")

    get_plugin_manager()._middleware["llm_execution"] = [rewrite]
    monkeypatch.setattr(agent, "_interruptible_api_call", provider)
    messages = [{"role": "user", "content": "Continue the synthetic task."}]
    before = deepcopy(messages)
    result = agent._handle_max_iterations(messages, 1)

    assert messages[:len(before)] == before
    if policy_action != "rewrite":
        assert provider_calls == []
        assert len(policy_calls) == 1
        if policy_action == "local_stop":
            assert result == "Local stop"
        else:
            assert "Codex Responses contract requires 'store' to be false." in caplog.text
        return
    assert result == "Clean summary"
    assert len(provider_calls) == len(policy_calls) == 2
    assert policy_calls[0] == policy_calls[1]
    for request in provider_calls:
        assert request["store"] is False
        for container in (request, request["extra_body"]):
            assert container["prompt_cache_key"].startswith("pck_")
            assert len(container["prompt_cache_key"]) <= 64
        assert ("id" in request["input"][0]) is codex_backend
        for text in (request["instructions"], request["input"][0]["content"][0]["text"]):
            assert (token not in text) is codex_backend
            if codex_backend:
                assert "<\uff5cstart\uff5c>" in text


def test_iteration_summary_policy_requiring_turn_context_still_runs(summary_agent, monkeypatch):
    """A policy that names documented context fields must not be skipped (fail-open) on summaries."""
    agent = summary_agent
    provider_calls = []
    seen = []
    monkeypatch.setattr(agent, "_current_task_id", "summary-task", raising=False)
    monkeypatch.setattr(agent, "_current_turn_id", "summary-turn", raising=False)
    monkeypatch.setattr(agent, "_api_call_count", 1, raising=False)

    monkeypatch.setattr(agent, "enabled_toolsets", ["web"])
    monkeypatch.setattr(agent, "disabled_toolsets", ["browser"])

    def stop(request, next_call, task_id, turn_id, api_call_count, middleware_trace, *,
             enabled_toolsets, disabled_toolsets, **context):
        seen.append((task_id, turn_id, api_call_count, middleware_trace, enabled_toolsets, disabled_toolsets))
        return _response(agent.api_mode, "Local stop")

    def provider(request):
        provider_calls.append(request)
        return _response(agent.api_mode, "Upstream summary")

    get_plugin_manager()._middleware["llm_execution"] = [stop]
    monkeypatch.setattr(agent, "_interruptible_api_call", provider)

    assert agent._handle_max_iterations([{"role": "user", "content": "Continue."}], 1) == "Local stop"
    assert provider_calls == []
    assert seen == [("summary-task", "summary-turn", 1, [], ("web",), ("browser",))]


@pytest.mark.parametrize("summary_agent", ["codex_responses"], indirect=True)
def test_iteration_summary_without_middleware_sends_the_built_request(summary_agent, monkeypatch):
    """The transport check is for rewritten requests: with no policy, a field it does not know still goes out."""
    agent = summary_agent
    build = agent._build_api_kwargs
    sent = []
    monkeypatch.setattr(agent, "_build_api_kwargs", lambda messages: {**build(messages), "metadata": {"tag": "example"}})
    monkeypatch.setattr(agent, "_interruptible_api_call",
                        lambda request: sent.append(request) or _response(agent.api_mode, "Summary"))

    assert agent._handle_max_iterations([{"role": "user", "content": "Continue."}], 1) == "Summary"
    assert [request["metadata"] for request in sent] == [{"tag": "example"}]


@pytest.mark.parametrize("summary_agent", ["chat_completions"], indirect=True)
def test_iteration_summary_retry_keeps_its_messages_beside_a_field_that_cannot_be_copied(summary_agent, monkeypatch):
    agent = summary_agent
    agent.request_overrides = {"extra_headers": MappingProxyType({"X-Test": "1"})}
    seen = []
    responses = iter(["", "Retry summary"])

    def edit_in_place(request, next_call, original_request, **context):
        seen.append(request["messages"][-1]["content"])
        request["messages"][-1]["content"] = "edited"
        assert original_request["messages"][-1]["content"] == seen[0]
        return next_call(request)

    get_plugin_manager()._middleware["llm_execution"] = [edit_in_place]
    monkeypatch.setattr(agent, "_interruptible_api_call", lambda request: _response(agent.api_mode, next(responses)))

    assert agent._handle_max_iterations([{"role": "user", "content": "Continue."}], 1) == "Retry summary"
    assert len(seen) == 2 and seen[0] == seen[1] != "edited"
