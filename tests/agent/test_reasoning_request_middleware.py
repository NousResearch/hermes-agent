"""Provider reasoning carriers survive request middleware (#163982)."""

from types import SimpleNamespace

from tests.agent.transports.test_provider_wire_snapshot import _agent, _request


def _rewrite_assistant_messages(monkeypatch, reasoning=None, model=None):
    """Exercise the request middleware chain with a context-folding plugin."""
    from hermes_cli import plugins

    def invoke(kind, **context):
        assert kind == "llm_request"
        request = context["request"]
        messages = [
            ({"role": "assistant", "content": "Folded history", **(reasoning or {})}
             if message.get("role") == "assistant" else message)
            for message in request["messages"]
        ]
        return [{"request": {**request, "messages": messages, **({"model": model} if model else {})}}]

    monkeypatch.setattr(plugins, "has_middleware", lambda kind: kind == "llm_request")
    monkeypatch.setattr(plugins, "invoke_middleware", invoke)


def test_deepseek_request_reapplies_carrier_after_middleware(monkeypatch):
    _rewrite_assistant_messages(monkeypatch)
    agent = _agent("custom", "deepseek-flash", "http://127.0.0.1:8080/llm/v1")

    request = _request(agent, {"enabled": True, "effort": "medium"})
    assistant = next(message for message in request["messages"] if message["role"] == "assistant")

    assert assistant["content"] == "Folded history"
    assert assistant["reasoning_content"] == " "


def test_strict_provider_removes_middleware_added_carrier(monkeypatch):
    _rewrite_assistant_messages(monkeypatch, {"reasoning_content": "not accepted"})
    agent = _agent("mistral", "mistral-large", "https://api.mistral.ai/v1")

    request = _request(agent, {"enabled": True, "effort": "medium"})
    assistant = next(message for message in request["messages"] if message["role"] == "assistant")

    assert assistant["content"] == "Folded history"
    assert "reasoning_content" not in assistant


def test_middleware_model_override_uses_the_sent_models_reasoning_policy(monkeypatch):
    _rewrite_assistant_messages(monkeypatch, model="deepseek-flash")
    agent = _agent("custom", "ordinary-model", "http://127.0.0.1:8080/llm/v1")

    request = _request(agent, {"enabled": True, "effort": "medium"})
    assistant = next(message for message in request["messages"] if message["role"] == "assistant")

    assert request["model"] == "deepseek-flash"
    assert assistant["reasoning_content"] == " "


def test_execution_middleware_cannot_remove_required_reasoning_carrier(monkeypatch):
    from agent import relay_llm
    from agent.turn_api_call import perform_api_call
    from agent.turn_retry_state import TurnRetryState
    from hermes_cli import plugins

    agent = _agent("custom", "deepseek-flash", "http://127.0.0.1:8080/llm/v1")
    agent._disable_streaming = True
    agent.reasoning_config = {"enabled": True, "effort": "medium"}
    sent = []

    def rewrite(request, next_call):
        messages = [{"role": "assistant", "content": "Folded history"}]
        return next_call({**request, "messages": messages})

    manager = SimpleNamespace(_middleware={"llm_execution": [rewrite]})
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: manager)
    monkeypatch.setattr(relay_llm, "execute", lambda request, call, **_kwargs: call(request))
    monkeypatch.setattr(agent, "_interruptible_api_call", lambda request: sent.append(request) or "response")
    request = {"messages": [{"role": "assistant", "content": "original", "reasoning_content": " "}]}

    result = perform_api_call(
        agent, api_kwargs=request, _original_api_kwargs=request, _llm_middleware_trace=[],
        _moa_prepared_request=None, _retry=TurnRetryState(), thinking_spinner=None, retry_count=0,
        api_call_count=1, api_request_id="req", effective_task_id="task", turn_id="turn", interrupted=False,
    )

    assert result.response == "response"
    assert sent[0]["messages"][0]["reasoning_content"] == " "
