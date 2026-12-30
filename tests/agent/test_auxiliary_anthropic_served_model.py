"""`_AnthropicCompletionsAdapter` reports the model the Messages API says served the call.

Auxiliary usage accounting prices `.model` off the response, so echoing the requested id
mis-bills every call where the server resolves an alias to a different snapshot (or an
Anthropic-compatible gateway reports another id). The chat-completions path already keeps
the served id; this pins the same rule on the anthropic_messages path.
"""

import types

import pytest

from agent import auxiliary_client as aux

_MISSING = object()


def _adapter_call(monkeypatch, response, requested="claude-requested"):
    monkeypatch.setattr(
        "agent.anthropic_adapter.create_anthropic_message",
        lambda client, api_kwargs, **_: response,
    )
    monkeypatch.setattr(
        "agent.transports.get_transport",
        lambda name: types.SimpleNamespace(
            normalize_response=lambda r, **_: types.SimpleNamespace(
                content="OK", tool_calls=None, reasoning=None, finish_reason="stop"
            )
        ),
    )
    adapter = aux._AnthropicCompletionsAdapter(object(), requested, base_url="http://h")
    return adapter.create(
        model=requested, messages=[{"role": "user", "content": "hi"}], max_tokens=8
    )


def test_served_model_replaces_the_requested_id(monkeypatch):
    out = _adapter_call(
        monkeypatch, types.SimpleNamespace(content=[], model="claude-served-snapshot")
    )

    assert out.model == "claude-served-snapshot"


@pytest.mark.parametrize("served", [_MISSING, None, ""])
def test_requested_id_survives_a_server_that_omits_the_model(monkeypatch, served):
    if served is _MISSING:
        response = types.SimpleNamespace(content=[])
    else:
        response = types.SimpleNamespace(content=[], model=served)

    out = _adapter_call(monkeypatch, response, requested="claude-requested")

    assert out.model == "claude-requested"


def test_accounting_chokepoint_sees_the_served_model(monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(
        "agent.aux_accounting.record_aux_usage",
        lambda response, task=None, **_: seen.update(
            model=str(getattr(response, "model", "") or "")
        ),
    )
    out = _adapter_call(
        monkeypatch, types.SimpleNamespace(content=[], model="claude-served-snapshot")
    )

    aux._validate_llm_response(out, task="title")

    assert seen["model"] == "claude-served-snapshot"
