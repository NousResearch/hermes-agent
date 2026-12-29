"""Regression tests for auxiliary extra_body reasoning conflicts with reasoning_config."""

import json
from unittest.mock import patch

import httpx
import openai
import pytest

import agent.auxiliary_client as aux
from agent.auxiliary_reasoning_floor import _FLOORED_ROUTES
from agent.title_generator import _TITLE_RESPONSE_FORMAT
from tests.fakes.gemini_profile import install_gemini_plugin


def _mock_nous_mandatory_caps(monkeypatch, model: str) -> None:
    monkeypatch.setattr(
        "hermes_cli.models_reasoning_caps.nous_model_reasoning_capabilities",
        lambda m: {"supports_reasoning": True, "supported_efforts": ["xhigh", "high", "medium", "low"], "mandatory": True}
        if m == model else None,
    )


def test_title_generation_on_mandatory_nous_model_drops_task_extra_body_reasoning_effort(monkeypatch):
    _mock_nous_mandatory_caps(monkeypatch, "google/gemini-4-neon")
    monkeypatch.setattr(
        aux, "_get_auxiliary_task_config",
        lambda _task: {"provider": "auto", "model": "", "extra_body": {"reasoning_effort": "xhigh"}},
    )

    extra_body = aux._get_task_extra_body("title_generation")
    extra_body["response_format"] = _TITLE_RESPONSE_FORMAT
    kwargs = aux._build_call_kwargs(
        provider="nous",
        model="google/gemini-4-neon",
        messages=[{"role": "user", "content": "Summarize this thread"}],
        max_tokens=512,
        temperature=None,
        timeout=30.0,
        extra_body=extra_body,
        reasoning_config={"enabled": False},
        base_url="https://inference-api.nousresearch.com/v1",
        task="title_generation",
    )

    assert "reasoning_effort" not in kwargs
    assert "reasoning_effort" not in kwargs["extra_body"]
    assert kwargs["extra_body"]["reasoning"] == {"enabled": True, "effort": "low"}
    assert kwargs["extra_body"]["response_format"] == _TITLE_RESPONSE_FORMAT

    sent_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "google/gemini-4-neon",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"title": "Thread Summary"}'}, "finish_reason": "stop"}],
        })

    client = openai.OpenAI(
        api_key="test-key",
        base_url="https://inference-api.nousresearch.com/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    client.chat.completions.create(**kwargs)

    assert len(sent_payloads) == 1
    body = sent_payloads[0]
    assert "reasoning_effort" not in body
    assert body["reasoning"] == {"enabled": True, "effort": "low"}


def test_disabled_caller_drops_extra_body_reasoning_keys_on_openrouter(monkeypatch):
    monkeypatch.setattr(
        aux, "_get_auxiliary_task_config",
        lambda _task: {
            "extra_body": {
                "reasoning_effort": "xhigh",
                "thinking": {"type": "enabled"},
                "metadata": {"source": "title"},
            },
        },
    )

    kwargs = aux._build_call_kwargs(
        provider="openrouter",
        model="deepseek/deepseek-v4.1-flash",
        messages=[{"role": "user", "content": "hi"}],
        extra_body=aux._get_task_extra_body("title_generation"),
        reasoning_config={"enabled": False},
        base_url="https://openrouter.ai/api/v1",
        task="title_generation",
    )

    assert "reasoning_effort" not in kwargs
    assert "reasoning_effort" not in kwargs["extra_body"]
    assert "thinking" not in kwargs["extra_body"]
    assert kwargs["extra_body"]["reasoning"] == {"enabled": False}
    assert kwargs["extra_body"]["metadata"] == {"source": "title"}


def test_disabled_caller_drops_extra_body_reasoning_effort_on_custom_profile(monkeypatch):
    monkeypatch.setattr(
        aux, "_get_auxiliary_task_config",
        lambda _task: {"extra_body": {"reasoning_effort": "xhigh", "metadata": {"tag": "keep"}}},
    )

    kwargs = aux._build_call_kwargs(
        provider="custom",
        model="gpt-5",
        messages=[{"role": "user", "content": "hi"}],
        extra_body=aux._get_task_extra_body("title_generation"),
        reasoning_config={"enabled": False},
        base_url="http://127.0.0.1:8000/v1",
        task="title_generation",
    )

    assert kwargs["reasoning_effort"] == "none"
    assert "reasoning_effort" not in kwargs["extra_body"]
    assert kwargs["extra_body"]["metadata"] == {"tag": "keep"}


def test_floored_custom_route_still_drops_caller_extra_body_reasoning(monkeypatch):
    key = ("127.0.0.1:8080", "my-floored-model")
    monkeypatch.setattr("agent.auxiliary_reasoning_floor._FLOORED_ROUTES", set(_FLOORED_ROUTES) | {key})

    kwargs = aux._build_call_kwargs(
        provider="custom",
        model="my-floored-model",
        messages=[{"role": "user", "content": "hi"}],
        extra_body={"reasoning": {"effort": "high"}, "reasoning_effort": "xhigh"},
        reasoning_config={"enabled": False},
        base_url="http://127.0.0.1:8080/v1",
        task="title_generation",
    )

    assert kwargs["reasoning_effort"] == "low"
    assert "extra_body" not in kwargs


@pytest.mark.parametrize(
    "provider,model,base_url,expected_top,expected_extra",
    [
        (
            "nous",
            "google/gemini-4-neon",
            "https://inference-api.nousresearch.com/v1",
            None,
            {"enabled": True, "effort": "medium"},
        ),
        (
            "custom",
            "gpt-5",
            "http://127.0.0.1:8000/v1",
            "medium",
            None,
        ),
        (
            "",
            "my-model",
            "https://llm.example.com/v1",
            None,
            {"enabled": True, "effort": "medium"},
        ),
        (
            "vertex",
            "google/gemini-3-flash",
            "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
            None,
            None,
        ),
    ],
    ids=["nous", "custom", "no-profile", "vertex"],
)
def test_explicit_enabled_reasoning_config_drops_conflicting_extra_body_reasoning_effort(
    monkeypatch, provider, model, base_url, expected_top, expected_extra,
):
    install_gemini_plugin(monkeypatch, "absent")  # a capable plugin moves Vertex Gemini to the native API
    kwargs = aux._build_call_kwargs(
        provider=provider,
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        extra_body={"reasoning_effort": "xhigh", "thinking": {"type": "enabled"}},
        reasoning_config={"enabled": True, "effort": "medium"},
        base_url=base_url,
        task="curator",
    )

    eb = kwargs.get("extra_body") or {}
    assert "reasoning_effort" not in eb
    assert "thinking" not in eb
    if expected_top is None:
        assert "reasoning_effort" not in kwargs
    else:
        assert kwargs["reasoning_effort"] == expected_top
    if expected_extra is None:
        assert "reasoning" not in eb
    else:
        assert eb["reasoning"] == expected_extra
    if provider == "vertex":
        assert "thinking_config" in eb["extra_body"]["google"]


def test_inherited_custom_endpoint_extra_body_reasoning_effort_does_not_conflict_with_title_disable():
    with patch(
        "agent.auxiliary_client._with_custom_endpoint_extra_body",
        side_effect=lambda eb, *_args: {**(eb or {}), "reasoning_effort": "xhigh"},
    ):
        kwargs = aux._build_call_kwargs(
            provider="openrouter",
            model="deepseek/deepseek-v4.1-flash",
            messages=[{"role": "user", "content": "hi"}],
            extra_body={"response_format": _TITLE_RESPONSE_FORMAT},
            reasoning_config={"enabled": False},
            base_url="https://openrouter.ai/api/v1",
            task="title_generation",
        )

    assert "reasoning_effort" not in kwargs
    assert "reasoning_effort" not in kwargs["extra_body"]
    assert kwargs["extra_body"]["reasoning"] == {"enabled": False}


def test_no_reasoning_config_preserves_explicit_extra_body_controls():
    nous_kwargs = aux._build_call_kwargs(
        provider="nous",
        model="google/gemini-4-neon",
        messages=[{"role": "user", "content": "hi"}],
        extra_body={"reasoning_effort": "xhigh"},
        reasoning_config=None,
        base_url="https://inference-api.nousresearch.com/v1",
        task="compression",
    )
    assert nous_kwargs["extra_body"]["reasoning_effort"] == "xhigh"
    assert "reasoning" not in nous_kwargs["extra_body"]

    deepseek_kwargs = aux._build_call_kwargs(
        provider="deepseek",
        model="deepseek-v4-flash",
        messages=[{"role": "user", "content": "hi"}],
        extra_body={"thinking": {"type": "disabled"}},
        reasoning_config=None,
        task="compression",
    )
    assert deepseek_kwargs["extra_body"]["thinking"] == {"type": "disabled"}
