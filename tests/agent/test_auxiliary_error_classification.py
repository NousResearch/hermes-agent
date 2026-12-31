"""Auxiliary error classification shares the main classifier's billing table and labels quarantines truthfully.

Invariants for #107166 (OpenRouter org "Budget limit exceeded" 403 must be a payment error for the aux
ladder, like the main loop), #64144 (an unhealthy mark for absent credentials must not claim a payment
error), and #108349 (a vision fallback never lands on a text-only main model; an upstream-capacity 429
never benches the credential pool).
"""
import asyncio
import json
import logging

import httpx
import pytest

from agent import auxiliary_client as ac
from agent import auxiliary_error_policy as aux_errors
from agent.error_classifier import FailoverReason, classify_api_error
from hermes_cli.config import get_config_path


class _Err(Exception):
    def __init__(self, msg, status):
        super().__init__(msg)
        self.status_code = status


@pytest.mark.parametrize("body", [
    "Error code: 403 - {'error': {'message': 'Budget limit exceeded (monthly limit). Contact your org admin.', 'code': 403}}",
    "Error code: 403 - {'error': {'message': 'Key limit exceeded (total limit). Contact your org admin.', 'code': 403}}",
])
def test_openrouter_limit_403_is_billing_for_main_loop_and_aux_ladder(body):
    exc = _Err(body, 403)
    assert classify_api_error(exc).reason is FailoverReason.billing
    # The aux ladder decides from the same verdict (one classifier, no drift).
    verdict = aux_errors.classify_attempt(exc, "openrouter")
    assert aux_errors.benches_provider(verdict)
    assert aux_errors.fallback_label(aux_errors.Failure(exc, verdict)) == aux_errors.PAYMENT_ERROR


def test_absent_credentials_quarantine_is_debug_and_names_the_real_reason(caplog):
    ac._reset_aux_unhealthy_cache()
    with caplog.at_level(logging.DEBUG, logger="agent.auxiliary_client"):
        ac._mark_provider_unhealthy("openrouter", ttl=60, reason="OPENROUTER_API_KEY not set", level=logging.DEBUG)
        ac._log_skip_unhealthy("openrouter", "title_generation")
        ac._mark_provider_unhealthy("nous")  # confirmed 402 path keeps the payment wording at WARNING
    marks = [r for r in caplog.records if "marking" in r.getMessage()]
    assert [(r.levelno, "payment" in r.getMessage()) for r in marks] == [(logging.DEBUG, False), (logging.WARNING, True)]
    assert "OPENROUTER_API_KEY not set" in marks[0].getMessage()
    skip = next(r for r in caplog.records if "skipping" in r.getMessage())
    assert "OPENROUTER_API_KEY not set" in skip.getMessage() and "payment" not in skip.getMessage()
    ac._reset_aux_unhealthy_cache()


@pytest.mark.parametrize("task", ["vision", "ocr"])
def test_image_fallback_skips_text_only_main_model(monkeypatch, task):
    monkeypatch.setattr(ac, "_read_main_provider", lambda: "zai")
    monkeypatch.setattr(ac, "_read_main_model", lambda: "glm-5.3")
    monkeypatch.setattr(ac, "_main_model_supports_vision", lambda provider, model: False)
    monkeypatch.setattr(ac, "resolve_provider_client", lambda **kw: pytest.fail("must not build a client for a text-only model"))
    assert ac._try_main_agent_model_fallback("nous", task, reason="rate limit") == (None, None, "")


def _mock_ocr_transport(monkeypatch, handle):
    def wire(base_url, *, async_mode=False):
        client = httpx.AsyncClient if async_mode else httpx.Client
        return {"http_client": client(transport=httpx.MockTransport(handle))}

    monkeypatch.setattr(ac, "_openai_http_client_kwargs", wire)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("primary", ["runtime-error", "missing-credentials", "text-only-main"])
def test_ocr_uses_configured_image_fallback(monkeypatch, is_async, primary):
    main = {"provider": "custom", "default": "text-only", "base_url": "https://main.example/v1"}
    ocr = {"model": "primary-ocr", "fallback_chain": [
        {"provider": "custom", "model": "fallback-ocr", "base_url": "https://fallback.example/v1"},
    ]}
    if primary == "runtime-error":
        ocr.update(provider="custom", base_url="https://primary.example/v1", api_key="test-primary")
    elif primary == "missing-credentials":
        ocr.update(provider="openrouter")
    get_config_path().write_text(json.dumps({"model": main, "auxiliary": {
        "ocr": ocr, "stream_only_base_urls": ["fallback.example"] if primary == "runtime-error" else [],
    }}))
    monkeypatch.setattr(ac, "_main_model_supports_vision", lambda provider, model: model == "fallback-ocr")
    fallback_builds = []

    def route_headers(base_url, provider, *, is_vision=False):
        if "fallback.example" in base_url and not ac._aux_probe_active():
            fallback_builds.append(is_vision)
        return {"X-OCR-Image-Route": "true" if is_vision else "false"}

    monkeypatch.setattr(ac, "_route_client_headers", route_headers)

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}}
    messages = [{"role": "user", "content": [{"type": "text", "text": "Transcribe"}, image]}]
    sent = []

    def handle(request):
        body = json.loads(request.content)
        sent.append((request.url.host, body["model"], request.headers["X-OCR-Image-Route"]))
        assert body["messages"][0]["content"][-1] == image
        if request.url.host != "fallback.example":
            return httpx.Response(402, json={"error": {"message": "Payment Required"}})
        if primary == "runtime-error":
            assert body.get("stream") is True
            chunk = {"id": "ocr", "object": "chat.completion.chunk", "created": 0, "model": "fallback-ocr",
                     "choices": [{"index": 0, "finish_reason": "stop", "delta": {"content": [
                         {"type": "thinking", "text": "Private reasoning"},
                         {"type": "text", "text": "Sample transcript"},
                     ]}}]}
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={
            "id": "ocr", "object": "chat.completion", "created": 0, "model": "fallback-ocr",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "Sample transcript",
            }}],
        })

    _mock_ocr_transport(monkeypatch, handle)
    assert ac.check_ocr_auxiliary_available()
    assert sent == []
    route = {}
    kwargs = {"task": "ocr", "messages": messages, "route_info": route}
    response = asyncio.run(ac.async_call_llm(**kwargs)) if is_async else ac.call_llm(**kwargs)

    expected = [("primary.example", "primary-ocr", "true")] if primary == "runtime-error" else []
    assert sent == [*expected, ("fallback.example", "fallback-ocr", "true")]
    assert fallback_builds == ([True, True] if is_async else [True])
    assert response.choices[0].message.content == "Sample transcript"
    if primary == "runtime-error":
        assert response.choices[0].message.reasoning == "Private reasoning"
    assert route["model"] == "fallback-ocr"


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("fallback", [False, True], ids=["primary", "fallback"])
def test_ocr_rejects_xai_reasoning_channel_answer(monkeypatch, is_async, fallback):
    xai = {"provider": "custom", "base_url": "https://api.x.ai/v1", "api_key": "test",
           "model": "grok-4.20", "api_mode": "codex_responses"}
    ocr = {"provider": "custom", "base_url": "https://primary.example/v1", "api_key": "test",
           "model": "primary-ocr", "fallback_chain": [xai]} if fallback else xai
    get_config_path().write_text(json.dumps({"auxiliary": {"ocr": ocr}}))
    monkeypatch.setattr(ac, "_main_model_supports_vision", lambda provider, model: model == "grok-4.20")
    sent = []

    def handle(request):
        sent.append(request.url.host)
        if request.url.host == "primary.example":
            return httpx.Response(402, json={"error": {"message": "Payment Required"}})
        assert request.url.path == "/v1/responses"
        item = {"type": "reasoning", "id": "rs_1", "summary": [
            {"type": "summary_text", "text": "private <response>invented transcript</response>"},
        ]}
        events = [
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": {"status": "completed", "output": [item]}},
        ]
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content="".join(f"data: {json.dumps(event)}\n\n" for event in events))

    _mock_ocr_transport(monkeypatch, handle)
    kwargs = {"task": "ocr", "messages": [{"role": "user", "content": "Transcribe"}]}
    response = asyncio.run(ac.async_call_llm(**kwargs)) if is_async else ac.call_llm(**kwargs)
    assert sent == (["primary.example", "api.x.ai"] if fallback else ["api.x.ai"])
    assert ac.extract_visible_content(response) == ""
    assert response.choices[0].finish_reason == "length"


@pytest.mark.parametrize("provider", [None, "auto", "main", "custom"])
def test_ocr_routes_to_local_configured_endpoint(monkeypatch, provider):
    main = {"provider": "custom", "default": "chat-model", "base_url": "http://127.0.0.1:9001/v1"}
    ocr = {"model": "ocr-model"}
    if provider in (None, "auto"):
        main["base_url"] = "https://main.example/v1"
        ocr["base_url"] = "http://127.0.0.1:9001/v1"
    if provider is not None:
        ocr["provider"] = provider
    get_config_path().write_text(json.dumps({"model": main, "auxiliary": {"ocr": ocr}}))
    monkeypatch.setattr(ac, "_main_model_supports_vision", lambda *_args: True)
    probes, sent = [], []

    def route_headers(base_url, provider, *, is_vision=False):
        if ac._aux_probe_active():
            probes.append((httpx.URL(base_url).host, is_vision))
        return {"X-OCR-Image-Route": "true" if is_vision else "false"}

    monkeypatch.setattr(ac, "_route_client_headers", route_headers)

    def handle(request):
        model = json.loads(request.content)["model"]
        sent.append((request.url.host, request.url.path, model, request.headers.get("X-OCR-Image-Route")))
        return httpx.Response(200, json={
            "id": "ocr", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "Sample transcript",
            }}],
        })

    _mock_ocr_transport(monkeypatch, handle)
    available = ac.check_ocr_auxiliary_available()
    assert sent == []
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}}
    response = asyncio.run(ac.async_call_llm(task="ocr", messages=[{"role": "user", "content": [image]}]))

    assert sent == [("127.0.0.1", "/v1/chat/completions", "ocr-model", "true")]
    assert response.choices[0].message.content == "Sample transcript"
    assert available
    assert probes == [("127.0.0.1", True)]


@pytest.mark.parametrize("body, benches_pool", [
    ("Error code: 429 - {'status': 429, 'message': \"The requested model is temporarily at capacity upstream. "
     "This is not your API key's rate limit — please retry shortly.\"}", False),
    ("Error code: 429 - {'error': {'message': 'Rate limit exceeded for this API key', 'code': 429}}", True),
])
def test_upstream_capacity_429_is_not_a_credential_to_bench(monkeypatch, body, benches_pool):
    exc = _Err(body, 429)
    assert classify_api_error(exc).reason is (
        FailoverReason.rate_limit if benches_pool else FailoverReason.overloaded)
    assert classify_api_error(exc).should_rotate_credential is benches_pool

    # The verdict is only half the contract: _recover_provider_pool must not bench a credential
    # for an upstream-capacity 429, while a real per-key rate limit still rotates the pool.
    class _StubPool:
        def __init__(self):
            self.rotate_calls = []

        def has_credentials(self):
            return True

        def try_refresh_current(self):
            return None

        def mark_exhausted_and_rotate(self, **kwargs):
            self.rotate_calls.append(kwargs)
            return object()  # a next entry exists

    pool = _StubPool()
    monkeypatch.setattr(ac, "load_pool", lambda provider: pool)
    monkeypatch.setattr(ac, "_evict_cached_clients", lambda provider: None)
    recovered = ac._recover_provider_pool("openrouter", exc, failed_api_key="sk-failed")
    assert recovered is benches_pool
    assert len(pool.rotate_calls) == (1 if benches_pool else 0)
    if benches_pool:
        assert pool.rotate_calls[0]["status_code"] == 429
        assert pool.rotate_calls[0]["api_key_hint"] == "sk-failed"
