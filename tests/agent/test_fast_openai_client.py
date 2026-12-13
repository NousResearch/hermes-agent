"""Behavior-contract tests for ``agent.fast_openai_client.FastOpenAIClient``."""

from __future__ import annotations

import json
import sys

import httpx
import openai
import pytest

from agent.fast_openai_client import FastOpenAIClient


def _mock_client(handler, **client_kwargs) -> FastOpenAIClient:
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return FastOpenAIClient(
        api_key=client_kwargs.pop("api_key", "sk-test"),
        base_url=client_kwargs.pop("base_url", "https://example.test/v1"),
        http_client=http_client,
        **client_kwargs,
    )


def test_streaming_sse_text_tool_calls_reasoning_and_comments():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["x_custom"] = request.headers.get("x-custom")
        seen["body"] = json.loads(request.content)
        chunks = [
            ": keepalive comment\n\n",
            "data: " + json.dumps({
                "id": "cmpl-1", "object": "chat.completion.chunk", "model": "gpt-4o",
                "choices": [{"index": 0, "delta": {
                    "role": "assistant", "content": "hi ", "reasoning_content": "think",
                    "reasoning_details": [{"type": "summary", "text": "t"}],
                }, "finish_reason": None}],
            }) + "\n\n",
            "data: " + json.dumps({
                "id": "cmpl-1", "object": "chat.completion.chunk", "model": "gpt-4o",
                "choices": [{"index": 0, "delta": {
                    "tool_calls": [{
                        "index": 0, "id": "call_1", "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"a"}'},
                        "extra_content": {"google": {"thought_signature": "sig123"}},
                    }],
                }, "finish_reason": "tool_calls"}],
                "usage": {
                    "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                    "prompt_tokens_details": {"cached_tokens": 4},
                },
            }) + "\n\n",
            "data: [DONE]\n\n",
        ]
        return httpx.Response(
            200, headers={"content-type": "text/event-stream", "x-ratelimit-remaining": "42"},
            content="".join(chunks).encode("utf-8"),
        )

    client = _mock_client(handler, default_headers={"X-Custom": "from-default", "X-Drop": "gone"})
    try:
        stream = client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "hi"}], stream=True,
            extra_headers={"x-custom": "from-extra", "x-drop": None},
            extra_query={"api-version": "2025"},
            extra_body={"provider": {"sort": "latency"}},
        )
        assert stream.response.headers["x-ratelimit-remaining"] == "42"
        items = list(stream)
        assert len(items) == 2
        assert items[0].choices[0].delta.content == "hi "
        assert items[0].choices[0].delta.reasoning_content == "think"
        assert items[0].choices[0].delta.model_extra["reasoning_details"] == [{"type": "summary", "text": "t"}]
        tc = items[1].choices[0].delta.tool_calls[0]
        assert tc.id == "call_1"
        assert tc.function.name == "read_file"
        assert isinstance(tc.extra_content, dict)
        assert tc.extra_content == {"google": {"thought_signature": "sig123"}}
        assert items[1].usage.prompt_tokens_details.cached_tokens == 4
        assert items[1].model_dump()["id"] == "cmpl-1"
        assert seen["url"] == "https://example.test/v1/chat/completions?api-version=2025"
        assert seen["auth"] == "Bearer sk-test"
        assert seen["x_custom"] == "from-extra"
        assert seen["body"]["provider"] == {"sort": "latency"}
    finally:
        client.close()
    assert client.is_closed()


def test_non_streaming_and_with_raw_response_and_callable_api_key():
    calls = 0

    def token_provider() -> str:
        nonlocal calls
        calls += 1
        return f"tok-{calls}"

    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        return httpx.Response(
            200, headers={"x-nous-credits-remaining": "99"},
            json={
                "id": "cmpl-2", "object": "chat.completion", "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        )

    client = _mock_client(handler, api_key=token_provider)
    try:
        assert calls == 0  # callable api_key is never invoked at init
        resp = client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "ping"}])
        assert resp.choices[0].message.content == "pong"
        assert resp.usage.total_tokens == 6

        raw = client.chat.completions.with_raw_response.create(
            model="gpt-4o", messages=[{"role": "user", "content": "ping2"}],
        )
        assert raw.headers["x-nous-credits-remaining"] == "99"
        assert raw.parse().choices[0].message.content == "pong"
        assert seen_auth == ["Bearer tok-1", "Bearer tok-2"]
    finally:
        client.close()


@pytest.mark.parametrize("status,exc_type", [
    (400, openai.BadRequestError),
    (401, openai.AuthenticationError),
    (429, openai.RateLimitError),
    (500, openai.InternalServerError),
])
def test_http_errors_raise_genuine_openai_exceptions(status, exc_type):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={"error": {"message": f"boom-{status}", "type": "invalid_request_error", "code": "ctx_exceeded", "param": "messages"}},
        )

    client = _mock_client(handler)
    try:
        with pytest.raises(exc_type) as exc_info:
            client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "x"}])
        assert exc_info.value.status_code == status
        assert exc_info.value.body["message"] == f"boom-{status}"
        assert exc_info.value.type == "invalid_request_error"
        assert exc_info.value.code == "ctx_exceeded"
        assert exc_info.value.param == "messages"
    finally:
        client.close()


@pytest.mark.parametrize("stream", [False, True])
def test_unfollowed_redirect_raises_status_error_and_closes_response(stream):
    response = httpx.Response(307, headers={"Location": "https://example.test/next"})
    with _mock_client(lambda _: response) as client:
        with pytest.raises(openai.APIStatusError) as error:
            client.chat.completions.create(model="gpt-4o", messages=[], stream=stream)
        assert error.value.status_code == 307
        assert error.value.response is response and response.is_closed


@pytest.mark.parametrize("newline", ["\r\n", "\n", "\r"])
def test_sse_preserves_unicode_separators_across_network_chunks(newline):
    text = "one\u2028two\u2029three\u0085four"
    data = json.dumps({"choices": [{"delta": {"content": text}}]}, ensure_ascii=False)
    wire = f"data: {data}{newline * 2}data: [DONE]{newline * 2}".encode()
    response = httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=(wire[i:i+1] for i in range(len(wire))))
    with _mock_client(lambda _: response) as client:
        chunks = client.chat.completions.create(model="gpt-4o", messages=[], stream=True)
        assert [chunk.choices[0].delta.content for chunk in chunks] == [text]
        assert response.is_closed


def test_openai_routing_headers_capture_environment_with_explicit_overrides(monkeypatch):
    seen = []

    def handler(request):
        seen.append((request.headers.get("OpenAI-Organization"), request.headers.get("OpenAI-Project")))
        return httpx.Response(200, json={"choices": []})

    monkeypatch.setenv("OPENAI_ORG_ID", "org-test")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-test")
    with _mock_client(handler) as default, _mock_client(handler, organization="org-explicit") as custom:
        monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-later")
        for client in (default, custom):
            client.chat.completions.create(model="gpt-4o", messages=[])
    assert seen == [("org-test", "proj-test"), ("org-explicit", "proj-test")]


def test_routing_header_spelling_matches_sdk_on_overrides():
    seen = []

    def handler(request):
        seen.append(request.headers.get_list("OpenAI-Project"))
        return httpx.Response(200, json={"choices": []})

    with _mock_client(handler, project="proj-default") as client:
        for key in ("OpenAI-Project", "openai-project"):
            client.chat.completions.create(model="gpt-4o", messages=[], extra_headers={key: "proj-request"})
        client.chat.completions.create(model="gpt-4o", messages=[], extra_headers={"openai-project": None})
    assert seen == [["proj-request"], ["proj-default", "proj-request"], []]


def test_routing_headers_respect_active_profile_on_chat_and_sdk_fallback(monkeypatch):
    from agent import secret_scope

    seen = []

    def handler(request):
        seen.append((request.headers.get("OpenAI-Organization"), request.headers.get("OpenAI-Project")))
        return httpx.Response(200, json={"choices": [], "data": []})

    monkeypatch.setenv("OPENAI_PROJECT_ID", "launch-project")
    multiplex = secret_scope.set_multiplex_context(True)
    scope = secret_scope.set_secret_scope({"OPENAI_ORG_ID": "profile-org"})
    try:
        with _mock_client(handler) as client:
            client.chat.completions.create(model="gpt-4o", messages=[])
            client.models.list()
    finally:
        secret_scope.reset_secret_scope(scope)
        secret_scope.reset_multiplex_context(multiplex)
    assert seen == [("profile-org", None), ("profile-org", None)]


def test_sse_mid_stream_error_raises_openai_api_error():
    def handler(_request: httpx.Request) -> httpx.Response:
        payload = 'data: {"error":{"message":"Network connection lost.","code":502}}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=payload.encode("utf-8"))

    client = _mock_client(handler)
    try:
        stream = client.chat.completions.create(model="gpt-4o", messages=[], stream=True)
        with pytest.raises(openai.APIError) as exc_info:
            list(stream)
        assert exc_info.value.message == "Network connection lost."
        assert exc_info.value.body == {"message": "Network connection lost.", "code": 502}
    finally:
        client.close()


@pytest.mark.parametrize("sse_frame", ["event: ping\n\n", "id: 1\n\n"])
def test_sse_contentless_frames_raise_json_decode_error_matching_sdk(sse_frame):
    client = _mock_client(
        lambda _req: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_frame.encode("utf-8"))
    )
    try:
        stream = client.chat.completions.create(model="gpt-4o", messages=[], stream=True)
        with pytest.raises(json.JSONDecodeError) as exc_info:
            list(stream)
        assert exc_info.value.doc == ""
    finally:
        client.close()


@pytest.mark.parametrize("body", [b"", b'{"id": "1"', b"<html>proxy</html>"])
def test_malformed_json_content_type_200_raises_json_decode_error(body):
    client = _mock_client(
        lambda _req: httpx.Response(200, headers={"content-type": "application/json; charset=utf-8"}, content=body)
    )
    try:
        with pytest.raises(json.JSONDecodeError):
            client.chat.completions.create(model="gpt-4o", messages=[])
    finally:
        client.close()


def test_non_json_and_non_mapping_200_return_raw_and_headers_query_sdk_parity(monkeypatch):
    seen_headers: list[dict[str, str]] = []
    seen_urls: list[str] = []
    responses = [
        httpx.Response(200, content=b"<html>proxy error</html>", headers={"content-type": "text/html"}),
        httpx.Response(200, json=[1, 2, 3]),
        httpx.Response(
            200,
            json={
                "id": "cmpl-3", "object": "chat.completion", "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok", "refusal": None}, "finish_reason": "stop"}],
            },
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        seen_urls.append(str(request.url))
        return responses.pop(0)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    client = _mock_client(handler, api_key=None, default_query={"keep": "1", "drop": "2"})
    try:
        assert client.chat.completions.create(
            model="gpt-4o", messages=[], extra_query={"drop": openai.Omit()},
        ) == "<html>proxy error</html>"
        assert client.chat.completions.create(model="gpt-4o", messages=[]) == [1, 2, 3]
        resp = client.chat.completions.create(model="gpt-4o", messages=[])

        assert seen_headers[0]["authorization"] == "Bearer sk-from-env"
        assert seen_headers[0]["user-agent"].startswith("OpenAI/Python")
        assert seen_urls[0].endswith("/chat/completions?keep=1")

        # _WireModel parity: model_extra defaults to {}, nested mutation persists, deep exclude_none dump.
        assert resp.model_extra == {}
        resp.choices[0].message.content = "mutated"
        assert resp.choices[0].message.content == "mutated"
        dumped = resp.model_dump(exclude_none=True)
        assert dumped["choices"][0]["message"] == {"role": "assistant", "content": "mutated"}
        dumped["choices"][0]["message"]["content"] = "caller-only"
        assert resp.choices[0].message.content == "mutated"

        # _Completions delegates unknown SDK methods (e.g. with_streaming_response) and rejects bogus attrs.
        assert client.chat.completions.with_streaming_response is not None
        with pytest.raises(AttributeError):
            _ = client.chat.completions.not_a_real_openai_method

        # Rotating api_key after SDK materialization updates _sdk_client.api_key too.
        client.api_key = "sk-rotated"
        assert client._sdk_client.api_key == "sk-rotated"
    finally:
        client.close()


def test_transport_errors_raise_genuine_openai_exceptions():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def conn_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    c1 = _mock_client(timeout_handler)
    c2 = _mock_client(conn_handler)
    try:
        with pytest.raises(openai.APITimeoutError):
            c1.chat.completions.create(model="gpt-4o", messages=[])
        with pytest.raises(openai.APIConnectionError):
            c2.chat.completions.create(model="gpt-4o", messages=[])
    finally:
        c1.close()
        c2.close()


def test_non_sdk_attribute_probes_do_not_materialize_sdk():
    client = _mock_client(lambda req: httpx.Response(200, json={}))
    try:
        assert getattr(client, "consume_reference_usage", None) is None
        assert getattr(client, "last_aggregator_slot", None) is None
        assert client._sdk_client is None
        # Accessing a genuine OpenAI SDK resource lazily materializes OpenAI.
        assert client.models is not None
        assert isinstance(client._sdk_client, openai.OpenAI)
    finally:
        client.close()


def test_create_openai_or_fast_client_respects_patch_and_mode(monkeypatch):
    from agent import process_bootstrap

    c_fast = process_bootstrap.create_openai_or_fast_client(
        "chat_completions", api_key="k", base_url="https://example.test/v1",
    )
    assert isinstance(c_fast, FastOpenAIClient)
    c_fast.close()

    # Patched OpenAI symbol bypasses FastOpenAIClient.
    sentinel = object()
    monkeypatch.setattr(process_bootstrap, "OpenAI", lambda **_kw: sentinel)
    assert process_bootstrap.create_openai_or_fast_client(
        "chat_completions", api_key="k", base_url="https://example.test/v1",
    ) is sentinel
    monkeypatch.undo()

    # Non-chat_completions mode (or None) keeps real OpenAI SDK.
    c_resp = process_bootstrap.create_openai_or_fast_client(
        "codex_responses", api_key="k", base_url="https://example.test/v1",
    )
    assert isinstance(c_resp, openai.OpenAI)
    c_resp.close()
