"""Tests for the standalone Hermes REST API Python SDK (tools/hermes_client.py)."""

import io
import json
import urllib.error
from itertools import pairwise
from unittest.mock import patch

import pytest

from tools.hermes_client import HermesClient


class _FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self, size=-1):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _ChunkedResponse:
    """Return pre-chunked bytes (ignoring size) to exercise incremental decoding."""

    def __init__(self, chunks):
        self._chunks = list(chunks)

    def read(self, size=-1):
        return self._chunks.pop(0) if self._chunks else b""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _capture_urlopen(payload):
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        captured["timeout"] = timeout
        return _FakeResponse(payload)

    return captured, fake_urlopen


def _split_inside_multibyte(raw: bytes) -> list[bytes]:
    """Split SSE bytes through multibyte characters to prove incremental UTF-8 decoding."""
    e_byte = raw.index("é".encode()) + 1       # middle of 2-byte char
    emoji_byte = raw.index("🌍".encode()) + 2  # middle of 4-byte char
    points = sorted({0, e_byte, emoji_byte, len(raw)})
    return [raw[a:b] for a, b in pairwise(points) if raw[a:b]]


class TestHermesClientTransport:
    """Verify the SDK serializes request bodies and parses JSON responses."""

    def test_create_response_sends_json_body(self):
        client = HermesClient(base_url="http://test:8642", api_key="k")
        captured, fake_urlopen = _capture_urlopen({"id": "resp_1"})
        with patch("urllib.request.urlopen", fake_urlopen):
            result = client.create_response(model="m", input_data="hello")
        assert result == {"id": "resp_1"}
        req = captured["req"]
        assert req.full_url == "http://test:8642/v1/responses"
        assert req.get_method() == "POST"
        assert req.headers.get("Authorization") == "Bearer k"
        body = json.loads(req.data.decode("utf-8"))
        assert body == {"model": "m", "input": "hello", "stream": False}

    def test_create_run_returns_202_admission_envelope(self):
        client = HermesClient(base_url="http://test:8642")
        envelope = {"run_id": "run_1", "status": "started", "replayed": False}
        captured, fake_urlopen = _capture_urlopen(envelope)
        with patch("urllib.request.urlopen", fake_urlopen):
            result = client.create_run(model="m", input="data")
        assert result == envelope
        req = captured["req"]
        assert req.full_url == "http://test:8642/v1/runs"
        assert req.get_method() == "POST"
        body = json.loads(req.data.decode("utf-8"))
        assert body == {"model": "m", "input": "data"}

    def test_request_serializes_supported_json_kwarg(self):
        client = HermesClient(base_url="http://test:8642")
        captured, fake_urlopen = _capture_urlopen({})
        with patch("urllib.request.urlopen", fake_urlopen):
            client._request("POST", "/v1/chat/completions", _json={"a": 1})
        assert json.loads(captured["req"].data.decode("utf-8")) == {"a": 1}

    def test_request_serializes_empty_json_dict(self):
        """An explicit empty body must still be sent as ``{}``, not dropped."""
        client = HermesClient(base_url="http://test:8642")
        captured, fake_urlopen = _capture_urlopen({})
        with patch("urllib.request.urlopen", fake_urlopen):
            client._request("POST", "/v1/runs", _json={})
        assert captured["req"].data == b"{}"

    def test_chat_completions_uses_session_header(self):
        client = HermesClient(base_url="http://test:8642")
        captured, fake_urlopen = _capture_urlopen({"choices": []})
        with patch("urllib.request.urlopen", fake_urlopen):
            client.chat_completions(
                model="m", messages=[{"role": "user", "content": "hi"}], session_id="sess-1"
            )
        req = captured["req"]
        assert req.full_url == "http://test:8642/v1/chat/completions"
        assert req.headers.get("X-hermes-session-id") == "sess-1"
        body = json.loads(req.data.decode("utf-8"))
        assert body["model"] == "m" and body["messages"] == [{"role": "user", "content": "hi"}]

    def test_json_only_methods_reject_stream_flag(self):
        client = HermesClient(base_url="http://test:8642")
        with pytest.raises(ValueError, match="chat_completions_stream"):
            client.chat_completions(model="m", messages=[], stream=True)
        with pytest.raises(ValueError, match="responses_stream"):
            client.create_response(model="m", input_data="hi", stream=True)

    def test_list_runs_is_not_exposed(self):
        """The server has no GET /v1/runs collection route."""
        client = HermesClient(base_url="http://test:8642")
        assert not hasattr(client, "list_runs")

    def test_sdk_not_registered_as_model_tool(self):
        """The SDK is a standalone library, not a metadata-only model-facing tool."""
        import tools.registry as registry_mod
        from tools.registry import registry

        assert "tools.hermes_client" not in registry_mod._TOOL_MODULES
        assert registry.get_entry("hermes_client") is None

    def test_sdk_endpoints_exist_on_current_api_server(self):
        from scripts.gen_openapi import _extract_routes

        routes = {(r["method"], r["path"]) for r in _extract_routes()}
        expected = {
            ("GET", "/health"),
            ("GET", "/v1/models"),
            ("POST", "/v1/chat/completions"),
            ("POST", "/v1/responses"),
            ("GET", "/v1/responses/{response_id}"),
            ("DELETE", "/v1/responses/{response_id}"),
            ("POST", "/v1/runs"),
            ("GET", "/v1/runs/{run_id}"),
            ("POST", "/v1/runs/{run_id}/stop"),
        }
        assert expected <= routes, sorted(expected - routes)


class TestHermesClientStreaming:
    """SSE parsing keeps JSON and stream endpoints separate and preserves UTF-8."""

    def test_chat_stream_preserves_multibyte_utf8_split_across_reads(self):
        client = HermesClient(base_url="http://test:8642")
        raw = (
            b'data: {"id":"c1","object":"chat.completion.chunk","choices":'
            b'[{"index":0,"delta":{"content":"h\xc3\xa9llo "},"finish_reason":null}]}\n\n'
            b'event: hermes.tool.progress\ndata: {"tool":"terminal","status":"running"}\n\n'
            b'data: {"choices":[{"index":0,"delta":{"content":"\xf0\x9f\x8c\x8d"},"finish_reason":null}]}\n\n'
            b'data: [DONE]\n\n'
        )
        chunks = _split_inside_multibyte(raw)
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["req"] = req
            return _ChunkedResponse(chunks)

        with patch("urllib.request.urlopen", fake_urlopen):
            deltas = list(client.chat_completions_stream(
                model="m", messages=[{"role": "user", "content": "hi"}], session_id="sess-1",
            ))
        assert deltas == ["héllo ", "🌍"]
        req = captured["req"]
        assert req.headers.get("Accept") == "text/event-stream"
        assert req.headers.get("X-hermes-session-id") == "sess-1"
        assert json.loads(req.data.decode("utf-8"))["stream"] is True

    def test_chat_events_include_named_events_and_text_deltas(self):
        client = HermesClient(base_url="http://test:8642")
        raw = (
            b'event: hermes.tool.progress\ndata: {"tool":"terminal","status":"running"}\n\n'
            b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
            b'data: [DONE]\n\n'
        )

        def fake_urlopen(req, timeout=None):
            return _ChunkedResponse([raw])

        with patch("urllib.request.urlopen", fake_urlopen):
            events = list(client.chat_completions_events(model="m", messages=[]))
        assert [e["event"] for e in events] == ["hermes.tool.progress", None, None]
        assert events[0]["data"] == {"tool": "terminal", "status": "running"}
        assert events[1]["data"]["choices"][0]["delta"]["content"] == "ok"
        assert events[2]["data"] == "[DONE]"

    def test_responses_stream_returns_typed_sse_events_with_utf8(self):
        client = HermesClient(base_url="http://test:8642")
        raw = (
            b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_1"}}\n\n'
            b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta",'
            b'"delta":"caf\xc3\xa9 \xf0\x9f\x8c\x8d"}\n\n'
            b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_1"}}\n\n'
        )
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["req"] = req
            return _ChunkedResponse(_split_inside_multibyte(raw))

        with patch("urllib.request.urlopen", fake_urlopen):
            events = list(client.responses_stream(
                model="m", input_data="hi", instructions="be brief", session_id="sess-1",
            ))
        assert [e["event"] for e in events] == [
            "response.created", "response.output_text.delta", "response.completed",
        ]
        assert events[1]["data"]["delta"] == "café 🌍"
        req = captured["req"]
        assert req.full_url == "http://test:8642/v1/responses"
        assert req.headers.get("Accept") == "text/event-stream"
        assert req.headers.get("X-hermes-session-id") == "sess-1"
        body = json.loads(req.data.decode("utf-8"))
        assert body == {"model": "m", "input": "hi", "stream": True, "instructions": "be brief"}

    def test_streaming_http_error_responses(self):
        client = HermesClient(base_url="http://test:8642")
        error_body = b'{"error":{"message":"rate limited","type":"rate_limit_error"}}'

        def fake_urlopen(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests", {}, io.BytesIO(error_body),
            )

        with patch("urllib.request.urlopen", fake_urlopen):
            chat_chunks = list(client.chat_completions_stream(model="m", messages=[]))
            events = list(client.responses_stream(model="m", input_data="hi"))
        assert chat_chunks == ["Error: rate limited"]
        assert len(events) == 1
        assert events[0] == {
            "event": "error",
            "data": {"error": {"message": "rate limited", "type": "rate_limit_error"}},
            "id": None,
            "status": 429,
        }

    def test_streaming_connection_error_responses(self):
        client = HermesClient(base_url="http://test:8642")

        def fake_urlopen(req, timeout=None):
            raise urllib.error.URLError("connection refused")

        with patch("urllib.request.urlopen", fake_urlopen):
            chat_chunks = list(client.chat_completions_stream(model="m", messages=[]))
            events = list(client.responses_stream(model="m", input_data="hi"))
        assert chat_chunks == ["Error: connection refused"]
        assert events == [{
            "event": "error",
            "data": {"error": {"message": "connection refused", "type": "connection_error"}},
            "id": None,
            "status": None,
        }]

    def test_chat_stream_surfaces_sse_error_chunk(self):
        client = HermesClient(base_url="http://test:8642")
        raw = (
            b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"error"}],'
            b'"error":{"message":"upstream failed","type":"server_error"}}\n\n'
            b'data: [DONE]\n\n'
        )

        def fake_urlopen(req, timeout=None):
            return _ChunkedResponse([raw])

        with patch("urllib.request.urlopen", fake_urlopen):
            chunks = list(client.chat_completions_stream(model="m", messages=[]))
        assert chunks == ["Error: upstream failed"]
