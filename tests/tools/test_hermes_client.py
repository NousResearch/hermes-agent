"""Tests for the Hermes REST API Python SDK (tools/hermes_client.py)."""

import json
from unittest.mock import patch

from tools.hermes_client import HERMES_CLIENT_SCHEMA, HermesClient


class _FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _capture_urlopen(monkeypatch_or_patch, payload):
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        captured["timeout"] = timeout
        return _FakeResponse(payload)

    return captured, fake_urlopen


class TestHermesClientTransport:
    """Verify the SDK serializes request bodies through the real transport."""

    def test_create_response_sends_json_body(self):
        client = HermesClient(base_url="http://test:8642", api_key="k")
        captured, fake_urlopen = _capture_urlopen(None, {"id": "resp_1"})
        with patch("urllib.request.urlopen", fake_urlopen):
            result = client.create_response(model="m", input_data="hello")
        assert result == {"id": "resp_1"}
        req = captured["req"]
        assert req.full_url == "http://test:8642/v1/responses"
        assert req.get_method() == "POST"
        assert req.headers.get("Authorization") == "Bearer k"
        body = json.loads(req.data.decode("utf-8"))
        assert body == {"model": "m", "input": "hello", "stream": False}

    def test_create_run_sends_json_body(self):
        client = HermesClient(base_url="http://test:8642")
        captured, fake_urlopen = _capture_urlopen(None, {"id": "run_1"})
        with patch("urllib.request.urlopen", fake_urlopen):
            result = client.create_run(model="m", input="data")
        assert result == {"id": "run_1"}
        req = captured["req"]
        assert req.full_url == "http://test:8642/v1/runs"
        assert req.get_method() == "POST"
        body = json.loads(req.data.decode("utf-8"))
        assert body == {"model": "m", "input": "data"}

    def test_request_serializes_supported_json_kwarg(self):
        client = HermesClient(base_url="http://test:8642")
        captured, fake_urlopen = _capture_urlopen(None, {})
        with patch("urllib.request.urlopen", fake_urlopen):
            client._request("POST", "/v1/chat/completions", _json={"a": 1})
        assert json.loads(captured["req"].data.decode("utf-8")) == {"a": 1}

    def test_request_serializes_empty_json_dict(self):
        """An explicit empty body must still be sent as ``{}``, not dropped."""
        client = HermesClient(base_url="http://test:8642")
        captured, fake_urlopen = _capture_urlopen(None, {})
        with patch("urllib.request.urlopen", fake_urlopen):
            client._request("POST", "/v1/runs", _json={})
        assert captured["req"].data == b"{}"

    def test_chat_completions_uses_session_header(self):
        client = HermesClient(base_url="http://test:8642")
        captured, fake_urlopen = _capture_urlopen(None, {"choices": []})
        with patch("urllib.request.urlopen", fake_urlopen):
            client.chat_completions(
                model="m", messages=[{"role": "user", "content": "hi"}], session_id="sess-1"
            )
        req = captured["req"]
        assert req.full_url == "http://test:8642/v1/chat/completions"
        assert req.headers.get("X-hermes-session-id") == "sess-1"
        body = json.loads(req.data.decode("utf-8"))
        assert body["model"] == "m" and body["messages"] == [{"role": "user", "content": "hi"}]

    def test_list_runs_is_not_exposed(self):
        """The server has no GET /v1/runs collection route."""
        client = HermesClient(base_url="http://test:8642")
        assert not hasattr(client, "list_runs")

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


class TestHermesClientSchema:
    def test_schema_has_required_fields(self):
        assert HERMES_CLIENT_SCHEMA["name"] == "hermes_client"
        props = HERMES_CLIENT_SCHEMA["parameters"]["properties"]
        assert "base_url" in props
        assert "api_key" in props
