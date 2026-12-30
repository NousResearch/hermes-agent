"""Explicit unsettled request outcomes must never grant replay authority.

A request may have been accepted even though its result was not confirmed. A
structured outcome code differs from an ordinary timeout or provider refusal.
"""
import asyncio
from contextlib import contextmanager
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import openai
import pytest

from agent.auxiliary_error_policy import (
    Failure, benches_provider, ladder_accepts, resend_cannot_help, stream_negotiation_reraises,
)
from agent.error_classifier import FailoverReason, classify_api_error
from agent.kanban_turn_recovery import should_recover_turn
from hermes_cli.turn_exit import turn_exit_code


@pytest.mark.parametrize("status", [None, 409, 429, 502])
@pytest.mark.parametrize("envelope", [False, True], ids=["plain", "failure-envelope"])
@pytest.mark.parametrize("code", [
    "provider_outcome_unknown", "thread_outcome_unknown",
    "upstream_teardown_unconfirmed", "tool_call_unconfirmed", "turn_unsettled",
])
def test_explicit_unknown_outcome_stops_recovery(status, envelope, code):
    request = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")
    detail = {"code": code, "message": "Request accepted; outcome not confirmed."}
    body = {"success": False, "data": {"error": detail}} if envelope else {"error": detail}
    if status is None:
        error = openai.APIError(detail["message"], request, body=body if envelope else detail)
    else:
        error = openai.APIStatusError(detail["message"], response=httpx.Response(
            status, request=request, json=body), body=body)
    verdict = classify_api_error(error, provider="custom")
    assert verdict.reason.value == "provider_outcome_unknown"
    assert not verdict.retryable
    assert not verdict.should_fallback
    assert not verdict.should_rotate_credential
    assert not verdict.should_compress
    assert resend_cannot_help(verdict)
    assert not benches_provider(verdict)
    assert stream_negotiation_reraises(verdict)
    assert not ladder_accepts(Failure(error, verdict), rung_spent=True)


@pytest.mark.parametrize("body", [
    {"error": {"code": "upstream_error", "message": "provider_outcome_unknown"}},
    {"error": {"message": '{"code": "provider_outcome_unknown"}'}},
    {"error": {"code": "turn_timeout", "message": "timeout"}},
    {"error": {"code": "upstream_http_error", "message": "generic 502"}},
    {"success": True, "data": {"error": {"code": "thread_outcome_unknown"}}},
    {"success": False, "data": {"error": {"code": "upstream_error", "message": "thread_outcome_unknown"}}},
])
def test_ordinary_server_errors_do_not_assert_unknown_outcome(body):
    request = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")
    error = openai.APIStatusError("backend failure", response=httpx.Response(
        502, request=request, json=body), body=body)
    verdict = classify_api_error(error, provider="custom")
    assert verdict.reason is FailoverReason.server_error
    assert verdict.retryable


def test_unknown_outcome_worker_stops_without_in_place_retry(monkeypatch):
    from hermes_cli.kanban_db import KANBAN_TERMINAL_PROVIDER_EXIT_CODE
    monkeypatch.setenv("HERMES_KANBAN_TURN_RECOVERY", "3")
    result = {"failed": True, "failure_reason": "provider_outcome_unknown", "failure_retryable": False}
    assert not should_recover_turn(result, attempt=0, task_id="worker-fixture")
    assert turn_exit_code(result, kanban_worker=True) == KANBAN_TERMINAL_PROVIDER_EXIT_CODE
    assert turn_exit_code(result, kanban_worker=False) == 1
    assert not should_recover_turn({**result, "failure_retryable": True}, attempt=0, task_id="worker-fixture")


@contextmanager
def _unsettled_endpoint(mode):
    sent = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
            if not self.path.endswith("/chat/completions"):
                self.send_response(404)
                self.end_headers()
                return
            sent.append(body.get("model"))
            error = {"error": {"code": "thread_outcome_unknown", "message":
                               "Request accepted; outcome not confirmed."}}
            if mode.startswith("probe-") and body.get("stream"):
                self.send_response(502)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": {"code": "upstream_error", "message": "opaque 502"}}).encode())
                self.wfile.flush()
                return
            if mode.startswith("sse"):
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                if mode == "sse-partial":
                    chunk = {"id": "fixture", "object": "chat.completion.chunk", "created": 1,
                             "model": body["model"], "choices": [{"index": 0,
                             "delta": {"role": "assistant", "content": "Partial answer"},
                             "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(f"data: {json.dumps(error)}\n\ndata: [DONE]\n\n".encode())
            else:
                self.send_response(502 if mode in {"json-502", "probe-502", "json-502-envelope"} else 200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                payload = {"success": False, "data": error} if mode in {"json-envelope", "json-502-envelope"} else error
                self.wfile.write(json.dumps(payload).encode())
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        yield url, sent
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("mode", ["sse-200", "sse-partial", "json-502", "json-200", "json-envelope", "probe-200", "probe-502", "json-502-envelope"])
def test_unsettled_provider_turn_never_resends_or_switches_endpoint(mode):
    import run_agent

    delivered = []
    with _unsettled_endpoint(mode) as (url, sent):
        agent = run_agent.AIAgent(
            api_key="fixture", base_url=url, model="primary", provider="custom",
            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
            max_iterations=1,
            fallback_model={"provider": "custom", "model": "fallback", "base_url": url, "api_key": "fixture"},
        )
        agent.stream_delta_callback = delivered.append
        agent._api_max_retries = 1
        if mode in {"json-200", "json-envelope"}:
            agent._disable_streaming = True
        result = agent.run_conversation("ping", conversation_history=[], task_id="fixture")

    assert sent == (["primary", "primary"] if mode.startswith("probe-") else ["primary"])
    if mode == "sse-partial":
        assert any("Partial answer" in delta for delta in delivered)
        assert result["partial"] is True
        assert "Partial answer" in result["final_response"]
    assert result["failed"] is True
    assert result["failure_retryable"] is False
    assert result["failure_reason"] == "provider_outcome_unknown"
    assert "Reconcile the original request" in result["final_response"]
    assert "stopped retrying once the" in result["final_response"]


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("mode", ["json-502", "json-200", "json-envelope", "json-502-envelope"])
def test_auxiliary_unknown_outcome_does_not_replay(tmp_path, monkeypatch, async_mode, mode):
    from agent.auxiliary_client import async_call_llm, call_llm

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with _unsettled_endpoint(mode) as (url, sent):
        config = {
            "model": {"provider": "custom", "default": "primary", "base_url": url},
            "auxiliary": {"session_search": {
                "provider": "custom", "model": "primary", "base_url": url, "api_key": "fixture",
                "fallback_chain": [{"provider": "custom", "model": "fallback", "base_url": url,
                                    "api_key": "fixture"}],
            }},
        }
        (tmp_path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
        kwargs = {"task": "session_search", "messages": [{"role": "user", "content": "ping"}], "timeout": 5}
        with pytest.raises((openai.APIStatusError, RuntimeError)) as caught:
            if async_mode:
                asyncio.run(async_call_llm(**kwargs))
            else:
                call_llm(**kwargs)

    assert sent == ["primary"]
    assert classify_api_error(caught.value, provider="custom").reason.value == "provider_outcome_unknown"


def test_outcome_code_is_not_inherited_from_incidental_exception_context():
    request = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")
    previous = openai.APIError("unknown", request, body={"code": "provider_outcome_unknown"})
    current = RuntimeError("unrelated failure")
    current.__context__ = previous
    assert classify_api_error(current, provider="custom").reason.value != "provider_outcome_unknown"
    current.__cause__ = previous
    assert classify_api_error(current, provider="custom").reason.value == "provider_outcome_unknown"


def test_embedded_outcome_only_replaces_an_error_only_response():
    from agent.errors import unconfirmed_provider_response_error
    explicit = {"code": "thread_outcome_unknown", "message": "unconfirmed"}
    assert unconfirmed_provider_response_error({"error": explicit}) is not None
    assert unconfirmed_provider_response_error({"success": False, "data": {"error": explicit}}) is not None
    assert unconfirmed_provider_response_error({"choices": [{"message": {"content": "valid"}}], "error": explicit}) is None
    assert unconfirmed_provider_response_error({"error": {"code": "upstream_error", "message": "thread_outcome_unknown"}}) is None
    assert unconfirmed_provider_response_error({"success": True, "data": {"choices": [{"message": {"content": "valid"}}]}}) is None
