"""``HERMES_DUMP_REQUESTS=false`` also turns off the dump of a request that failed for good (#142875)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from agent.error_classifier import classify_api_error
from agent.turn_recovery import max_retries_exhausted_result, nonretryable_client_error_result


class _Refusing(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.dumps({"error": {"message": "unknown parameter", "type": "invalid_request_error"}}).encode()
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a, **kw):
        pass


@pytest.fixture()
def refusing_url():
    srv = HTTPServer(("127.0.0.1", 0), _Refusing)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


@pytest.mark.parametrize(("value", "reasons"), [
    (None, ["non_retryable_client_error"]),
    ("", ["non_retryable_client_error"]),
    ("maybe", ["non_retryable_client_error"]),
    ("true", ["non_retryable_client_error", "preflight"]),
    ("false", []), ("0", []), ("off", []), ("No", []),
])
def test_a_refused_request_is_dumped_unless_the_variable_says_off(refusing_url, tmp_path, monkeypatch, value, reasons):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    if value is None:
        monkeypatch.delenv("HERMES_DUMP_REQUESTS", raising=False)
    else:
        monkeypatch.setenv("HERMES_DUMP_REQUESTS", value)
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url=refusing_url, provider="openai-compat", model="test-model", max_iterations=2,
        enabled_toolsets=[], quiet_mode=True, skip_context_files=True, skip_memory=True, platform="cli",
    )
    result = agent.run_conversation("hello", conversation_history=[], task_id="t")
    assert result["failed"] is True
    dumps = [json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "sessions").glob("request_dump_*.json")]
    assert sorted({d["reason"] for d in dumps}) == reasons


@pytest.mark.parametrize(("value", "dumped"), [(None, True), ("true", True), ("false", False)])
def test_exhausted_retries_follow_the_same_switch(monkeypatch, value, dumped):
    if value is None:
        monkeypatch.delenv("HERMES_DUMP_REQUESTS", raising=False)
    else:
        monkeypatch.setenv("HERMES_DUMP_REQUESTS", value)
    calls: list = []
    nothing = lambda *a, **kw: None
    agent = SimpleNamespace(
        provider="openai-compat", api_key="k", base_url="http://127.0.0.1:9/v1", model="m", log_prefix="",
        _rate_limit_state=None, _has_pending_fallback=lambda: False, _try_activate_fallback=lambda: False,
        _dump_api_request_debug=lambda kwargs, **kw: calls.append(kw["reason"]), _summarize_api_error=str,
        _flush_status_buffer=nothing, _emit_status=nothing, _persist_session=nothing, _plines=nothing,
        _vprint=nothing, _buffer_status=nothing, _buffer_vprint=nothing, _emit_diagnostic_status=nothing,
        _buffer_diagnostic_status=nothing,
    )
    error = Exception("upstream unavailable")
    error.status_code = 503
    classified = classify_api_error(error, provider="openai-compat", model="m", base_url=agent.base_url, api_key="k")
    common = dict(api_messages=[], messages=[], conversation_history=[], api_call_count=1, approx_tokens=10,
                  provider="openai-compat", base_url=agent.base_url, model="m")
    max_retries_exhausted_result(agent, error, classified, attempts=3, is_rate_limited=False,
                                 error_msg="upstream unavailable", api_kwargs={"model": "m"}, **common)
    assert calls == (["max_retries_exhausted"] if dumped else [])
    calls.clear()
    max_retries_exhausted_result(agent, error, classified, attempts=3, is_rate_limited=False,
                                 error_msg="upstream unavailable", api_kwargs=None, **common)
    assert calls == []
