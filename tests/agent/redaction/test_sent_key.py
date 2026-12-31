"""The key a refused request was sent with stays out of everything the turn shows, logs and saves.

``tests/agent/test_summarize_api_error.py`` covers the one-line summary; here is the rest of the error path.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import openai
import pytest

from agent.api_error_summary import ApiErrorSummaryMixin, ReportedCauseError, without_sent_key
from agent.redact import RedactingFormatter, redact_sensitive_text
from agent.redaction.sent_key import hide_sent_keys
from agent.stream_diag import flatten_exception_chain, log_stream_retry
from agent.turn_loop_errors import handle_outer_loop_error
from agent.turn_recovery import _print_nous_401_diagnostics
from agent.turn_response_check import retry_invalid_response
from agent.turn_retry_state import TurnRetryState

KEY = "custom-token-" + "8a3f9cQ2" * 2
TAIL = "8a3f9cQ28a3f9cQ2"  # in every spelling below


class _Refusing(BaseHTTPRequestHandler):
    """Repeats the key it was sent in the refusal, percent-encoded as well. With ``server.stream`` the refusal comes
    as that text inside a stream that started with HTTP 200."""

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        key = (self.headers.get("x-api-key") or self.headers.get("Authorization") or "").removeprefix("Bearer ")
        message = f"bad key {key} ({key.replace('-', '%2D')})"
        body = json.dumps({"error": {"message": message, "type": "auth"}}).encode()
        if self.server.stream:
            body = self.server.stream.replace("MESSAGE", message).encode()
        self.send_response(200 if self.server.stream else self.server.status)
        self.send_header("Content-Type", "text/event-stream" if self.server.stream and not self.server.stream.startswith("{") else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a, **kw):
        pass


@pytest.fixture()
def endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Refusing)
    server.status, server.stream = 401, ""
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_DUMP_REQUESTS", raising=False)
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *a, **kw: 0.0)
    root = logging.getLogger()
    handler = logging.FileHandler(tmp_path / "turn.log", encoding="utf-8")
    handler.setFormatter(RedactingFormatter("%(name)s: %(message)s"))
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    yield tmp_path
    root.removeHandler(handler)
    root.setLevel(level)
    handler.close()


def _agent(server, api_mode="chat_completions", api_key=KEY):
    from run_agent import AIAgent

    return AIAgent(
        api_key=api_key, base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", provider="custom", model="m",
        api_mode=api_mode, max_iterations=2, enabled_toolsets=[], verbose_logging=True, skip_context_files=True,
        skip_memory=True, platform="cli",
    )


def _refusal(message: str, *, key: str = KEY, headers=None, query="") -> openai.AuthenticationError:
    request = httpx.Request("POST", f"https://llm.example/v1/chat/completions{query}",
                            headers=headers or {"Authorization": f"Bearer {key}"})
    response = httpx.Response(401, json={"error": {"message": message}}, request=request)
    return openai.AuthenticationError(message, response=response, body={"message": message})


@pytest.mark.parametrize("api_mode", ["chat_completions", "anthropic_messages"])
@pytest.mark.parametrize("status", [401, 500])
def test_a_refused_turn_leaves_the_key_nowhere(endpoint, home, capfd, status, api_mode):
    endpoint.status = status
    result = _agent(endpoint, api_mode).run_conversation("hello", conversation_history=[], task_id="t")
    assert result["failed"] is True
    console = "".join(capfd.readouterr())
    dump = next((home / "sessions").glob("request_dump_*.json")).read_text(encoding="utf-8")
    assert "bad key *** (***)" in dump
    if status == 401:
        assert "Details: " in console and "bad key *** (***)" in console
    _assert_the_key_is_nowhere(home, console, result)


def _assert_the_key_is_nowhere(home, console, result, *, logged=True):
    assert ("bad key *** (***)" in (home / "turn.log").read_text(encoding="utf-8")) is logged
    saved = {str(p.relative_to(home)): p.read_bytes().decode("utf-8", "replace") for p in home.rglob("*") if p.is_file()}
    assert [name for name, text in {**saved, "console": console, "result": repr(result)}.items() if TAIL in text] == []


def _chunk(choices, **fields) -> str:
    return "data: " + json.dumps({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                                  "choices": choices, **fields}) + "\n\n"


_FAILED = {"id": "r", "object": "response", "created_at": 1, "model": "m", "output": [], "status": "failed",
           "error": {"code": "invalid_prompt", "message": "MESSAGE"}}


@pytest.mark.parametrize("api_mode, stream", [
    ("chat_completions", _chunk([], error_type="invalid_request_error", error_message="MESSAGE")),
    ("chat_completions", "event: error\ndata: MESSAGE\n\n"),
    ("chat_completions", _chunk([{"index": 0, "delta": {"content": '{"error": {"message": "MESSAGE"}}'}, "finish_reason": None}])
     + _chunk([{"index": 0, "delta": {}, "finish_reason": "error"}]) + "data: [DONE]\n\n"),
    ("chat_completions", 'data: {"error": {"message": "MESSAGE", "code": "invalid_request_error"}}\n\n'),
    ("codex_responses", 'event: error\ndata: {"type": "error", "code": "invalid_prompt", "message": "MESSAGE"}\n\n'),
    ("codex_responses", "event: response.failed\ndata: " + json.dumps({"type": "response.failed", "response": _FAILED}) + "\n\n"),
    ("anthropic_messages", 'event: error\ndata: {"type": "error", "error": {"type": "invalid_request_error", "message": "MESSAGE"}}\n\n'),
], ids=["chunk without choices", "not json", "finish_reason", "error object", "error event", "failed response", "anthropic"])
def test_a_turn_refused_inside_its_stream_leaves_the_key_nowhere(endpoint, home, capfd, api_mode, stream):
    endpoint.stream = stream
    result = _agent(endpoint, api_mode).run_conversation("hello", conversation_history=[], task_id="t")
    assert result["failed"] is True
    if "finish_reason" in stream:  # that text came as the answer, and was shown before the refusal
        assert TAIL in result.pop("answer_text")
    _assert_the_key_is_nowhere(home, "".join(capfd.readouterr()), result)


@pytest.mark.parametrize("api_mode, reply", [
    ("codex_responses", "event: response.failed\ndata: " + json.dumps({"type": "response.failed", "response": _FAILED}) + "\n\n"),
    ("chat_completions", '{"error": {"message": "MESSAGE", "code": 400}}'),
], ids=["failed response", "reply without choices"])
def test_a_reply_that_repeats_a_key_set_in_extra_headers_leaves_it_nowhere(endpoint, home, capfd, api_mode, reply):
    """No exception carries the request here, and the key that was sent is not ``agent.api_key``."""
    url = f"http://127.0.0.1:{endpoint.server_address[1]}/v1"
    (home / "config.yaml").write_text(json.dumps({"custom_providers": [
        {"name": "proxied", "base_url": url, "extra_headers": {"Authorization": f"Bearer {KEY}"}}]}), encoding="utf-8")
    endpoint.stream = reply
    agent = _agent(endpoint, api_mode, api_key="another-key-1234")
    agent._disable_streaming = reply.startswith("{")
    result = agent.run_conversation("hello", conversation_history=[], task_id="t")
    assert result["failed"] is True
    console = "".join(capfd.readouterr())
    assert "Provider message: " in console and "bad key *** (***)" in console
    (home / "config.yaml").unlink()  # the key belongs in there, and in the copies Hermes keeps of it
    shutil.rmtree(home / "backups" / "config", ignore_errors=True)
    _assert_the_key_is_nowhere(home, console, result, logged=api_mode == "codex_responses")


@pytest.mark.parametrize("field", ["default_headers", "default_query"])
def test_a_credential_config_adds_to_every_request_is_masked_without_the_request(field):
    agent = SimpleNamespace(api_key="another-key-1234", _client_kwargs={field: {"X-Custom-Key": KEY, "api-version": "2025-04-15"}})
    assert without_sent_key(agent, f"bad key {KEY} another-key-1234 2025-04-15") == "bad key *** *** 2025-04-15"


def test_a_failed_auxiliary_reply_is_logged_and_remembered_without_the_key(endpoint, home):
    from agent.auxiliary_client import CodexAuxiliaryClient
    from agent.compaction.summary import _short_error_text

    endpoint.stream = "event: response.failed\ndata: " + json.dumps({"type": "response.failed", "response": _FAILED}) + "\n\n"
    client = openai.OpenAI(api_key=KEY, base_url=f"http://127.0.0.1:{endpoint.server_address[1]}/v1", max_retries=0)
    with pytest.raises(RuntimeError) as failed:
        CodexAuxiliaryClient(client, "m").chat.completions.create(model="m", messages=[{"role": "user", "content": "hello"}])
    assert "bad key *** (***)" in _short_error_text(failed.value)
    _assert_the_key_is_nowhere(home, "", None)


def test_a_turn_stopped_while_the_error_is_handled_does_not_show_the_key(endpoint, home, monkeypatch):
    agent = _agent(endpoint)
    touch = agent._touch_activity

    def stop_during_recovery(text, *args, **kwargs):
        touch(text, *args, **kwargs)
        if text.startswith("API error recovery"):
            agent.interrupt()

    monkeypatch.setattr(agent, "_touch_activity", stop_during_recovery)
    result = agent.run_conversation("hello", conversation_history=[], task_id="t")
    assert result["interrupted"] is True
    assert "handling API error (AuthenticationError: " in result["final_response"]
    assert "bad key *** (***)" in result["final_response"]
    assert TAIL not in repr(result)


class _Shown(ApiErrorSummaryMixin):
    """An agent that keeps what it is told to show."""

    api_key, api_mode, provider, model, base_url = KEY, "codex_responses", "custom", "m", "https://llm.example/v1"
    log_prefix, verbose_logging, quiet_mode, suppress_status_output, max_iterations = "", False, True, False, 2
    _fallback_chain, _fallback_index = (), 0

    def __init__(self):
        self.shown: list[str] = []
        self.hooked: list[str] = []
        self._invoke_api_request_error_hook = lambda **kw: self.hooked.append(kw["error_message"])
        self._buffer_vprint = self._safe_print = self._vprint = lambda text, **kw: self.shown.append(text)

    def _get_transport(self):
        return SimpleNamespace(validate_response=lambda response: False)

    def _try_activate_fallback(self, *a, **kw):
        return False

    _has_pending_fallback = _try_activate_fallback

    def __getattr__(self, name):
        return lambda *a, **kw: None


def test_a_failed_reply_that_repeats_the_key_is_shown_and_logged_without_it(caplog, monkeypatch):
    from agent.turn_recovery import validate_response_shape

    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *a, **kw: 0.0)
    agent = _Shown()
    response = SimpleNamespace(status="failed", output=[], output_text="", model="m",
                               error=SimpleNamespace(code="server_error", message=f"key {KEY} was refused"))
    with caplog.at_level(logging.DEBUG):
        invalid, details = validate_response_shape(agent, response)
        retry_invalid_response(
            agent, response=response, error_details=details, _retry=TurnRetryState(), thinking_spinner=None,
            messages=[], conversation_history=[], api_kwargs={}, api_call_count=1, api_request_id="r", api_start_time=0.0,
            api_duration=1.0, effective_task_id="t", turn_id="u", retry_count=0, max_retries=3, compression_attempts=0)
    assert invalid and agent.hooked == [f"response.status=failed: key {KEY} was refused"]  # plugins get the exact text
    assert any("response.status=failed: key *** was refused" in line for line in agent.shown)
    assert "   📝 Provider message: key *** was refused" in agent.shown
    assert TAIL not in "".join(agent.shown) + caplog.text


def test_the_nous_401_help_does_not_show_the_key(monkeypatch):
    shown: list[str] = []
    monkeypatch.setattr("agent.turn_recovery._plines", lambda agent, *lines: shown.extend(lines))
    _print_nous_401_diagnostics(_Shown(), _refusal("x" * 150 + f" {KEY} refused"))
    assert any(line.startswith("   Response: ") for line in shown)
    assert "custom-token" not in "".join(shown)


def test_an_error_that_escapes_the_retry_loop_is_shown_without_the_key():
    agent = _Shown()
    try:
        raise _refusal(f"bad key {KEY}")
    except openai.AuthenticationError as error:
        verdict = handle_outer_loop_error(
            agent, e=error, _outer_error_count=0, api_call_count=1, messages=[], conversation_history=[],
            _turn_exit_reason=None, failed=False, final_response=None)
    assert "bad key ***" in verdict.final_response and "bad key ***" in agent.shown[0]
    assert TAIL not in repr(verdict) + "".join(agent.shown)


def test_log_lines_mask_the_key_of_the_error_they_log():
    formatter = RedactingFormatter("%(message)s")
    try:
        raise _refusal(f"bad key {KEY}")
    except openai.AuthenticationError as error:
        with_argument = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed: %s", (error,), None)
        with_traceback = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", None, sys.exc_info())
    assert formatter.format(with_argument) == "failed: bad key ***"
    text = formatter.format(with_traceback)
    assert "AuthenticationError: bad key ***" in text and "Traceback" in text and TAIL not in text
    assert KEY in with_argument.getMessage()  # other handlers get the record as it was


def test_an_error_whose_response_cannot_be_read_is_still_summarised():
    class NoResponse(Exception):
        @property
        def response(self):
            raise RuntimeError("not set")

    assert without_sent_key(_Shown(), f"bad key {KEY}", NoResponse("why")) == "bad key ***"


def test_an_odd_exception_does_not_cost_the_log_line():
    class Odd(Exception):
        @property
        def __cause__(self):
            raise RuntimeError("no cause")

    record = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed: %s", (Odd("why"),), None)
    assert RedactingFormatter("%(message)s").format(record) == "failed: why"


def test_an_error_without_text_is_still_named():
    verdict = handle_outer_loop_error(
        _Shown(), e=ValueError(" "), _outer_error_count=0, api_call_count=1, messages=[], conversation_history=[],
        _turn_exit_reason=None, failed=False, final_response=None)
    assert "ValueError" in verdict.final_response


def test_the_logged_exception_chain_has_no_part_of_the_key():
    chain = flatten_exception_chain(_refusal("x" * 125 + f" {KEY} refused"))
    assert chain.startswith("AuthenticationError(xxx") and "custom-token" not in chain


def _wrapped(error: Exception, *, explicit: bool) -> Exception:
    try:
        try:
            raise error
        except Exception as inner:
            if explicit:
                raise RuntimeError(str(inner)) from inner
            raise RuntimeError(str(inner))
    except RuntimeError as outer:
        return outer


@pytest.mark.parametrize("explicit", [True, False], ids=["cause", "context"])
def test_the_key_is_found_on_the_error_a_wrapper_was_raised_from(explicit):
    error = _wrapped(_refusal(f"rejected {KEY}"), explicit=explicit)
    assert ApiErrorSummaryMixin._summarize_api_error(error, api_key=lambda: KEY) == "rejected ***"


def test_the_key_is_found_on_the_response_when_the_error_has_no_request():
    class NoRequest(Exception):
        response = _refusal(f"rejected {KEY}").response

        @property
        def request(self):
            raise RuntimeError("not set")

    assert ApiErrorSummaryMixin._summarize_api_error(NoRequest(f"rejected {KEY}")) == "HTTP 401: rejected ***"


@pytest.mark.parametrize("key", [
    "Ab12Cd34_pw=x9y8", "secret999:AbCdEf", "+14155501234", "a-AKIAIOSFODNN7EXAMPLE", "Zx9Yw8...w8Vu",
])
def test_a_key_that_only_partly_looks_like_a_known_one_is_masked_whole(key):
    hide = hide_sent_keys(redact_sensitive_text, _refusal("", key=key))
    assert hide(f"rejected ({key})") == "rejected (***)"


@pytest.mark.parametrize("sent", [
    {"headers": {name: KEY}} for name in (
        "CF-Access-Client-Secret", "Proxy-Authorization", "cf-aig-authorization", "X-Auth-Token", "apikey", "X-Custom-Key")
] + [{"headers": {"User-Agent": "x"}, "query": f"?api-version=2025-04-15&{name}={KEY}"} for name in ("key", "api_key", "api-key", "access_token")],
    ids=lambda sent: str(sent).split(KEY)[0])
def test_a_credential_in_any_header_or_in_the_query_is_masked(sent):
    assert ApiErrorSummaryMixin._summarize_api_error(_refusal(f"rejected {KEY}", **sent)) == "HTTP 401: rejected ***"


def test_ordinary_request_fields_stay_readable():
    text = "custom-agent/1.2.3 session-8a3f9cQ2 retry-8a3f9cQ2 2025-04-15"
    error = _refusal(text, headers={"User-Agent": "custom-agent/1.2.3", "X-Session-Id": "session-8a3f9cQ2",
                                    "Idempotency-Key": "retry-8a3f9cQ2"}, query="?api-version=2025-04-15")
    assert ApiErrorSummaryMixin._summarize_api_error(error) == f"HTTP 401: {text}"


def test_a_stream_error_is_cut_after_the_key_is_masked():
    from agent.chat_completion_helpers import _PROVIDER_STREAM_ERROR_TEXT_LIMIT, _provider_stream_error_from_json_decode_error

    text = "x" * (_PROVIDER_STREAM_ERROR_TEXT_LIMIT - 14) + f" {KEY}"
    error = _provider_stream_error_from_json_decode_error(json.JSONDecodeError("no", text, 0), response=_refusal("").response)
    assert error.raw_text.endswith("x ***") and "custom" not in str(error)


def test_the_retry_log_knows_the_agents_key(caplog):
    agent = _Shown()
    agent._summarize_api_error = lambda error: "dropped"
    with caplog.at_level(logging.WARNING):
        log_stream_retry(agent, kind="drop", error=RuntimeError(f"bad key {KEY}"), attempt=1, max_attempts=3, mid_tool_call=False)
    assert "chain=RuntimeError(bad key ***)" in caplog.text


def test_the_debug_line_of_a_reply_without_provider_has_no_key(caplog):
    from agent.turn_recovery import describe_invalid_response

    agent = _Shown()
    agent.verbose_logging = True
    with caplog.at_level(logging.DEBUG):
        describe_invalid_response(agent, SimpleNamespace(error=SimpleNamespace(message=f"bad key {KEY}")), 1.0)
    assert "Response attributes for invalid response" in caplog.text and TAIL not in caplog.text


def test_a_refused_summary_is_remembered_without_the_key():
    from agent.compaction.summary import _short_error_text

    assert _short_error_text(_refusal(f"bad key {KEY}")) == "bad key ***"
    assert "custom" not in _short_error_text(_refusal("x" * 205 + f" {KEY}"))


def test_the_credential_pool_masks_an_encoded_copy_of_its_key():
    from agent.credential_pool_errors import redact_error_text

    assert redact_error_text(f"bad key {KEY.replace('-', '%2D')} {KEY}", (KEY,)) == "bad key *** ***"


def test_an_error_reported_by_an_agent_process_is_masked():
    error = ReportedCauseError("session/prompt failed", display_text=f"session/prompt failed: bad key {KEY}")
    assert ApiErrorSummaryMixin._summarize_api_error(error, api_key=KEY) == "session/prompt failed: bad key ***"


def test_text_is_cut_after_the_key_is_masked():
    shown = without_sent_key(SimpleNamespace(api_key=KEY), "x" * 190 + f" {KEY}", None, 200)
    assert shown.startswith("x" * 190) and "custom" not in shown
