"""The key a refused request was sent with stays out of everything the turn shows, logs and saves.

``tests/agent/test_summarize_api_error.py`` covers the one-line summary; here is the rest of the error path.
"""

from __future__ import annotations

import json
import logging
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
from agent.stream_diag import flatten_exception_chain
from agent.turn_loop_errors import handle_outer_loop_error
from agent.turn_recovery import _print_nous_401_diagnostics
from agent.turn_response_check import retry_invalid_response
from agent.turn_retry_state import TurnRetryState

KEY = "custom-token-" + "8a3f9cQ2" * 2
TAIL = "8a3f9cQ28a3f9cQ2"  # in every spelling below


class _Refusing(BaseHTTPRequestHandler):
    """Repeats the key it was sent in the refusal, percent-encoded as well."""

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        key = (self.headers.get("x-api-key") or self.headers.get("Authorization") or "").removeprefix("Bearer ")
        body = json.dumps({"error": {"message": f"bad key {key} ({key.replace('-', '%2D')})", "type": "auth"}}).encode()
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a, **kw):
        pass


@pytest.fixture()
def endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Refusing)
    server.status = 401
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


def _agent(server, api_mode="chat_completions"):
    from run_agent import AIAgent

    return AIAgent(
        api_key=KEY, base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", provider="custom", model="m",
        api_mode=api_mode, max_iterations=2, enabled_toolsets=[], verbose_logging=True, skip_context_files=True,
        skip_memory=True, platform="cli",
    )


def _refusal(message: str, *, key: str = KEY) -> openai.AuthenticationError:
    request = httpx.Request("POST", "https://llm.example/v1/chat/completions", headers={"Authorization": f"Bearer {key}"})
    response = httpx.Response(401, json={"error": {"message": message}}, request=request)
    return openai.AuthenticationError(message, response=response, body={"message": message})


@pytest.mark.parametrize("api_mode", ["chat_completions", "anthropic_messages"])
@pytest.mark.parametrize("status", [401, 500])
def test_a_refused_turn_leaves_the_key_nowhere(endpoint, home, capfd, status, api_mode):
    endpoint.status = status
    result = _agent(endpoint, api_mode).run_conversation("hello", conversation_history=[], task_id="t")
    assert result["failed"] is True
    console = "".join(capfd.readouterr())
    log = (home / "turn.log").read_text(encoding="utf-8")
    dump = next((home / "sessions").glob("request_dump_*.json")).read_text(encoding="utf-8")
    assert "bad key *** (***)" in log and "bad key *** (***)" in dump
    if status == 401:
        assert "Details: " in console and "bad key *** (***)" in console
    saved = {str(p.relative_to(home)): p.read_bytes().decode("utf-8", "replace") for p in home.rglob("*") if p.is_file()}
    assert [name for name, text in {**saved, "console": console, "result": repr(result)}.items() if TAIL in text] == []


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


def test_an_error_reported_by_an_agent_process_is_masked():
    error = ReportedCauseError("session/prompt failed", display_text=f"session/prompt failed: bad key {KEY}")
    assert ApiErrorSummaryMixin._summarize_api_error(error, api_key=KEY) == "session/prompt failed: bad key ***"


def test_text_is_cut_after_the_key_is_masked():
    shown = without_sent_key(SimpleNamespace(api_key=KEY), "x" * 190 + f" {KEY}", None, 200)
    assert shown.startswith("x" * 190) and "custom" not in shown
