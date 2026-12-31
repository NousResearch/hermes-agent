"""A provider or proxy error that quotes the request is shown, returned and stored without its credentials.

Errors that escape the retry loop are covered by ``tests/agent/test_tool_exception_text_masking.py``.
"""

import json
from types import SimpleNamespace

import pytest

from agent.api_error_summary import ReportedCauseError
from agent.credential_pool_errors import redact_error_text
from agent.error_classifier import FailoverReason
from agent.fallback_notice import fallback_trigger_text
from agent.turn_recovery import _guardrail_matched_patterns, _print_nous_401_diagnostics
from run_agent import AIAgent
from tests.agent.test_nonretryable_error_html_summary import _make_agent

VALUE = "opaquevalue12345"
QUOTE = f"refused for url: https://proxy.example/v1?api_key={VALUE} {{'x-api-key': '{VALUE}'}} see the billing page"


@pytest.fixture(autouse=True, params=[True, False], ids=["redaction on", "redaction off"])
def _redaction_preference(request, monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", request.param)


def _error(text="refused", *, cls=RuntimeError, **fields):
    error = cls(text)
    for name, value in fields.items():
        setattr(error, name, value)
    return error


def _response(text):
    return SimpleNamespace(text=text, headers={}, status_code=401)


_UPSTREAM = {"message": "Provider returned error", "metadata": {"provider_name": "Acme", "raw": QUOTE}}


@pytest.mark.parametrize("error", [
    _error(QUOTE, status_code=401),
    _error(status_code=401, body={"message": QUOTE}),
    _error(status_code=401, body={"error": _UPSTREAM}),
    _error(status_code=401, body={}, response=_response(json.dumps({"error": {"message": QUOTE}}))),
    _error(status_code=401, body={}, response=_response(json.dumps({"message": QUOTE}))),
    _error(status_code=401, body={}, response=_response(json.dumps({"error": _UPSTREAM}))),
    _error(status_code=401, body={}, response=_response(QUOTE)),
    _error(QUOTE, cls=type("GeminiAPIError", (RuntimeError,), {})),
    _error(f"expected value at line 1 column 1: {QUOTE}", cls=ValueError),
    _error(f"<html><title>{QUOTE}</title></html>", status_code=502),
    ReportedCauseError("refused", display_text=QUOTE),
], ids=["text", "body", "upstream", "response error", "response message", "response upstream", "response text", "gemini",
        "stream", "html title", "reported cause"])
def test_the_summary(error):
    summary = AIAgent._summarize_api_error(error)
    assert "see the billing page" in summary
    assert VALUE not in summary


def test_the_upstream_name_is_masked_before_it_is_cut():
    for pad in range(40, 60, 3):
        metadata = {"provider_name": "x" * pad + " sk-proj-" + "Zx9Yw8Vu" * 5}
        body = {"error": {"message": "Provider returned error", "metadata": metadata}}
        summary = AIAgent._summarize_api_error(_error(status_code=401, body=body))
        assert "Provider returned error" in summary and "sk-proj-Z" not in summary


def _run(agent, monkeypatch, outcome):
    """One turn whose only request ends in *outcome*: the result and everything printed."""
    printed = []
    agent.quiet_mode, agent.verbose_logging = False, True
    agent._print_fn = lambda *args, **_kw: printed.append(" ".join(map(str, args)))
    agent.client.chat.completions.create.side_effect = outcome
    for name in ("_persist_session", "_save_trajectory", "_cleanup_task_resources", "_dump_api_request_debug"):
        monkeypatch.setattr(agent, name, lambda *_a, **_kw: None)
    result = agent.run_conversation("hello")
    assert agent.client.chat.completions.create.called
    return result, "\n".join(printed)


def test_a_turn_that_ends_on_a_refusal(monkeypatch):
    result, printed = _run(_make_agent(), monkeypatch, _error(QUOTE, status_code=401, body={"message": QUOTE}))
    assert result["failed"] is True
    assert "see the billing page" in result["error"]
    assert "Details: " in printed and "see the billing page" in printed
    assert VALUE not in json.dumps([result["error"], result["final_response"]]) + printed


def test_a_turn_stopped_while_the_error_is_handled(monkeypatch):
    agent = _make_agent()
    touch = agent._touch_activity

    def stop_during_recovery(text, *args, **kwargs):
        touch(text, *args, **kwargs)
        if text.startswith("API error recovery"):
            agent.interrupt()

    monkeypatch.setattr(agent, "_touch_activity", stop_during_recovery)
    result, printed = _run(agent, monkeypatch, _error(QUOTE, status_code=500))
    assert result["interrupted"] is True
    assert "refused for url" in result["final_response"]
    assert VALUE not in result["final_response"] + printed


def test_a_cleaned_message_is_masked_before_it_is_cut():
    agent = _make_agent()
    for pad in range(100, 150, 7):
        assert "opaque" not in agent._clean_error_message("x" * pad + f" {{'x-api-key': '{VALUE}'}}")


def test_an_invalid_response(monkeypatch):
    agent = _make_agent()
    shown = []
    monkeypatch.setattr(agent, "_buffer_vprint", shown.append)
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *_a, **_kw: 0.0)
    from agent.turn_response_check import retry_invalid_response
    from agent.turn_retry_state import TurnRetryState

    response = SimpleNamespace(model="m", error=SimpleNamespace(code=500, message=QUOTE))
    retry_invalid_response(
        agent, response=response, error_details=[f"response.status=failed: {QUOTE}"], _retry=TurnRetryState(),
        thinking_spinner=None, messages=[], conversation_history=[], api_kwargs={}, api_call_count=1, api_request_id="r",
        api_start_time=0.0, api_duration=1.0, effective_task_id="t", turn_id="u", retry_count=0, max_retries=3,
        compression_attempts=0)
    text = "\n".join(shown)
    assert "response.status=failed: refused" in text and "Provider message: refused" in text
    assert VALUE not in text


def test_the_nous_401_help(monkeypatch):
    shown = []
    monkeypatch.setattr("agent.turn_recovery._plines", lambda _agent, *lines: shown.extend(lines))
    _print_nous_401_diagnostics(_make_agent(), _error(body={"message": QUOTE}))
    assert any(line.startswith("   Response: ") for line in shown)
    assert "opaque" not in "".join(shown)


def test_the_fallback_notice():
    agent = SimpleNamespace(_fallback_trigger=(FailoverReason.auth, QUOTE))
    notice = fallback_trigger_text(agent, FailoverReason.auth)
    assert "refused for url" in notice
    assert VALUE not in notice


def test_the_error_a_credential_row_keeps():
    kept = redact_error_text(f"key my-own-row-key {QUOTE}", ["my-own-row-key"])
    assert kept.startswith("key *** refused") and "see the billing page" in kept
    assert VALUE not in kept


def test_the_patterns_a_guardrail_matched():
    body = {"error": {"message": "Request blocked", "metadata": {"patterns": ["role_tag", f"https://x.example/?api_key={VALUE}"]}}}
    shown = _guardrail_matched_patterns(_error(f"Error code: 403 - {body}", status_code=403))
    assert "role_tag" in shown and VALUE not in shown
