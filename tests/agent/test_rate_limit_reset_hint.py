"""A rate-limit retry names the provider's reset window on the status line (#26889).

"Rate limited. Waiting 60s" hides the one fact that decides whether to wait or
switch models: a per-minute throttle and a 13-minute plan window look identical
without it. The hint is derived from the same ``reset_at`` the credential pool
uses, so the relative ``resets_in_seconds`` a Codex/ChatGPT usage-limit body
carries must land there too.
"""

import time
from unittest.mock import MagicMock

import pytest

from agent.agent_runtime_helpers import extract_api_error_context
from agent.turn_recovery import compute_error_backoff, reset_hint
from datetime import UTC


def _codex_429(**fields):
    err = Exception("HTTP 429: The usage limit has been reached")
    err.body = {"error": {"type": "usage_limit_reached", "message": "The usage limit has been reached", **fields}}
    return err


def test_relative_resets_in_seconds_becomes_reset_at_when_no_epoch_is_given():
    ctx = extract_api_error_context(_codex_429(resets_in_seconds=756))
    assert abs(ctx["reset_at"] - (time.time() + 756)) < 5
    # An explicit epoch wins over the relative field (same precedence as the credential pool).
    ctx = extract_api_error_context(_codex_429(resets_at=1_900_000_000, resets_in_seconds=756))
    assert ctx["reset_at"] == 1_900_000_000
    # No signal at all → no hint, not a crash.
    assert reset_hint(Exception("HTTP 429")) == "" and reset_hint(_codex_429(resets_in_seconds=-5)) == ""


@pytest.mark.parametrize("field", ["resets_at", "reset_at"])
def test_429_reset_instant_agrees_across_chat_and_pool(field):
    from datetime import datetime
    from email.utils import formatdate
    from agent.credential_pool_timestamps import _parse_absolute_timestamp
    from agent.error_classifier import classify_api_error

    deadline = int(time.time()) + 750
    for value in (deadline, str(deadline), deadline * 1000, str(deadline * 1000),
                  datetime.fromtimestamp(deadline, UTC).isoformat(), formatdate(deadline, usegmt=True)):
        error = _codex_429(**{field: value})
        error.status_code = 429
        assert _parse_absolute_timestamp(extract_api_error_context(error)["reset_at"]) == deadline
        assert classify_api_error(error).error_context["reset_at"] == pytest.approx(deadline, abs=1)


@pytest.mark.parametrize("fields", [
    {"resets_in_seconds": "750"}, {"reset_at": "n/a", "retry_after": 750},
    {"reset_at": 1, "resets_in_seconds": 750}, {"resets_in_seconds": "-5", "retry_after": 750},
    {"reset_at": "inf", "retry_after": 750}, {"resets_at": 10**400, "retry_after": 750},
])
def test_429_usable_duration_survives_missing_or_invalid_epoch(fields):
    from agent.error_classifier import classify_api_error

    error = _codex_429(**fields)
    error.status_code = 429
    deadline = time.time() + 750
    assert extract_api_error_context(error)["reset_at"] == pytest.approx(deadline, abs=2)
    assert classify_api_error(error).error_context["reset_at"] == pytest.approx(deadline, abs=2)


@pytest.mark.parametrize("invalid", [10**400, "inf", "NaN", 0, -1])
def test_invalid_retry_after_does_not_mask_a_usable_outer_wait(invalid):
    from agent.error_classifier import classify_api_error

    error = _codex_429(reset_at="bad", retry_after=invalid)
    error.status_code = 429
    error.body["retry_after"] = 750
    from agent.retry_utils import provider_retry_after_seconds
    assert provider_retry_after_seconds(error) == 750
    deadline = time.time() + 750
    assert extract_api_error_context(error)["reset_at"] == pytest.approx(deadline, abs=2)
    assert classify_api_error(error).error_context["reset_at"] == pytest.approx(deadline, abs=2)


@pytest.mark.parametrize("value", [-19, "19s", "19-20", "1e999", 10**400],
                         ids=["negative", "suffix", "range", "exponent", "huge"])
def test_invalid_reset_is_not_recovered_from_sdk_error_text(value):
    from agent.error_classifier import classify_api_error
    from agent.retry_utils import reset_delay_from_message

    import httpx
    import openai

    body = {"error": {"message": "rate limit exceeded", "resets_in_seconds": value}}
    response = httpx.Response(429, request=httpx.Request("POST", "https://provider.test/v1"), json=body)
    with openai.OpenAI(api_key="test", base_url="https://provider.test/v1") as client:
        error = client._make_status_error_from_response(response)
    assert "reset_at" not in classify_api_error(error).error_context
    assert reset_delay_from_message(str(body)) is None
    assert reset_delay_from_message("{'resets_in_seconds': 30995}") == 30995


@pytest.mark.parametrize("header, expected", [(None, 19), ("3", 3), ("0", 19), ("-1", 19),
                                               ("Sun, 06 Nov 1994 08:49:37 GMT", 19)])
@pytest.mark.parametrize("inner", [{"message": "rate limit exceeded"}, "rate limit exceeded"])
def test_429_sdk_unwrap_keeps_sibling_wait_and_header_precedence(header, expected, inner):
    import httpx
    import openai
    from agent.error_classifier import classify_api_error
    from agent.retry_utils import provider_retry_after_seconds

    response = httpx.Response(429, request=httpx.Request("POST", "https://provider.test/v1/chat/completions"),
                              headers={"Retry-After": header} if header else {},
                              json={"error": inner, "retry_after": 19})
    with openai.OpenAI(api_key="test", base_url="https://provider.test/v1") as client:
        error = client._make_status_error_from_response(response)
    wrapped = RuntimeError("wrapped")
    wrapped.__cause__ = error
    for exc in (error, wrapped):
        deadline = time.time() + expected
        assert provider_retry_after_seconds(exc) == expected
        assert extract_api_error_context(exc)["reset_at"] == pytest.approx(deadline, abs=2)
        assert classify_api_error(exc).error_context["reset_at"] == pytest.approx(deadline, abs=2)


def test_welcome_refusal_keeps_sibling_wait(monkeypatch):
    import httpx
    import openai
    from agent.error_classifier import classify_api_error

    monkeypatch.setattr("hermes_cli.anon_auth.is_anonymous_request", lambda *_: True)
    response = httpx.Response(429, request=httpx.Request("POST", "https://provider.test/v1"),
                              json={"error": {"reason": "at_capacity", "message": "busy"}, "retry_after": 19})
    with openai.OpenAI(api_key="test", base_url="https://provider.test/v1") as client:
        error = client._make_status_error_from_response(response)
    ctx = classify_api_error(error, provider="nous").error_context
    assert ctx["welcome_refusal"]["reason"] == "at_capacity"
    assert ctx["reset_at"] == pytest.approx(time.time() + 19, abs=2)


def test_429_does_not_borrow_wait_from_an_earlier_response():
    import httpx
    from agent.error_classifier import classify_api_error
    from agent.retry_utils import provider_retry_after_seconds

    request = httpx.Request("POST", "https://provider.test/v1")
    earlier = httpx.HTTPStatusError("previous failure", request=request,
                                    response=httpx.Response(429, headers={"Retry-After": "19"}))
    error = httpx.HTTPStatusError("rate limited", request=request, response=httpx.Response(429))
    error.__cause__ = earlier
    wrapped = RuntimeError("wrapped")
    wrapped.__cause__ = error
    cycle = RuntimeError("cycle")
    cycle.__cause__ = cycle
    timeout = TimeoutError("unrelated failure during error handling")
    timeout.__context__ = earlier
    assert provider_retry_after_seconds(timeout) is None
    assert "reset_at" not in extract_api_error_context(timeout)
    suppressed = RuntimeError("another failure")
    suppressed.__context__ = earlier
    suppressed.__suppress_context__ = True
    for exc in (error, wrapped, cycle, suppressed):
        assert provider_retry_after_seconds(exc) is None
        assert "reset_at" not in extract_api_error_context(exc)
        assert "reset_at" not in classify_api_error(exc).error_context


def test_rate_limit_retry_status_names_the_reset_window():
    agent = MagicMock()
    from agent.status_output import StatusOutputMixin
    for name in ("_emit_diagnostic_wait", "_buffer_diagnostic_status"):
        setattr(agent, name, getattr(StatusOutputMixin, name).__get__(agent))
    agent._client_log_context.return_value = ""

    compute_error_backoff(
        agent, _codex_429(resets_in_seconds=756), retry_count=1, max_retries=3,
        is_rate_limited=True, is_zai_coding_overload=False,
        base_url="https://example.test/v1", model="test/model",
    )

    text = agent._buffer_status.call_args.args[0]
    assert "~13m" in text


def test_live_wait_line_names_the_reset_window_too():
    """The buffered line replays only if every retry fails; the line rendered during the wait is
    ``_emit_diagnostic_wait`` → ``_emit_wait_notice``, and it must carry the same hint."""
    agent = MagicMock()
    from agent.status_output import StatusOutputMixin
    for name in ("_emit_diagnostic_wait", "_buffer_diagnostic_status"):
        setattr(agent, name, getattr(StatusOutputMixin, name).__get__(agent))
    agent._client_log_context.return_value = ""

    def run(err):
        compute_error_backoff(
            agent, err, retry_count=1, max_retries=3, is_rate_limited=True, is_zai_coding_overload=False,
            base_url="https://example.test/v1", model="test/model",
        )
        return agent._emit_wait_notice.call_args.args[0]

    live = run(_codex_429(resets_in_seconds=756))
    assert "~13m" in live
    # No reset known → no reset window is claimed.
    assert "resets in" not in run(Exception("HTTP 429")).lower()


@pytest.mark.parametrize("headers, expected_seconds", [
    ({"x-ratelimit-reset-requests": "6m0s"}, 360),
    ({"x-ratelimit-reset-tokens": "1.5s"}, 1.5),
    ({"x-ratelimit-reset-requests": "20ms"}, 0.02),
    ({"anthropic-ratelimit-requests-reset": None}, 900),  # filled below with now+900 ISO-8601 'Z'
    ({"retry-after": "30", "x-ratelimit-reset-requests": "6m0s"}, 30),  # Retry-After still wins
])
def test_vendor_reset_headers_feed_reset_at(headers, expected_seconds):
    from datetime import datetime, timedelta, timezone
    if "anthropic-ratelimit-requests-reset" in headers:
        when = datetime.now(UTC) + timedelta(seconds=900)
        headers["anthropic-ratelimit-requests-reset"] = when.strftime("%Y-%m-%dT%H:%M:%SZ")
    err = Exception("HTTP 429: rate limit")
    err.response = MagicMock(headers=headers)
    assert abs(extract_api_error_context(err)["reset_at"] - (time.time() + expected_seconds)) < 5
    # A reset already in the past is ignored rather than reported as "resets in ~0s".
    past = Exception("HTTP 429")
    past.response = MagicMock(headers={"anthropic-ratelimit-tokens-reset": "2020-01-01T00:00:00Z"})
    assert "reset_at" not in extract_api_error_context(past)


def _unified_headers(status, five_hours, seven_days=None):
    from datetime import UTC, datetime, timedelta

    def iso(seconds):
        return (datetime.now(UTC) + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")

    headers = {"anthropic-ratelimit-unified-status": status}
    headers["anthropic-ratelimit-unified-5h-reset"] = five_hours if isinstance(five_hours, str) else iso(five_hours)
    if seven_days is not None:
        headers["anthropic-ratelimit-unified-7d-reset"] = seven_days if isinstance(seven_days, str) else iso(seven_days)
    return headers


def _account_429(headers):
    """Anthropic's account-level 429 carrying the reporter's exact body (#131360)."""
    err = Exception(
        "Error code: 429 - {\"error\": {\"type\": \"rate_limit_error\", "
        "\"message\": \"This request would exceed your account's rate limit.\"}}"
    )
    err.response = MagicMock(headers=headers)
    return err


def test_unified_reset_headers_feed_reset_at_only_when_the_account_is_blocked():
    """The status gate is the contract: a reporter's watcher probed an account whose
    unified status said ``allowed`` (0.35 five-hour utilisation) and it served requests
    within seconds — so the resets only size a bench when the status says blocked.
    """
    # Both windows carry a reset; the bench follows the earliest one that is still ahead.
    blocked = _account_429(_unified_headers("blocked", 600, 86400))
    assert abs(extract_api_error_context(blocked)["reset_at"] - (time.time() + 600)) < 5

    seven_day_only = _account_429(_unified_headers("blocked", "2020-01-01T00:00:00Z", 86400))
    assert abs(extract_api_error_context(seven_day_only)["reset_at"] - (time.time() + 86400)) < 5

    # Allowed means the 429 was some other limit; the unified windows say nothing about it.
    allowed = _account_429(_unified_headers("allowed", 600))
    assert "reset_at" not in extract_api_error_context(allowed)

    # Retry-After outranks the unified pair, same as it outranks every other header.
    with_retry_after = _account_429({**_unified_headers("blocked", 600), "retry-after": "30"})
    assert abs(extract_api_error_context(with_retry_after)["reset_at"] - (time.time() + 30)) < 5


@pytest.mark.parametrize(("fields", "expected"), [
    ({"resets_in_seconds": 120}, 1_900_000_120.0),
    ({"resets_at": "2030-03-17T17:46:40Z"}, 1_900_000_000.0),
    ({"resets_at": "NaN"}, None),
    ({}, None),
])
def test_request_error_observer_gets_provider_reset_epoch(fields, expected, monkeypatch):
    from agent import turn_api_error
    from agent.api_request_hooks import ApiRequestHooksMixin
    from hermes_cli import lifecycle

    agent = MagicMock(provider="example", model="test", base_url="", api_key=None)
    agent._extract_api_error_context = extract_api_error_context
    agent._invoke_api_request_error_hook = ApiRequestHooksMixin._invoke_api_request_error_hook.__get__(agent)
    observed = {}
    monkeypatch.setattr(time, "time", lambda: 1_900_000_000.0)
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "api_request_error")
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **payload: observed.update(payload))
    monkeypatch.setattr(turn_api_error, "recover_before_classification", lambda *a, **k: (False, ""))
    monkeypatch.setattr(turn_api_error, "recover_after_classification", lambda *a, **k: (True, None))
    error = _codex_429(**fields)
    error.status_code = 429
    turn_api_error.handle_api_error(
        agent, api_error=error, _retry=None, thinking_spinner=None, messages=[], api_messages=[],
        api_kwargs={}, system_message="", active_system_prompt="", conversation_history=[],
        approx_tokens=0, retry_count=0, max_retries=1, compression_attempts=0,
        max_compression_attempts=0, api_call_count=1, api_request_id="r", api_start_time=time.time(),
        effective_task_id="t", turn_id="turn",
    )
    assert observed["status_code"] == 429
    assert observed["reset_at"] == expected
