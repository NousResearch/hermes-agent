"""Invariants for the shared retry-delay parsers in ``agent/retry_utils.py``.

Cluster: every consumer of ``Retry-After`` / free-text reset grammars goes through one parser,
so an HTTP-date header or a "resets in 2 hours 5 minutes" body yields the same wait everywhere.
"""

import time
from datetime import datetime, timedelta, timezone, UTC
from email.utils import format_datetime
from types import SimpleNamespace

import pytest

from agent.retry_utils import parse_retry_after_seconds, reset_delay_from_message, reset_instant_from_message


def _http_date(seconds_ahead: int) -> str:
    return format_datetime(datetime.now(UTC) + timedelta(seconds=seconds_ahead), usegmt=True)


class TestRetryAfterHeaderOneParser:
    def test_http_date_header_parsed_identically_at_formerly_divergent_sites(self):
        """The error-context extractor and nous_rate_guard used to float() the header and silently
        drop the RFC 7231 date form; both must now agree with the canonical."""
        from agent.agent_runtime_helpers import extract_api_error_context
        from agent.nous_rate_guard import _parse_reset_seconds
        import time

        header = _http_date(90)
        canonical = parse_retry_after_seconds(header)
        assert 85 <= canonical <= 90

        guard = _parse_reset_seconds({"Retry-After": header})
        assert guard is not None and abs(guard - canonical) < 2

        err = Exception("rate limited")
        err.response = SimpleNamespace(headers={"Retry-After": header})
        ctx = extract_api_error_context(err)
        assert 85 <= ctx["reset_at"] - time.time() <= 91

    def test_metrics_sender_clamps_on_top_of_the_shared_parser(self):
        from hermes_cli.observability.shared_metrics_sender import _retry_after_seconds

        assert _retry_after_seconds(_http_date(120), 7) in (119, 120)
        assert _retry_after_seconds("0", 7) == 1          # floor survives
        assert _retry_after_seconds("99999999", 7) == 86_400  # cap survives
        assert _retry_after_seconds("garbage", 7) == 7


class TestResetDelayOneTable:
    @pytest.mark.parametrize("message, seconds", [
        ("Weekly usage limit reached. Resets in 6hr 29min.", 6 * 3600 + 29 * 60),
        ("resets in 2 hours 5 minutes", 2 * 3600 + 5 * 60),
        ("Limit hit; resets in 45s", 45.0),
        ('"quotaResetDelay": "1500ms"', 1.5),
        ("please retry after 12 seconds", 12.0),
        # Both grammars in one body: the explicit retry-after wins (pool precedence), not the
        # multi-hour quota window.
        ("Rate limited. Retry after 30s; resets in 4hr", 30.0),
    ])
    def test_credential_pool_and_error_context_agree(self, message, seconds):
        """The pooled-credential cooldown and the UI's error context read the same table, so the
        long-form "hours/minutes" grammar (which the pool used to miss) resolves at both sites."""
        import time
        from agent.credential_pool import _normalize_error_context

        assert reset_delay_from_message(message) == pytest.approx(seconds)
        normalized = _normalize_error_context({"message": message})
        assert normalized["reset_at"] - time.time() == pytest.approx(seconds, abs=2)

    def test_no_grammar_means_no_reset(self):
        from agent.credential_pool import _normalize_error_context

        assert reset_delay_from_message("resets in the future, maybe") is None
        assert "reset_at" not in _normalize_error_context({"message": "resets in the future, maybe"})


@pytest.mark.parametrize("host_zone", ["UTC", "Asia/Tokyo"])
def test_quota_429_naming_its_reset_waits_until_it_and_is_not_a_billing_wall(monkeypatch, host_zone):
    """Z.AI writes China time without a zone (#103038) and some gateways say "rests until": both name a window
    that reopens, on any host, and the classifier and the credential pool wait equally long. Someone else's
    zoneless time keeps the host's zone."""
    from agent.agent_runtime_helpers import extract_api_error_context
    from agent.error_classifier import FailoverReason, classify_api_error

    monkeypatch.setenv("TZ", host_zone)
    time.tzset()
    try:
        reset = datetime.now(UTC) + timedelta(hours=2)
        china = f"{reset.astimezone(timezone(timedelta(hours=8))):%Y-%m-%d %H:%M:%S}"
        for message in (f"Usage limit reached for 5 hour. Your limit will reset at {china}",
                        f"Weekly/Monthly Limit Exhausted. Your limit will reset at {china}",
                        f"Usage limit reached for 5 hour. Your limit will reset at {china} UTC +8",
                        f"Usage limit reached for 5 hour. Your limit will reset at {china} UTC (Asia/Shanghai)",
                        f"rests until {reset:%Y-%m-%dT%H:%M:%SZ} (quota)",
                        f"Rate limit exceeded. Your quota resets at {reset:%Y-%m-%d %H:%M:%S} UTC",
                        f"Usage limit reached for 5 hour. Your limit will reset at {reset:%Y-%m-%d %H:%M:%S} (UTC)",
                        f"Quota used up, resets at {reset.astimezone():%Y-%m-%d %H:%M:%S}"):
            error = Exception(message)
            error.status_code, error.body = 429, {"error": {"code": "1308", "message": message}}
            verdict = classify_api_error(error, provider="custom", model="m")
            assert (verdict.reason, verdict.retryable) == (FailoverReason.rate_limit, True), message
            for reset_at in (verdict.error_context["reset_at"], extract_api_error_context(error)["reset_at"]):
                assert abs(reset_at - reset.timestamp()) < 30, message
            if "resets at" in message or "will reset at" in message:  # the reader Kanban uses on a worker's output
                assert abs(reset_instant_from_message(message) - reset.timestamp()) < 30, message
    finally:
        monkeypatch.undo()
        time.tzset()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("zone", ["UTC-8", "GMT-8", "GMT+8"])
def test_local_reset_round_trips_when_utc_or_gmt_names_a_nonzero_offset(monkeypatch, zone):
    from agent.auxiliary_unavailable import format_local_reset

    monkeypatch.setenv("TZ", zone)
    time.tzset()
    try:
        reset = (datetime.now(UTC) + timedelta(hours=2)).replace(second=0, microsecond=0)
        message = f"Quota resets at {format_local_reset(reset.timestamp())}."
        assert reset_instant_from_message(message) == reset.timestamp()
        assert reset_delay_from_message(message) == pytest.approx(reset.timestamp() - time.time(), abs=2)
    finally:
        monkeypatch.undo()
        time.tzset()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("word", [" UTC", " (UTC)", " GMT", " Z"])
def test_a_reset_naming_utc_is_the_same_instant_in_every_form_and_host_zone(monkeypatch, word):
    now = datetime(2026, 11, 20, 7, 0, tzinfo=UTC).timestamp()
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        for when in ("at 2026-11-20 15:00{}", "Nov 20, 3pm{}", "Nov 20, 15:00{}", "at 3pm{} on Nov 20", "at 15:00{}"):
            assert reset_instant_from_message(f"Weekly limit hit, resets {when.format(word)}", now=now) == now + 8 * 3600, when
        china = reset_instant_from_message("Weekly limit hit, resets at 15:00 UTC+8", now=now)
        assert china != now + 8 * 3600, "a compound zone is not UTC"
    finally:
        monkeypatch.undo()
        time.tzset()
