"""Invariants for the shared retry-delay parsers in ``agent/retry_utils.py``.

Cluster: every consumer of ``Retry-After`` / free-text reset grammars goes through one parser,
so an HTTP-date header or a "resets in 2 hours 5 minutes" body yields the same wait everywhere.
"""

import os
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


class TestAbsoluteTimestampParsing:
    @pytest.mark.platforms("posix")  # time.tzset() is POSIX-only
    def test_naive_iso_reset_at_is_utc_not_host_local(self):
        """A timezone-less ISO reset_at from a provider must read as UTC.

        datetime.timestamp() interprets a naive datetime in the host's local
        zone, so a non-UTC host benched or released credentials off by the
        host offset. Run under a non-UTC zone so the regression is real.
        """
        from agent.credential_pool_errors import _normalize_error_context
        from agent.credential_pool_timestamps import _parse_absolute_timestamp

        original_tz = os.environ.get("TZ")
        try:
            os.environ["TZ"] = "Asia/Shanghai"
            time.tzset()
            # The process zone really moved to UTC+8, so a host-local read differs.
            assert time.timezone == -8 * 3600
            utc_epoch = datetime(2030, 1, 1, tzinfo=UTC).timestamp()
            assert _parse_absolute_timestamp("2030-01-01T00:00:00") == utc_epoch
            # The offset-bearing forms were never ambiguous.
            assert _parse_absolute_timestamp("2030-01-01T00:00:00Z") == utc_epoch
            assert _parse_absolute_timestamp("2030-01-01T08:00:00+08:00") == utc_epoch
            assert _normalize_error_context({"reset_at": "2030-01-01T00:00:00"})["reset_at"] == utc_epoch
        finally:
            if original_tz is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = original_tz
            time.tzset()

    @pytest.mark.platforms("posix")  # time.tzset() is POSIX-only
    def test_naive_iso_sibling_expiry_parsers_agree_on_utc(self, monkeypatch):
        """The sibling credential-seam parsers must read a naive expiry as UTC too."""
        from agent.credential_pool import seeding
        import hermes_cli.auth as auth_mod
        from hermes_cli import auth_minimax
        from hermes_cli import nous_account

        original_tz = os.environ.get("TZ")
        try:
            os.environ["TZ"] = "Asia/Shanghai"
            time.tzset()
            assert time.timezone == -8 * 3600
            utc_epoch = datetime(2030, 1, 1, tzinfo=UTC).timestamp()
            assert nous_account._parse_iso_timestamp("2030-01-01T00:00:00") == utc_epoch
            assert auth_mod._parse_iso_timestamp("2030-01-01T00:00:00") == utc_epoch

            # One hour ahead, naive: UTC says fresh; a UTC+8 host-local read says expired.
            fresh_naive = (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S")
            fresh_state = {"access_token": "token", "expires_at": fresh_naive}
            monkeypatch.setattr(auth_mod, "get_provider_auth_state", lambda provider: fresh_state)
            assert auth_minimax._minimax_token_is_fresh(fresh_state) is True
            assert auth_mod.get_minimax_oauth_auth_status()["logged_in"] is True

            seeded = {}
            future_state = {"access_token": "token", "expires_at": "2030-01-01T00:00:00"}
            monkeypatch.setattr(auth_mod, "get_provider_auth_state", lambda provider: future_state)
            seeding._seed_minimax_singleton(
                SimpleNamespace(upsert=lambda source, payload: seeded.update(source=source, payload=payload))
            )
            assert seeded["source"] == "oauth"
            assert seeded["payload"]["expires_at_ms"] == int(utc_epoch * 1000)
        finally:
            if original_tz is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = original_tz
            time.tzset()


    def test_minimax_seed_keeps_credential_when_expiry_is_not_iso(self, monkeypatch):
        """MiniMax seeding reads ISO-only expiries; a junk value keeps the credential.

        The credential-pool parser also accepts numeric epoch strings, and NaN
        reaches int() as a non-finite value, which aborts the whole seed instead
        of retaining the credential with an unknown expiry.
        """
        from agent.credential_pool import seeding
        import hermes_cli.auth as auth_mod

        for raw in ("NaN", "1893456000000"):
            seeded = {}
            state = {"access_token": "token", "expires_at": raw}
            monkeypatch.setattr(auth_mod, "get_provider_auth_state", lambda provider, s=state: s)
            seeding._seed_minimax_singleton(
                SimpleNamespace(upsert=lambda source, payload: seeded.update(source=source, payload=payload))
            )
            assert seeded["source"] == "oauth"
            assert seeded["payload"]["expires_at_ms"] is None
            assert seeded["payload"]["access_token"] == "token"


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
                        f"rests until {reset:%Y-%m-%dT%H:%M:%SZ} (quota)",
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
