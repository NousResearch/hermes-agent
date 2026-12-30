"""Invariants for the shared retry-delay parsers in ``agent/retry_utils.py``.

Cluster: every consumer of ``Retry-After`` / free-text reset grammars goes through one parser,
so an HTTP-date header or a "resets in 2 hours 5 minutes" body yields the same wait everywhere.
"""

from datetime import datetime, timedelta, timezone, UTC
from email.utils import format_datetime
import os
import time
from types import SimpleNamespace

import pytest

from agent.retry_utils import parse_retry_after_seconds, reset_delay_from_message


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
            utc_epoch = datetime(2030, 1, 1, tzinfo=timezone.utc).timestamp()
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
        import agent.credential_pool.seeding as seeding
        import hermes_cli.auth as auth_mod
        import hermes_cli.auth_minimax as auth_minimax
        import hermes_cli.nous_account as nous_account

        original_tz = os.environ.get("TZ")
        try:
            os.environ["TZ"] = "Asia/Shanghai"
            time.tzset()
            assert time.timezone == -8 * 3600
            utc_epoch = datetime(2030, 1, 1, tzinfo=timezone.utc).timestamp()
            assert nous_account._parse_iso_timestamp("2030-01-01T00:00:00") == utc_epoch
            assert auth_mod._parse_iso_timestamp("2030-01-01T00:00:00") == utc_epoch

            # One hour past, naive: UTC says expired; a UTC+8 host-local read says fresh.
            expired_naive = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S")
            expired_state = {"access_token": "token", "expires_at": expired_naive}
            monkeypatch.setattr(auth_mod, "get_provider_auth_state", lambda provider: expired_state)
            assert auth_minimax._minimax_token_is_fresh(expired_state) is False
            assert auth_mod.get_minimax_oauth_auth_status()["logged_in"] is False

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
