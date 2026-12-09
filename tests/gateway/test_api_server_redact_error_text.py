"""Tests for the API server's redaction of exception text sent to HTTP clients."""

from unittest.mock import patch

from gateway.platforms.api_server import _redact_api_error_text


# ---------------------------------------------------------------------------
# _redact_api_error_text — guards every outward error site (envelopes, SSE
# error events, cron-endpoint 500 bodies) that routes raw exception text to
# authenticated HTTP clients. #37733
# ---------------------------------------------------------------------------


class TestRedactApiErrorText:
    def test_masks_secret_value_but_preserves_structure(self):
        secret = "sk-api-server-leak-1234567890"
        out = _redact_api_error_text(Exception(f"auth failed OPENAI_API_KEY={secret}"))
        assert secret not in out
        assert "OPENAI_API_KEY=" in out

    def test_redacts_regardless_of_global_redaction_setting(self):
        # force=True must mask even when global redaction is disabled.
        secret = "sk-forced-redaction-0987654321"
        with patch("agent.redact._REDACT_ENABLED", False):
            out = _redact_api_error_text(Exception(f"boom AWS_SECRET_ACCESS_KEY={secret}"))
        assert secret not in out

    def test_limit_truncates_after_redaction(self):
        assert len(_redact_api_error_text("x" * 500, limit=50)) == 50

    def test_folds_newlines_to_spaces(self):
        # #133848: aiohttp refuses header values containing control characters
        # ("Forbidden control character detected in headers"), and this text is
        # written into the X-Hermes-Error response header verbatim.
        out = _redact_api_error_text("reasons):\nModel blocked by guardrail")
        assert out == "reasons): Model blocked by guardrail"

    def test_no_control_characters_survive(self):
        out = _redact_api_error_text("a\r\nb\rc\nd\te\x00f\x7fg\x1bh")
        assert not [c for c in out if ord(c) < 0x20 or ord(c) == 0x7F]

    def test_limit_applies_to_folded_text(self):
        out = _redact_api_error_text("x" * 100 + "\n" + "y" * 100, limit=50)
        assert len(out) == 50
        assert "\n" not in out
