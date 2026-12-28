"""A 403 written by a WAF/CDN in front of the provider is not an API-key rejection (#53099, #70566).

A relay that blocks the SDK User-Agent answers ``403 Your request was blocked.``; Cloudflare's
browser challenge answers 403 HTML. Both used to classify as ``auth`` and print key guidance.
"""
import pytest

from agent.error_classifier import FailoverReason, classify_api_error


class _APIError(Exception):
    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize("body", [
    "Error code: 403 - Your request was blocked.",
    "<!doctype html><html><body>Enable JavaScript and cookies to continue</body></html>",
    "<!doctype html><html><script src='/cdn-cgi/challenge-platform/h/g/orchestrate/chl_page'></script></html>",
])
def test_403_waf_block_is_upstream_blocked_not_auth(body):
    result = classify_api_error(_APIError(body, 403), provider="openai-api")
    assert result.reason == FailoverReason.upstream_blocked
    assert result.retryable is False and result.should_fallback is True
    assert result.should_rotate_credential is False and result.is_auth is False


@pytest.mark.parametrize("body, status, reason", [
    ("<html><title>Forbidden</title><body>Access denied</body></html>", 403, FailoverReason.auth),
    ("<html>Enable JavaScript and cookies to continue</html>", 401, FailoverReason.auth),
])
def test_generic_403_and_all_401_keep_auth(body, status, reason):
    assert classify_api_error(_APIError(body, status), provider="openai-api").reason == reason



@pytest.mark.parametrize("status,body", [
    (None, "aipass returned 403  [439031 bytes] {server=cloudflare cf-ray=a6d6734089cd14cf-BKK} — <!DOCTYPE html><title>Attention Required! | Cloudflare</title>"),
    (502, '{"error":{"message":"aipass returned 403  [282 bytes] {server=cloudflare via=1.1 google cf-ray=a6d677ea5f1414cf-BKK} — <!doctype html><title>403</title>403 Forbidden","code":"upstream_error"}}'),
])
def test_bridge_wrapped_waf_403_fails_fast(status, body):
    """KAN-483: aipass-web-bridge wraps upstream WAF 403 in 502 or statusless stream errors."""
    classified = classify_api_error(_APIError(body, status), provider="aipass-web-bridge")
    assert classified.reason == FailoverReason.upstream_blocked
    assert classified.retryable is False
    assert classified.should_fallback is True
