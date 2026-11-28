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


# A local guard-proxy rejects the request BODY by pattern scan (#DIAG-COMMANDCODE-01): the
# credential never reached the provider, so the failure must not be reported as an auth error.
_GUARD_BODY = (
    '{"error": "guard-proxy blocked this request: pattern ETH_PRIVATE_KEY detected in request '
    'body. Request was NOT forwarded.", "pattern": "ETH_PRIVATE_KEY"}'
)


def test_403_guard_proxy_body_scan_is_not_auth():
    result = classify_api_error(_APIError(_GUARD_BODY, 403), provider="commandcode")
    assert result.reason == FailoverReason.upstream_blocked
    assert result.is_auth is False and result.should_rotate_credential is False
    assert result.should_fallback is True


@pytest.mark.parametrize("body", [
    '{"error": {"message": "Invalid API key", "type": "invalid_request_error"}}',
    '{"error": "Forbidden", "status": 403}',
])
def test_403_without_guard_marker_stays_auth(body):
    assert classify_api_error(_APIError(body, 403), provider="commandcode").reason == FailoverReason.auth
