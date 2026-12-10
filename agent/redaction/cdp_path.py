"""Masking for CDP/browser endpoint URLs before they are logged.

Some CDP gateways carry the access token in the URL path (``https://cdp.example.com/<token>``),
and urllib3 errors repeat it (``with url: /<token>/json/version``), so a resolved-endpoint log
line printed it whole (#158758). A 32+ char path segment is masked; the host after ``//`` never
is, and Chrome's own ``/devtools/<kind>/<id>`` (a UUID or 32 hex chars) is kept.
"""

import re

from agent.redaction.lazy_pattern import lazy_compile

_CDP_PATH_TOKEN_RE = lazy_compile(
    r"(/devtools/[a-z_]+/(?:[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}|[0-9A-Fa-f]{32}))"
    r"(?![^/\s?#'\"<>])|(?<=/)(?<!://)[^/\s?#'\"<>]{32,}"
)


def mask_cdp_path_tokens(text: str) -> str:
    """Replace each token-length CDP URL path segment with ``***``."""
    return _CDP_PATH_TOKEN_RE.sub(lambda m: m.group(1) or "***", text)


def redact_cdp_url(value: object) -> str:
    """Mask secrets in a CDP/browser endpoint URL before it is logged.

    Unlike ``redact_sensitive_text`` (which passes web-URL query params and
    ``user:pass@`` through for OAuth callbacks / magic links), CDP discovery
    tokens are pure credentials, so this opts INTO both URL redactors and masks long path segments.
    """
    from agent.redact import _URL_USERINFO_RE, _URL_WITH_QUERY_RE, _redact_query_string, redact_sensitive_text

    text = redact_sensitive_text("" if value is None else str(value))
    if not text:
        return text
    text = _URL_WITH_QUERY_RE.sub(
        lambda m: f"{m.group(1)}://{m.group(2)}{m.group(3)}?{_redact_query_string(m.group(4))}{m.group(5) or ''}",
        text,
    )
    text = mask_cdp_path_tokens(text)
    return _URL_USERINFO_RE.sub(lambda m: f"{m.group(1)}://{m.group(2)}:***@", text)
