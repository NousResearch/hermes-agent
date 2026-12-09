"""A token a CDP gateway carries in the URL path is masked wherever the endpoint is echoed (#158758)."""

import json

import pytest
import requests
from urllib3 import HTTPSConnectionPool
from urllib3.exceptions import MaxRetryError

from agent.redaction.cdp_path import redact_cdp_url
from tools import browser_cdp_tool

TOKEN = "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9T0u1V2w3X4y5Z6a7B8c9D0e1F2"
TARGET_ID = "0a1b2c3d-4e5f-4789-abcd-ef0123456789"
URL = f"https://cdp.example.com/{TOKEN}"
# urllib3 names only the path of the failed request, without the scheme or host.
_POOL_ERROR = str(requests.exceptions.ConnectionError(
    MaxRetryError(HTTPSConnectionPool("cdp.example.com", 443), f"/{TOKEN}/json/version", "refused")))
_KEPT = [
    "http://127.0.0.1:9222",
    "http://127.0.0.1:9222/json/version",
    f"ws://localhost:9222/devtools/browser/{TARGET_ID}",
    "ws://127.0.0.1:9222/devtools/page/8F1A2B3C4D5E6F708192A3B4C5D6E7F8",
    "https://cdp.example.com/" + "a" * 31,
    "wss://chrome-1234567890.us-east-1.cdp.example.com/json/version",
]


@pytest.mark.parametrize("redaction_on", [True, False])
@pytest.mark.parametrize(
    "text",
    [
        f"{URL}/json/version",
        f"Cannot connect to host {URL} ssl:default",
        f"({URL}).",
        f"HTTPS://CDP.EXAMPLE.COM/{TOKEN}",
        f"https://cdp.example.com/{TOKEN}?session=1",
        f"wss://cdp.example.com/{TOKEN}/devtools/browser/{TARGET_ID}",
        f"wss://cdp.example.com/devtools/browser/{TOKEN}",
        _POOL_ERROR,
        *_KEPT,
    ],
)
def test_path_token_is_masked_and_chrome_urls_are_kept(text, redaction_on, monkeypatch):
    # CDP tokens are pure credentials: masked even with security.redact_secrets off.
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", redaction_on)
    out = redact_cdp_url(text)
    if text in _KEPT:
        assert out == text
    else:
        assert TOKEN not in out and "***" in out, out
        assert TARGET_ID in out or TARGET_ID not in text


@pytest.mark.parametrize("endpoint", [
    f"http://127.0.0.1:1/{TOKEN}",  # discovery failed: the resolver hands back the raw endpoint
    f"ws://127.0.0.1:1/{TOKEN}",    # nothing listening: the connect error names the endpoint
])
def test_browser_cdp_errors_do_not_echo_the_token(endpoint, monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    monkeypatch.setattr(browser_cdp_tool, "_resolve_cdp_endpoint", lambda: endpoint)
    result = json.loads(browser_cdp_tool.browser_cdp(method="Browser.getVersion", timeout=5))
    assert "error" in result and TOKEN not in json.dumps(result), result


def test_browser_cdp_logs_do_not_echo_the_token(monkeypatch, caplog):
    """The log channel is masked too: the RedactingFormatter does not know CDP path tokens."""
    import logging

    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    endpoint = f"ws://127.0.0.1:1/{TOKEN}"
    monkeypatch.setattr(browser_cdp_tool, "_resolve_cdp_endpoint", lambda: endpoint)
    monkeypatch.setattr(browser_cdp_tool, "_WS_AVAILABLE", True)

    def raiser(exc_type):
        def fail(coro):
            coro.close()
            raise exc_type(f"at {endpoint}")
        return fail

    with caplog.at_level(logging.DEBUG, logger="tools.browser_cdp_tool"):
        monkeypatch.setattr(browser_cdp_tool, "_run_async", raiser(RuntimeError))
        assert browser_cdp_tool._current_page_private_url(endpoint, None) is not None
        monkeypatch.setattr(browser_cdp_tool, "_run_async", raiser(LookupError))
        result = browser_cdp_tool.browser_cdp(method="Browser.getVersion", timeout=5)
    assert "Unexpected error" in result and TOKEN not in result
    messages = [record.getMessage() for record in caplog.records]
    assert any("page-URL probe failed" in m for m in messages) and any("unexpected error" in m for m in messages)
    assert TOKEN not in "\n".join(messages) and TOKEN not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_redact_cdp_url_masks_every_query_credential_and_maps_none_to_empty():
    out = redact_cdp_url("wss://provider.example/session?token=aaa-secret&apikey=bbb-secret")
    assert "aaa-secret" not in out and "bbb-secret" not in out
    assert redact_cdp_url(None) == ""
