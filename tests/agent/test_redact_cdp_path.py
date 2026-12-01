"""A token a CDP gateway carries in the URL path is masked wherever the endpoint is echoed (#158758)."""

import json

import pytest
import requests
from urllib3 import HTTPSConnectionPool
from urllib3.exceptions import MaxRetryError

from agent.redact import redact_cdp_url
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
