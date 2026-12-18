"""Regression for #168347: web_search / web_extract error payloads must redact reflected API keys."""

from __future__ import annotations

import asyncio

from plugins.web import _common as web_common
from plugins.web.firecrawl import provider as firecrawl_provider


def test_firecrawl_search_redacts_reflected_api_keys(monkeypatch):
    """Firecrawl search errors must redact both prefix-matched keys and the active
    FIRECRAWL_API_KEY even when security.redact_secrets is disabled."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    sk_key = "sk-test-firecrawl-demo-0001"
    custom_key = "custom-firecrawl-secret-9988"
    monkeypatch.setattr(firecrawl_provider, "_use_keyless_ring", lambda _cap=None: False)
    monkeypatch.setattr(firecrawl_provider, "_env", lambda name: custom_key if name == "FIRECRAWL_API_KEY" else "")

    class _FailingClient:
        def search(self, **_kwargs):
            raise RuntimeError(
                f"Unauthorized: invalid api key: {sk_key} and custom {custom_key} (rejected)"
            )

    monkeypatch.setattr(firecrawl_provider, "_get_firecrawl_client", lambda _cap=None: _FailingClient())
    result = firecrawl_provider.FirecrawlWebSearchProvider().search("test query")

    assert result["success"] is False
    assert sk_key not in result["error"]
    assert custom_key not in result["error"]


def test_firecrawl_scrape_error_redacts_reflected_api_keys(monkeypatch):
    """Firecrawl _scrape_one errors must redact reflected API keys."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    custom_key = "custom-firecrawl-scrape-7766"
    monkeypatch.setattr(firecrawl_provider, "check_website_access", lambda _url: None)
    monkeypatch.setattr(firecrawl_provider, "is_safe_url", lambda _url: True)
    monkeypatch.setattr(firecrawl_provider, "_env", lambda name: custom_key if name == "FIRECRAWL_API_KEY" else "")

    class _FailingClient:
        def scrape(self, **_kwargs):
            raise RuntimeError(f"HTTP 401 Authorization: Bearer fc-1234567890abcdef / {custom_key}")

    monkeypatch.setattr(firecrawl_provider, "_get_firecrawl_client", lambda _cap=None: _FailingClient())
    entry = asyncio.run(firecrawl_provider._scrape_one("https://example.com/page", ["markdown"], "markdown"))

    assert entry.get("error")
    assert "fc-1234567890abcdef" not in entry["error"]
    assert custom_key not in entry["error"]


def test_web_common_error_builders_redact_reflected_credentials(monkeypatch):
    """Shared web provider error builders must force-redact reflected credentials."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    token = "tvly-prod-1234567890abcdef"
    fail = web_common.search_fail(f"Upstream 401 echoed Bearer {token}")
    page = web_common.page_error("https://example.com", f"Upstream 401 echoed Bearer {token}")

    assert token not in fail["error"]
    assert token not in page["error"]
