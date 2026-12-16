"""Regression tests for self-hosted Firecrawl ``metadata.proxyUsed == 'none'`` (#171249)."""

import asyncio

from plugins.web.firecrawl import provider as firecrawl_provider


def test_scrape_falls_back_to_rest_when_sdk_rejects_proxy_used_none(monkeypatch):
    class _FailingSdkClient:
        api_url = "http://127.0.0.1:3002"
        api_key = "fc-local"

        def scrape(self, **_kwargs):
            raise ValueError(
                "1 validation error for Document\nmetadata.proxy_used\n"
                "  Input should be 'basic' or 'stealth' [type=literal_error, input_value='none', input_type=str]"
            )

    captured = {}

    class _FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "success": True,
                "data": {
                    "markdown": "# Example Domain",
                    "metadata": {
                        "title": "Example Domain",
                        "url": "https://example.com/",
                        "sourceURL": "https://example.com/",
                        "statusCode": 200,
                        "proxyUsed": "none",
                    },
                },
            }

    def _fake_post(endpoint, json=None, headers=None, timeout=None):
        captured["endpoint"] = endpoint
        captured["json"] = json
        captured["headers"] = headers
        return _FakeResponse()

    monkeypatch.setattr(firecrawl_provider, "_get_firecrawl_client", lambda _cap=None: _FailingSdkClient())
    monkeypatch.setattr(firecrawl_provider.httpx, "post", _fake_post)
    monkeypatch.setattr(firecrawl_provider, "check_website_access", lambda _url: None)
    monkeypatch.setattr(firecrawl_provider, "is_safe_url", lambda _url: True)

    entry = asyncio.run(firecrawl_provider._scrape_one("https://example.com/", ["markdown"], "markdown"))

    assert not entry.get("error")
    assert entry["content"] == "# Example Domain"
    assert entry["metadata"]["proxyUsed"] is None
    assert captured["endpoint"] == "http://127.0.0.1:3002/v2/scrape"
    assert captured["headers"]["Authorization"] == "Bearer fc-local"
