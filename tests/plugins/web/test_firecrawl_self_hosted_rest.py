"""Self-hosted Firecrawl must not go through the pinned SDK's ``/v2/scrape`` body.

``firecrawl-py`` fills ``max_age`` / ``store_in_cache`` defaults into every scrape body, and
self-hosted Firecrawl >= 2.11.865 rejects those keys with HTTP 400 ``Unrecognized keys``
(firecrawl/firecrawl#6133, hermes-agent#162509). With ``FIRECRAWL_API_URL`` set the provider now
posts the REST body itself, so only the fields the caller set go out.
"""

import asyncio

from plugins.web.firecrawl import provider as firecrawl_provider


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _reset_client(monkeypatch):
    import tools.web_tools

    monkeypatch.setattr(tools.web_tools, "_firecrawl_client", None, raising=False)
    monkeypatch.setattr(tools.web_tools, "_firecrawl_client_config", None, raising=False)


def test_self_hosted_builds_rest_client_not_sdk(monkeypatch):
    _reset_client(monkeypatch)
    monkeypatch.setattr(
        firecrawl_provider, "_env",
        lambda name: {"FIRECRAWL_API_URL": "http://firecrawl.local"}.get(name, ""),
    )

    def _boom(**_kwargs):
        raise AssertionError("SDK path should not run for a self-hosted URL")

    monkeypatch.setattr(firecrawl_provider, "Firecrawl", _boom)
    client = firecrawl_provider._get_firecrawl_client()

    assert isinstance(client, firecrawl_provider._SelfHostedFirecrawlClient)
    assert client.api_url == "http://firecrawl.local"


def test_self_hosted_scrape_omits_sdk_cache_defaults(monkeypatch):
    captured = {}

    def _fake_post(url, *, json, headers, timeout):
        captured.update(url=url, json=json, headers=headers, timeout=timeout)
        return _Response({"success": True, "data": {"markdown": "# ok"}})

    monkeypatch.setattr(firecrawl_provider.httpx, "post", _fake_post)
    client = firecrawl_provider._SelfHostedFirecrawlClient(api_url="http://firecrawl.local")
    result = client.scrape(url="https://example.com", formats=["markdown"], timeout=60_000)

    assert result["success"] is True
    assert captured["url"] == "http://firecrawl.local/v2/scrape"
    assert captured["json"] == {"url": "https://example.com", "formats": ["markdown"], "timeout": 60_000}
    assert "maxAge" not in captured["json"]
    assert "storeInCache" not in captured["json"]
    assert captured["headers"] == {"Content-Type": "application/json"}


def test_self_hosted_client_sends_bearer_when_key_also_set(monkeypatch):
    captured = {}

    def _fake_post(url, *, json, headers, timeout):
        captured.update(url=url, json=json, headers=headers)
        return _Response({"success": True, "data": {"web": []}})

    monkeypatch.setattr(firecrawl_provider.httpx, "post", _fake_post)
    client = firecrawl_provider._SelfHostedFirecrawlClient(api_url="http://firecrawl.local", api_key="fc-key")
    client.search(query="firecrawl", limit=1)

    assert captured["url"] == "http://firecrawl.local/v2/search"
    assert captured["json"] == {"query": "firecrawl", "limit": 1}
    assert captured["headers"] == {"Content-Type": "application/json", "Authorization": "Bearer fc-key"}


def test_direct_cloud_key_still_uses_the_sdk(monkeypatch):
    _reset_client(monkeypatch)
    monkeypatch.setattr(
        firecrawl_provider, "_env",
        lambda name: {"FIRECRAWL_API_KEY": "fc-test"}.get(name, ""),
    )
    sentinel = object()
    created = {}

    def _sdk(**kwargs):
        created.update(kwargs)
        return sentinel

    monkeypatch.setattr(firecrawl_provider, "Firecrawl", _sdk)
    assert firecrawl_provider._get_firecrawl_client() is sentinel
    assert created == {"api_key": "fc-test"}


def test_scrape_one_self_hosted_returns_markdown(monkeypatch):
    monkeypatch.setattr(firecrawl_provider, "check_website_access", lambda url: None)
    monkeypatch.setattr(firecrawl_provider, "is_safe_url", lambda url: True)

    class _Client:
        def scrape(self, **_kwargs):
            return {
                "success": True,
                "data": {
                    "markdown": "# Example Domain",
                    "metadata": {"title": "Example Domain", "url": "https://example.com", "statusCode": 200},
                },
            }

    monkeypatch.setattr(firecrawl_provider, "_get_firecrawl_client", lambda _capability=None: _Client())
    entry = asyncio.run(firecrawl_provider._scrape_one("https://example.com", ["markdown"], "markdown"))

    assert entry["content"] == "# Example Domain"
    assert entry["title"] == "Example Domain"
    assert not entry.get("error")
