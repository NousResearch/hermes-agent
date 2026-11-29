"""Real config, dispatch and local HTTP must preserve web billing boundaries."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
import httpx


@pytest.fixture
def local_gateway(monkeypatch):
    from tools import managed_tool_gateway

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, dict(self.headers), body))
            if self.path == "/v2/search":
                status = 200
                payload = {"success": True, "data": {"web": [{
                    "title": "Local fixture", "url": "https://example.test", "description": "fixture",
                }]}}
            else:
                status, payload = 503, {"error": "local test outage"}
            content = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("TOOL_GATEWAY_USER_TOKEN", "test-nous-token")
    monkeypatch.setenv("FIRECRAWL_GATEWAY_URL", base)
    # Only entitlement is stubbed: route and credential resolution remain real.
    monkeypatch.setattr(managed_tool_gateway, "managed_nous_tools_enabled", lambda **kw: True)

    # CI omits the firecrawl extra; stand in for the SDK, still over real HTTP.
    class FirecrawlSDK:
        def __init__(self, api_key, api_url):
            self.api_key, self.api_url = api_key, api_url

        def search(self, query, limit):
            response = httpx.post(
                f"{self.api_url}/v2/search", json={"query": query, "limit": limit},
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            return response.json()

    monkeypatch.setattr("plugins.web.firecrawl.provider.Firecrawl", FirecrawlSDK)
    monkeypatch.setattr("tools.web_tools._firecrawl_client", None, raising=False)
    try:
        yield requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_managed_nous_search_serves_from_firecrawl(monkeypatch, tmp_path, local_gateway):
    """A ``nous`` search selection is served by the managed Firecrawl gateway: one billed
    call, and no per-call fallback layer (the retired free fast-search tier's rescue path)."""
    from hermes_cli.config import atomic_config_write
    from tools import web_tools
    from tests.tools.conftest import register_all_web_providers

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    atomic_config_write(tmp_path / "config.yaml", {
        "web": {"backend": "nous", "keyless_rescue": False, "cache_enabled": True},
    })
    for key in ("GEMINI_API_KEY", "EXA_API_KEY", "FIRECRAWL_API_KEY", "FIRECRAWL_API_URL"):
        monkeypatch.delenv(key, raising=False)
    register_all_web_providers()

    assert web_tools._get_search_backend() == "firecrawl"
    assert web_tools._get_extract_backend() == "firecrawl"

    result = json.loads(web_tools.web_search_tool("local fixture", limit=3))
    assert result["success"] is True, result
    assert [(path, headers["Authorization"]) for path, headers, _ in local_gateway] == [
        ("/v2/search", "Bearer test-nous-token"),
    ]
    assert "fallback_from" not in result["data"]


def test_unentitled_managed_search_fails_without_billed_fallback(monkeypatch, tmp_path, local_gateway):
    """Without entitlement the gateway stays closed: no billed fallback, no call at all."""
    from hermes_cli.config import atomic_config_write
    from tools import managed_tool_gateway, web_tools
    from tests.tools.conftest import register_all_web_providers

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    atomic_config_write(tmp_path / "config.yaml", {"web": {"backend": "nous", "keyless_rescue": False}})
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("TOOL_GATEWAY_USER_TOKEN", raising=False)
    monkeypatch.setattr(managed_tool_gateway, "managed_nous_tools_enabled", lambda **kw: False)
    register_all_web_providers()

    result = json.loads(web_tools.web_search_tool("local fixture", limit=3))
    assert not result.get("success"), result
    assert local_gateway == []


@pytest.mark.parametrize("removed", ["tavily", "perplexity"])
@pytest.mark.parametrize("key", ["backend", "search_backend"])
def test_removed_provider_names_never_reach_the_gateway(monkeypatch, tmp_path, local_gateway, removed, key):
    """Config naming a removed provider dispatches nowhere: no silent rerouting to the
    managed gateway, and no keyless-ring network traffic from a test."""
    from hermes_cli.config import atomic_config_write
    from tools import web_tools
    from tests.tools.conftest import register_all_web_providers

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    atomic_config_write(tmp_path / "config.yaml", {
        "web": {key: removed, "keyless_rescue": False, "keyless_fallback": False},
    })
    register_all_web_providers()

    assert not json.loads(web_tools.web_search_tool("local fixture", limit=3)).get("success")
    assert local_gateway == []