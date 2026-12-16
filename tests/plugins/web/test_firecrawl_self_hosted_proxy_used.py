"""Regression tests for self-hosted Firecrawl's unproxied metadata."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from plugins.web.firecrawl import provider
from tools import web_tools
from tools import tool_backend_helpers


@pytest.mark.parametrize("key", ["", "test-firecrawl-key"])
def test_self_hosted_scrape_returns_first_response(monkeypatch, public_dns, key):
    requests = []

    class FirecrawlHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body, self.headers.get("Authorization")))
            if len(requests) != 1:
                self.send_error(429)
                return
            payload = json.dumps(
                {
                    "success": True,
                    "data": {
                        "markdown": "# Example",
                        "metadata": {
                            "url": "https://example.com/",
                            "sourceURL": "https://example.com/",
                            "statusCode": 200,
                            "proxyUsed": "none",
                        },
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), FirecrawlHandler) as server:
        env = {
            "FIRECRAWL_API_URL": f"http://127.0.0.1:{server.server_port}",
            "FIRECRAWL_API_KEY": key,
        }
        monkeypatch.setattr(provider, "_env", lambda name: env.get(name, ""))
        monkeypatch.setattr(tool_backend_helpers, "read_web_capability_selection", lambda _: "firecrawl")
        monkeypatch.setattr(provider, "check_website_access", lambda _: None)
        monkeypatch.setattr(web_tools, "_firecrawl_client", None)
        monkeypatch.setattr(web_tools, "_firecrawl_client_config", None)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = asyncio.run(
                provider._scrape_one("https://example.com/", ["markdown"], "markdown")
            )
        finally:
            server.shutdown()
            thread.join(timeout=5)

    assert not result.get("error"), result
    assert result["content"] == "# Example"
    assert result["metadata"]["proxyUsed"] is None
    assert requests == [
        (
            "/v2/scrape",
            {"url": "https://example.com/", "formats": ["markdown"], "timeout": 60_000},
            f"Bearer {key}" if key else None,
        )
    ]
