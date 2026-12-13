"""The /model catalog is fetched only when a picker opens on a stale copy, as one conditional request,
and an idle gateway never asks for it. A real loopback server stands in for the catalog host."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gateway.run import GatewayRunner


def _manifest(*model_ids: str) -> dict:
    return {"version": 1, "providers": {"nous": {"models": [{"id": mid} for mid in model_ids]}}}


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    """A catalog host that honours ``If-None-Match`` and records every request it gets."""
    state = {"body": _manifest("vendor/a"), "etag": '"v1"', "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            sent = self.headers.get("If-None-Match")
            status = 304 if sent == state["etag"] else 200
            state["requests"].append((self.path, sent, status))
            self.send_response(status)
            self.send_header("ETag", state["etag"])
            self.end_headers()
            if status == 200:
                self.wfile.write(json.dumps(state["body"]).encode())

        def log_message(self, *_args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/model-catalog.json"
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(f"model_catalog:\n  url: {url}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli import model_catalog
    monkeypatch.setattr(model_catalog, "DEFAULT_CATALOG_FALLBACK_URLS", ())
    model_catalog.reset_cache()
    yield state
    httpd.shutdown()
    model_catalog.reset_cache()


@pytest.mark.asyncio
async def test_an_idle_gateway_makes_no_catalog_requests(catalog, monkeypatch):
    """Every background watcher a gateway start spawns runs through more than a TTL of compressed
    time with no picker open; the catalog host sees nothing."""
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._failed_platforms = {}
    factories: list = []
    monkeypatch.setattr(runner, "_spawn_supervised", lambda factory, name, **_kw: factories.append(factory),
                        raising=False)
    monkeypatch.setattr(runner, "_spawn_reconnect_watcher", lambda **_kw: None, raising=False)
    monkeypatch.setattr(runner, "_scale_to_zero_should_arm", lambda: False, raising=False)
    runner._start_spawn_background_watchers()

    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda _delay, result=None: real_sleep(0, result))
    tasks = [asyncio.ensure_future(factory()) for factory in factories]
    await real_sleep(1.0)
    runner._running = False
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

    assert catalog["requests"] == []
