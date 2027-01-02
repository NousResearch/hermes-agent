"""An unhandled route error must not cost the client its next request on the same connection."""
import http.client
import threading
import time

import pytest

from hermes_cli import web_server


@pytest.fixture
def port(monkeypatch):
    async def boom():
        raise RuntimeError("unhandled")

    async def fine():
        return {"ok": True}

    routes = web_server.app.router.routes
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "fixture-token")
    before = list(routes)
    for path, endpoint in (("/api/probe/boom", boom), ("/api/probe/fine", fine)):
        web_server.app.add_api_route(path, endpoint, methods=["POST"])
    routes[:] = routes[len(before):] + before  # ahead of the SPA catch-all
    config, server = web_server._build_uvicorn_server("127.0.0.1", 0)
    config.lifespan = "off"
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.started
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        routes[:] = before


def test_the_request_after_an_unhandled_500_reaches_the_server(port):
    """uvicorn drops the socket after the 500; http.client, like any pooled client, reuses it unless told not to."""
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    statuses = []
    for path in ("/api/probe/boom", "/api/probe/fine", "/api/probe/fine"):
        client.request("POST", path, body=b"{}", headers={"X-Hermes-Session-Token": "fixture-token"})
        response = client.getresponse()
        response.read()
        statuses.append((response.status, response.will_close))
    client.close()
    assert statuses == [(500, True), (200, False), (200, False)]
