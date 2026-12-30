"""A loopback ``oauth.redirect_uri`` is where the provider sends the browser, so Hermes must listen there (#99503)."""

from __future__ import annotations

import asyncio
import socket
import threading
import urllib.request

import pytest

from tests.waiting import async_wait_until
from tools.mcp.auth import force_interactive_oauth, prepare_oauth_config
from tools.mcp.auth.coordinator import build_provider_kwargs

pytest.importorskip("mcp.client.auth.oauth2")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _can_bind(port: int) -> bool:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


@pytest.mark.parametrize("surface", ["cli", "desktop"])
def test_approval_sent_to_the_configured_uri_completes_the_login(surface, monkeypatch):
    from tools.connectors.mcp_oauth import choose_callback_receiver
    from tools.mcp.auth import flows

    port = _free_port()
    oauth = {"redirect_uri": f"http://localhost:{port}/callback", "timeout": 10, "cimd": False}
    flow = flows.DashboardOAuthFlow("f1", "srv", "", "")
    if surface == "desktop":
        assert choose_callback_receiver(flow, {"oauth": oauth}, "http://127.0.0.1:1/callback") is None
        monkeypatch.setattr(flows, "get_dashboard_oauth_flow", lambda: flow)
    cfg, storage = prepare_oauth_config("srv", "https://mcp.example.com/mcp", oauth)
    kwargs = build_provider_kwargs(cfg, storage, ssh_proxy_hint=True)
    advertised = str(kwargs["client_metadata"].redirect_uris[0])
    assert advertised == oauth["redirect_uri"]
    monkeypatch.setattr(flows, "_paste_callback_reader", lambda *a: None)

    def approve():
        for _ in range(100):
            try:
                urllib.request.urlopen(f"{advertised}?code=abc&state=s", timeout=2).read()
                return
            except OSError:
                threading.Event().wait(0.1)

    threading.Thread(target=approve, daemon=True).start()
    with force_interactive_oauth():
        result = asyncio.run(kwargs["callback_handler"]())
    assert "abc" in (getattr(result, "code", None), *(result if isinstance(result, tuple) else ()))


def test_canceling_a_desktop_sign_in_frees_the_configured_port(monkeypatch):
    """The listener used to hold the port for the rest of ``oauth.timeout``, so a retry could not start."""
    from tools.mcp.auth import flows

    port = _free_port()
    flow = flows.DashboardOAuthFlow("f1", "srv", "", "")
    monkeypatch.setattr(flows, "get_dashboard_oauth_flow", lambda: flow)

    async def cancel_while_waiting():
        waiting = asyncio.create_task(flows._make_callback_waiter(port, timeout=20)())
        await async_wait_until(lambda: not _can_bind(port), timeout=10)
        flow.mark_error("canceled", cancelled=True)
        with pytest.raises(RuntimeError, match="canceled"):
            await waiting

    with force_interactive_oauth():
        asyncio.run(cancel_while_waiting())
    assert _can_bind(port)


def test_proxied_and_explicit_ports_are_unchanged():
    from tools.mcp.auth.storage import configured_callback_port

    assert configured_callback_port({"redirect_uri": "http://localhost:3118/callback", "redirect_port": 8765}) == 8765
    for uri in ("https://oauth.example.ts.net:8443/callback", "http://localhost/callback", "http://10.0.0.4:3118/callback",
                "http://127.0.0.1:9119/api/mcp/oauth/callback", "http://localhost:bad/callback", None):
        assert configured_callback_port({"redirect_uri": uri}) == 0, uri
