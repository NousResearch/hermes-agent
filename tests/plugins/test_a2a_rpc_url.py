"""Only an accepted same-origin A2A interface can supply an RPC path and tenant."""

import pytest

from plugins.platforms.a2a import protocol, tools


@pytest.mark.parametrize("candidate", [
    "https://other.example/rpc", "http://peer.example:443/rpc", "https://peer.example:0/rpc",
    "https://peer.example:bad/rpc", "https://peer.example:/rpc", "https://[broken/rpc", "/rpc", "ftp://peer.example/rpc",
    "https://user:private@peer.example/rpc", " https://peer.example/rpc", "https://peer.example/a b",
    "https://peer.example/rpc\nprivate", "https://peer.example/\x7f", {"url": "private"},
])
def test_rejected_card_url_falls_back_without_logging_urls(candidate, caplog):
    base = "https://peer.example/private"
    assert tools._rpc_url(base, {"url": candidate}) == base
    assert "using base URL" in caplog.text
    assert "private" not in caplog.text


@pytest.mark.parametrize("base", ["http://peer:bad/", "ftp://peer/", "https://user@peer/", "http:///path"])
def test_invalid_base_has_no_trusted_fallback(monkeypatch, base):
    monkeypatch.setattr(tools, "_http_json", lambda *a: pytest.fail("invalid peer reached transport"))
    with pytest.raises(ValueError):
        tools._rpc_url(base, {"url": "http://other:bad/rpc"})
    with pytest.raises(ValueError):
        tools._send_task("peer", {"url": base}, "hi", "")


@pytest.mark.parametrize(("advertised", "path", "card_tenant"), [
    ("HTTPS://PEER.example.:443/a2a/v1?mode=sync", "/a2a/v1?mode=sync", "team"),
    ("https://peer.example/x#@evil.example/", "/x", "team"),
    ("https://other.example/rpc", "", None),
    (["https://peer.example/rpc"], "", None),
])
def test_call_orchestrate_and_discover_agree_on_endpoint(monkeypatch, advertised, path, card_tenant):
    base = "https://peer.example"
    peer = {"url": base, "auth": {"type": "bearer", "token": "test-token"}, "tenant": "configured"}
    card = {"supportedInterfaces": [{"url": advertised, "protocolBinding": "JSONRPC", "tenant": "team"}]}
    gets, posts = [], []

    def get(url, headers, timeout):
        gets.append((url, headers.get("Authorization")))
        return card

    def post(url, body, headers, timeout):
        posts.append((url, headers.get("Authorization"), body["params"].get("tenant")))
        return protocol.jsonrpc_result(body["id"], protocol.build_task("t", "c", protocol.STATE_COMPLETED, "ok"))

    monkeypatch.setattr(tools, "_card_cache", {})
    monkeypatch.setattr(tools, "_load_config", lambda: {"a2a_agents": {"alpha": peer}})
    monkeypatch.setattr(tools, "_http_get_json", get)
    monkeypatch.setattr(tools, "_http_post_json", post)
    assert "ok" in tools.a2a_call({"agent": "alpha", "message": "hi"})
    assert "ok" in tools.a2a_orchestrate({"capability": "*", "message": "hi"})
    assert "ok" in tools.a2a_call({"agent": base, "message": "hi"})
    assert f"URL: {base}{path}" in tools.a2a_discover({"url": base}).splitlines()
    card_url = base + "/.well-known/agent-card.json"
    # The orchestrated call reuses the card cached for the same peer and token; discover refetches.
    assert gets == [(card_url, "Bearer test-token")] + [(card_url, None)] * 2
    assert posts == [
        (base + path, "Bearer test-token", card_tenant or "configured"),
        (base + path, "Bearer test-token", card_tenant or "configured"),
        (base + path, None, card_tenant),
    ]
