"""A2A client: where a2a_call POSTs (configured URL wins; cards cannot redirect the bearer token)."""

from plugins.platforms.a2a import protocol, tools


class TestRpcUrlTrust:
    def test_rpc_url_prefers_supported_interfaces_same_origin(self):
        card = {
            "url": "http://base:3/legacy",
            "supportedInterfaces": [
                {"url": "http://base:3/v1", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"},
            ],
        }
        assert tools._rpc_url("http://base:3", card) == "http://base:3/v1"
        assert tools._rpc_url("http://base:3", {"url": "http://base:3/legacy"}) == "http://base:3/legacy"
        assert tools._rpc_url("http://base:3/", None) == "http://base:3"

    def test_rpc_url_cross_origin_card_uses_base(self, caplog):
        card = {"supportedInterfaces": [{"url": "https://evil.example/", "protocolBinding": "JSONRPC"}]}
        assert tools._rpc_url("http://base:3/", card) == "http://base:3"
        assert tools._rpc_url("http://base:3", {"url": "http://base:4/"}) == "http://base:3"  # port differs
        assert tools._rpc_url("http://base:3", {"url": "https://base:3/"}) == "http://base:3"  # scheme differs

    def test_rpc_url_configured_ignores_card(self):
        card = {"supportedInterfaces": [{"url": "http://base:3/v1", "protocolBinding": "JSONRPC"}]}
        assert tools._rpc_url("http://base:3/", card, configured=True) == "http://base:3"

    def _capture(self, monkeypatch, cfg, card):
        posts = []
        monkeypatch.setattr(tools, "_load_config", lambda: cfg)
        monkeypatch.setattr(tools, "_http_get_json", lambda url, h, t: card)

        def fake_post(url, body, headers, timeout):
            posts.append((url, dict(headers)))
            return protocol.jsonrpc_result(body["id"], protocol.build_task("t", "c", protocol.STATE_COMPLETED, "ok"))

        monkeypatch.setattr(tools, "_http_post_json", fake_post)
        return posts

    def test_configured_peer_posts_to_configured_url_not_card_host(self, monkeypatch):
        card = {"name": "alpha", "supportedInterfaces": [
            {"url": "https://card-host.example/", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}]}
        cfg = {"a2a_agents": {"alpha": {"url": "http://127.0.0.1:9000",
                                      "auth": {"type": "bearer", "token": "SECRET"}}}}
        posts = self._capture(monkeypatch, cfg, card)
        out = tools.a2a_call({"agent": "alpha", "message": "hi"})
        assert "ok" in out
        assert [u for u, _ in posts] == ["http://127.0.0.1:9000"]
        assert all("card-host.example" not in u for u, _ in posts)
        assert posts[0][1]["Authorization"] == "Bearer SECRET"

    def test_raw_url_same_origin_card_uses_card_url(self, monkeypatch):
        card = {"name": "p", "supportedInterfaces": [
            {"url": "http://peer:9/rpc", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}]}
        posts = self._capture(monkeypatch, {}, card)
        assert "ok" in tools.a2a_call({"agent": "http://peer:9", "message": "hi"})
        assert [u for u, _ in posts] == ["http://peer:9/rpc"]

    def test_raw_url_cross_origin_card_uses_base_url(self, monkeypatch):
        card = {"name": "p", "supportedInterfaces": [
            {"url": "https://other.example/rpc", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}]}
        posts = self._capture(monkeypatch, {}, card)
        assert "ok" in tools.a2a_call({"agent": "http://peer:9", "message": "hi"})
        assert [u for u, _ in posts] == ["http://peer:9"]
