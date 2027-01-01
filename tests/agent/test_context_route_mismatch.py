"""Tests for agent_init._context_route_mismatch context-pin scoping."""

from agent.agent_init import _context_route_mismatch


class TestContextRouteMismatchNamedCustomProvider:
    """Named custom providers store the URL under custom_providers, not model.base_url.

    Gateway session-reset banners used to treat empty model.base_url + a runtime
    custom URL as a route mismatch, drop model.context_length, and fall back to
    the Qwen family default (131072) even though /status still showed the pin.
    """

    def test_same_named_custom_provider_keeps_pin_without_configured_url(self):
        assert (
            _context_route_mismatch(
                None,
                "http://127.0.0.1:8080/v1",
                "custom-local-agentw",
                "custom-local-agentw",
            )
            is False
        )

    def test_different_provider_still_clears_pin(self):
        assert (
            _context_route_mismatch(
                None,
                "http://127.0.0.1:8080/v1",
                "custom-local-agentw",
                "openrouter",
            )
            is True
        )

    def test_explicit_base_url_mismatch_still_clears_pin(self):
        assert (
            _context_route_mismatch(
                "http://127.0.0.1:8080/v1",
                "http://10.0.0.2:8080/v1",
                "custom-local-agentw",
                "custom-local-agentw",
            )
            is True
        )

    def test_catalog_provider_rejects_non_default_runtime_url(self):
        assert (
            _context_route_mismatch(
                None,
                "http://127.0.0.1:8080/v1",
                "openrouter",
                "openrouter",
            )
            is True
        )


class TestContextRouteMismatchAccountHostSwap:
    """An auth exchange can rewrite the generic host to an account host of the same provider.

    One registered profile claiming both hosts via ``hostnames`` makes them one route, so the
    configured ``model.context_length`` pin must survive; a host no profile claims still clears it.
    """

    @staticmethod
    def _claim(monkeypatch, claimed=("relay.example",)):
        import providers

        acme = object()

        def fake(url, metadata=False):
            from utils import base_url_hostname

            host = base_url_hostname(url)
            return acme if any(host == c or host.endswith("." + c) for c in claimed) else None

        monkeypatch.setattr(providers, "profile_for_host", fake)

    def test_account_host_of_same_profile_keeps_pin(self, monkeypatch):
        self._claim(monkeypatch)
        for host in ("individual", "business", "enterprise"):
            assert (
                _context_route_mismatch(
                    "https://api.relay.example", f"https://api.{host}.relay.example", "acme", "acme"
                )
                is False
            )

    def test_host_no_profile_claims_clears_pin(self, monkeypatch):
        self._claim(monkeypatch)
        assert _context_route_mismatch("https://api.relay.example", "https://api.openai.com/v1", "acme", "openai") is True

    def test_lookalike_host_clears_pin(self, monkeypatch):
        self._claim(monkeypatch)
        assert (
            _context_route_mismatch(
                "https://api.relay.example", "https://api.individual.relay.example.net", "acme", "acme"
            )
            is True
        )

    def test_pin_survives_the_host_swap_end_to_end(self, monkeypatch):
        from types import SimpleNamespace

        from agent.agent_init import _scope_context_length_to_default_runtime

        self._claim(monkeypatch)
        model_cfg = {"default": "m", "provider": "acme", "base_url": "https://api.relay.example"}
        for active in ("https://api.relay.example", "https://api.individual.relay.example"):
            agent = SimpleNamespace(model="m", provider="acme", base_url=active)
            assert _scope_context_length_to_default_runtime(agent, {}, model_cfg, [], 800_000, active) == 800_000
