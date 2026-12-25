"""Unit tests for the Kimi/Moonshot provider profile's reasoning wiring.

Moonshot's OpenAI-compat endpoint (``api.moonshot.ai/v1``) treats
``extra_body.thinking`` and a top-level ``reasoning_effort`` as mutually
exclusive. The profile must send at most one of them — never both — so a
request can't trip "cannot specify both 'thinking' and 'reasoning_effort'".

This mirrors the kimi-k2 handling already shipped for the opencode-go relay
(see ``tests/plugins/model_providers/test_opencode_go_profile.py``).
"""

from __future__ import annotations

import pytest

@pytest.fixture
def kimi_profile():
    """Resolve the registered Kimi profile via the provider registry.

    Importing ``model_tools`` triggers plugin discovery, which registers the
    Kimi profile. Going through ``get_provider_profile`` keeps the test honest:
    if the registered class is ever swapped for a plain ``ProviderProfile`` the
    assertions below collapse.
    """
    import tools.schemas
    import providers

    profile = providers.get_provider_profile("kimi-coding")
    assert profile is not None, "kimi-coding provider profile must be registered"
    return profile

class TestKimiReasoningWireShape:
    """``build_api_kwargs_extras`` never emits thinking + reasoning_effort together."""

    def test_no_config_enables_thinking_without_effort(self, kimi_profile):
        """No reasoning_config → thinking on, server picks the depth.

        Regression guard: this path previously also sent
        ``reasoning_effort="medium"``, pairing thinking + effort on every
        default call.
        """
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(reasoning_config=None)
        assert extra_body == {"thinking": {"type": "enabled"}}
        assert top_level == {}

    @pytest.mark.parametrize(
        "effort,expected",
        [
            ("low", "low"),
            ("minimal", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "max"),
            ("max", "max"),
            ("ultra", "max"),
        ],
    )
    def test_effort_mapped_to_k3_vocabulary(self, kimi_profile, effort, expected):
        """Hermes' wider effort vocabulary is mapped onto K3's low/high/max."""
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort}
        )
        assert top_level == {"reasoning_effort": expected}
        assert "thinking" not in extra_body

    def test_enabled_without_effort_falls_back_to_thinking(self, kimi_profile):
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True}
        )
        assert extra_body == {"thinking": {"type": "enabled"}}
        assert top_level == {}

    @pytest.mark.parametrize("effort", ["", "garbage"])
    def test_unrecognized_effort_falls_back_to_thinking(self, kimi_profile, effort):
        """Unknown efforts drop to the thinking toggle rather than sending
        an invalid effort."""
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort}
        )
        assert extra_body == {"thinking": {"type": "enabled"}}
        assert top_level == {}

    def test_disabled_sends_thinking_disabled_only(self, kimi_profile):
        extra_body, top_level = kimi_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False}
        )
        assert extra_body == {"thinking": {"type": "disabled"}}
        assert top_level == {}


class TestKimiModelDiscovery:
    def test_malformed_base_url_is_unconfirmed_and_filters_k3(self, kimi_profile):
        """Malformed user URLs must fall through safely, never authorize K3."""
        from unittest.mock import patch

        from providers.base import ProviderProfile

        with patch.object(
            ProviderProfile,
            "fetch_models",
            return_value=["k3", "kimi-k2.6"],
        ):
            models = kimi_profile.fetch_models(
                api_key="test-key",
                base_url="https://[api.kimi.com/coding",
            )

        assert models == ["kimi-k2.6"]






@pytest.mark.parametrize("name", ["kimi-coding", "kimi-coding-cn"])
def test_moonshot_profiles_exclude_brotli(name):
    """#28043: httpx/brotlicffi mis-decodes Moonshot's br-encoded SSE stream,
    so both Moonshot profiles must negotiate gzip instead of brotli."""
    import tools.schemas
    import providers

    profile = providers.get_provider_profile(name)
    assert profile is not None
    enc = {k.lower(): v for k, v in profile.default_headers.items()}.get("accept-encoding", "")
    assert "br" not in enc.lower() and "gzip" in enc.lower()


class TestKimiGzipCatalogProbe:
    """#176304: the profiles' ``Accept-Encoding: gzip`` header (kept for the httpx
    SSE path) also rides the urllib catalog probe, which never decompressed —
    ``json.loads`` died on the gzip magic bytes and the picker silently degraded
    to the stale curated list. The probe must decode the gzipped reply."""

    def test_kimi_profile_decodes_gzip_catalog(self, kimi_profile):
        """The registered Kimi profile must return live models from a gzip-encoded
        ``/models`` reply instead of None (which degrades to the curated list)."""
        import gzip
        import json
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread

        live = [{"id": "k3.1-pro"}, {"id": "k3.2-flash"}, {"id": "kimi-for-coding"}]

        class _GzipModelsHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.rstrip("/") == "/models":
                    body = gzip.compress(json.dumps({"data": live}).encode())
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Encoding", "gzip")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), _GzipModelsHandler)
        port = server.server_address[1]
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            models = kimi_profile.fetch_models(
                api_key="***",
                base_url=f"http://127.0.0.1:{port}",
            )
        finally:
            server.shutdown()

        assert models == ["k3.1-pro", "k3.2-flash", "kimi-for-coding"]


def test_picker_probe_routes_code_plan_key_to_coding_endpoint(kimi_profile, monkeypatch):
    """#176304 root cause 1: the picker's catalog probe must not hand the static
    Moonshot default to a Code Plan key. Credential resolution routes ``sk-kimi-``
    keys through ``runtime_base_url`` to the coding endpoint before the probe
    runs, so probe and inference always agree on the endpoint (#121387) and the
    profile's static ``base_url`` stays the Moonshot-platform default."""
    from hermes_cli import models as models_mod

    monkeypatch.setenv("KIMI_API_KEY", "sk-kimi-test")
    monkeypatch.delenv("KIMI_CODING_API_KEY", raising=False)
    monkeypatch.delenv("KIMI_BASE_URL", raising=False)
    captured: dict = {}

    def capture_probe(normalized, profile, api_key, base_url):
        # Pin endpoint routing only; skip the live probe (implicit None result).
        captured.update(api_key=api_key, base_url=base_url)

    monkeypatch.setattr(models_mod, "probe_profile_catalog", capture_probe)
    models_mod._profile_live_catalog("kimi-coding")
    assert captured["base_url"] == "https://api.kimi.com/coding"
    assert captured["api_key"] == "sk-kimi-test"


class TestKimiFetchModelsEndpointRouting:
    """#176304 root cause 1: ``fetch_models`` must apply the same key-prefix
    routing inference does when a caller hands back the profile's static default
    (or nothing), so a Code Plan key probes ``api.kimi.com/coding`` even from a
    surface that did not resolve credentials first (#121387)."""

    def _probe_url(self, kimi_profile, api_key, base_url):
        """Return the URL the base probe would hit for these arguments."""
        from unittest.mock import patch

        from providers.base import ProviderProfile

        with patch.object(ProviderProfile, "fetch_models", return_value=["k3.1-pro"]) as base:
            kimi_profile.fetch_models(api_key=api_key, base_url=base_url)
        return base.call_args.kwargs["base_url"]

    def test_code_plan_key_with_static_default_routes_to_coding(self, kimi_profile):
        assert self._probe_url(kimi_profile, "sk-kimi-test", "https://api.moonshot.ai/v1") == (
            "https://api.kimi.com/coding/v1"
        )

    def test_code_plan_key_with_no_base_url_routes_to_coding(self, kimi_profile):
        assert self._probe_url(kimi_profile, "sk-kimi-test", None) == "https://api.kimi.com/coding/v1"

    def test_moonshot_key_with_static_default_stays_on_moonshot(self, kimi_profile):
        assert self._probe_url(kimi_profile, "moonshot-legacy", "https://api.moonshot.ai/v1") == (
            "https://api.moonshot.ai/v1"
        )

    def test_custom_caller_base_url_wins_unchanged(self, kimi_profile):
        """A caller-supplied custom endpoint (relay/proxy) is not re-routed."""
        assert self._probe_url(kimi_profile, "sk-kimi-test", "https://relay.example/v1") == (
            "https://relay.example/v1"
        )
