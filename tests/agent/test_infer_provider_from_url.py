"""``_infer_provider_from_url`` matches a known vendor by hostname, never by substring.

The table drives context-length and catalog lookups, reasoning-effort vocabularies, attribution
headers, pricing identity and stale-route detection, so a lookalike host must stay unknown.
"""

import logging
from types import SimpleNamespace

import pytest

from agent.model_metadata import _infer_provider_from_url


@pytest.mark.parametrize("url, expected", [
    ("https://api.moonshot.ai/v1", "kimi-coding"),
    ("https://api.moonshot.cn/v1", "kimi-coding-cn"),
    ("https://open.bigmodel.cn/api/paas/v4", "zai"),
    ("https://api.minimax.io/v1", "minimax"),
    ("https://api.minimaxi.com/v1", "minimax"),
    ("https://api.minimax.chat/v1", "minimax"),
    ("https://us-central1-aiplatform.googleapis.com/v1beta1/projects/p/locations/us-central1", "vertex"),
    ("https://aiplatform.googleapis.com/v1", "vertex"),
    ("https://eu.openrouter.ai/api/v1", "openrouter"),
    ("https://token-plan-cn.xiaomimimo.com/v1", "xiaomi"),
    ("https://api.openai.com:443/v1", "openai"),
    ("https://user:pw@api.openai.com/v1", "openai"),
    ("api.deepseek.com", "deepseek"),
])
def test_known_hosts_and_their_subdomains(url, expected):
    assert _infer_provider_from_url(url) == expected


@pytest.mark.parametrize("url", [
    "https://api.moonshot.ai.evil.example/v1",
    "https://openrouter.ai.attacker.invalid/api/v1",
    "https://notollama.com/v1",
    "https://fakechatgpt.com/backend-api",
    "https://myopencode.ai/zen/v1",
    "https://api.minimax.evil.example/v1",
    "https://evil-aiplatform.googleapis.com.example/v1",
    "https://evil.example/api.moonshot.ai/v1",
    "http://localhost:8080/v1",
])
def test_lookalike_hosts_stay_unknown(url):
    assert _infer_provider_from_url(url) is None


@pytest.mark.parametrize("url, expected", [
    ("https://api.minimaxi.com/v1", "minimax"),
    ("https://api.minimax.chat/v1", "minimax"),
    ("https://proxy.api.openai.com/v1", "openai"),
    # Regional Vertex is inferred, but has no host-specific table entry, so it is not priced.
    ("https://us-central1-aiplatform.googleapis.com/v1", ""),
    ("https://openrouter.ai.attacker.invalid/api/v1", ""),
])
def test_custom_endpoint_pricing_identity(url, expected):
    from hermes_cli.models_pricing import resolve_pricing_provider

    assert resolve_pricing_provider("custom:x", base_url=url) == expected


def test_malformed_provider_does_not_interrupt_url_fallback(monkeypatch):
    import providers
    from providers.base import ProviderProfile

    broken = ProviderProfile(name="broken", base_url="https://[invalid")
    valid = ProviderProfile(name="valid", base_url="https://valid.example/v1")
    monkeypatch.setattr(providers, "list_providers", lambda: [broken, valid])

    assert _infer_provider_from_url("https://valid.example/v1") == "valid"
    assert _infer_provider_from_url("https://europe-aiplatform.googleapis.com") == "vertex"


def test_failing_hostname_hook_does_not_hide_later_providers(monkeypatch):
    import providers
    from providers.base import ProviderProfile

    class BrokenProfile(ProviderProfile):
        def get_hostname(self) -> str:
            raise RuntimeError("plugin configuration unavailable")

    valid = ProviderProfile(name="working", base_url="https://working.example/v1")
    monkeypatch.setattr(providers, "list_providers", lambda: [BrokenProfile(name="broken"), valid])

    assert _infer_provider_from_url("https://working.example/v1") == "working"
    assert _infer_provider_from_url("https://unknown.example/v1") is None


def test_hostname_failure_logs_are_bounded_and_redacted(monkeypatch, caplog):
    import providers
    from providers.base import ProviderProfile

    class BrokenProfile(ProviderProfile):
        def get_hostname(self) -> str:
            if self.name.startswith("https:"):
                raise type("private-type-detail\n", (ValueError,), {})("private-endpoint-detail")
            raise ValueError("private-endpoint-detail")

    now = 100.0
    monkeypatch.setattr(providers.base, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(providers.base, "_hostname_reported", {})
    profiles = [BrokenProfile(name="unavailable-a"), BrokenProfile(name="unavailable-b")]
    mislabeled = BrokenProfile(name="https://example.test/?key=private-name-detail")
    monkeypatch.setattr(providers, "list_providers", lambda: [*profiles, mislabeled])
    with caplog.at_level(logging.DEBUG, logger="providers.base"):
        for _ in range(3):
            assert _infer_provider_from_url("https://unknown-log.example/v1") is None

    assert "private-endpoint-detail" not in caplog.text
    assert "private-name-detail" not in caplog.text
    assert "private-type-detail" not in caplog.text
    assert "<unknown> failed (Exception)" in caplog.text
    for profile in profiles:
        reports = [r for r in caplog.records if profile.name in r.getMessage()]
        assert len(reports) == 1
        assert "ValueError" in reports[0].getMessage()
        assert reports[0].exc_info is None

    now += 61
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="providers.base"):
        assert _infer_provider_from_url("https://unknown-log.example/v1") is None
    assert "private-endpoint-detail" not in caplog.text
    assert "private-name-detail" not in caplog.text
    assert "private-type-detail" not in caplog.text
    assert "<unknown> failed (Exception)" in caplog.text
    assert all(profile.name in caplog.text for profile in profiles)


def test_hostname_failure_burst_does_not_evict_active_throttles(monkeypatch, caplog):
    import providers
    from providers.base import ProviderProfile

    class BrokenProfile(ProviderProfile):
        def get_hostname(self) -> str:
            raise ValueError("unavailable")

    now = 100.0
    monkeypatch.setattr(providers.base, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(providers.base, "_hostname_reported", {})
    profiles = [BrokenProfile(name=f"broken-{i}") for i in range(129)]
    monkeypatch.setattr(providers, "list_providers", lambda: profiles)
    with caplog.at_level(logging.DEBUG, logger="providers.base"):
        for _ in range(3):
            assert _infer_provider_from_url("https://burst.example") is None
        reports = [r for r in caplog.records if r.name == "providers.base"]
        assert len(reports) == 128
        now += 61
        profiles.reverse()
        caplog.clear()
        assert _infer_provider_from_url("https://burst.example") is None
        assert "broken-128" in caplog.text


def test_dynamic_pricing_never_switches_to_a_different_routing_owner(monkeypatch):
    import providers
    from hermes_cli.models_pricing import resolve_pricing_provider
    from providers.base import ProviderProfile

    url = "https://api.overlap.example/v1"
    parent = ProviderProfile(name="parent", base_url="https://overlap.example")
    exact = ProviderProfile(name="exact", base_url=url)
    monkeypatch.setattr(providers, "list_providers", lambda: [parent, exact])
    assert _infer_provider_from_url(url) == "parent"
    assert resolve_pricing_provider("custom:alias", base_url=url) == ""

    monkeypatch.setattr(providers, "list_providers", lambda: [exact, parent])
    assert _infer_provider_from_url(url) == "exact"
    assert resolve_pricing_provider("custom:alias", base_url=url) == "exact"


def test_ipv6_claim_retains_the_literal_for_routing_and_pricing(monkeypatch):
    import providers
    from hermes_cli.models_pricing import resolve_pricing_provider
    from providers.base import ProviderProfile

    profile = ProviderProfile(name="ipv6-example", hostnames=("2001:DB8::A",))
    monkeypatch.setattr(providers, "list_providers", lambda: [profile])
    url = "https://[2001:db8::a]:8443/v1"
    assert _infer_provider_from_url(url) == "ipv6-example"
    assert resolve_pricing_provider("custom:literal", base_url=url) == "ipv6-example"


@pytest.mark.parametrize("host, claims", [
    ("declared.example", {"hostnames": ("  Declared.Example. ",)}),
    ("catalog.example", {"metadata_hostnames": ("Catalog.Example.",)}),
    ("dynamic.example", {"hostname": " DYNAMIC.example. "}),
    ("api.parent.example", {"hostnames": ("parent.example",), "hostname": "API.Parent.Example."}),
])
def test_normalized_claims_price_only_the_exact_host(monkeypatch, host, claims):
    import providers
    from hermes_cli.models_pricing import resolve_pricing_provider
    from providers.base import ProviderProfile

    profile = ProviderProfile(name="normalized", **claims)
    monkeypatch.setattr(providers, "list_providers", lambda: [profile])
    url = f"https://{host}:8443/v1"
    proxy = f"https://proxy.{host}/v1"
    assert _infer_provider_from_url(url) == "normalized"
    assert resolve_pricing_provider("custom:alias", base_url=url) == "normalized"
    assert _infer_provider_from_url(proxy) == "normalized"
    assert resolve_pricing_provider("custom:alias", base_url=proxy) == ""
    assert resolve_pricing_provider("custom:alias", base_url=f"https://{host}.other.example") == ""


@pytest.mark.parametrize("name, priced", [("aggregator", ""), ("openai", "openai")])
def test_a_claimed_subdomain_is_priced_only_by_its_own_static_row(monkeypatch, name, priced):
    import providers
    from hermes_cli.models_pricing import resolve_pricing_provider
    from providers.base import ProviderProfile

    monkeypatch.setattr(providers, "list_providers", lambda: [ProviderProfile(name=name, hostnames=("openai.com",))])
    url = "https://api.openai.com/v1"
    assert _infer_provider_from_url(url) == name
    assert resolve_pricing_provider("custom:x", base_url=url) == priced
