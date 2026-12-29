"""``_infer_provider_from_url`` matches a known vendor by hostname, never by substring.

The table drives context-length and catalog lookups, reasoning-effort vocabularies, attribution
headers, pricing identity and stale-route detection, so a lookalike host must stay unknown.
"""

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
