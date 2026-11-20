"""SSRF guard for custom LLM provider ``base_url`` (ported from AFFiNE's BYOK endpoint policy).

``tools.url_safety.is_safe_provider_base_url``: loopback literals pass without DNS (local model
servers); everything else is DNS-resolved and fail-closed via ``is_safe_url`` (cloud metadata
endpoints always blocked, ``security.allow_private_urls`` respected). Under pytest, an
unresolvable hostname or a literal private IP passes, so the suite's invented hosts
(api.example.com, 192.168.x fixtures) don't fail closed — production stays fail-closed.

``agent.agent_init._guard_provider_base_url``: raises before any request when a custom
base_url resolves to a private/internal address; known provider default routes skip DNS.
"""

import socket

import pytest

from tools import url_safety as us


@pytest.fixture(autouse=True)
def _clear_base_url_cache():
    us._provider_base_url_cache.clear()
    yield
    us._provider_base_url_cache.clear()


def _fake_dns(monkeypatch, ips=None, exc=None):
    calls = {"n": 0}

    def fake(host, port=None, *a, **k):
        calls["n"] += 1
        if exc is not None:
            raise exc
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 443)) for ip in ips]

    monkeypatch.setattr(us, "_getaddrinfo", fake)
    return calls


def test_loopback_passes_without_dns(monkeypatch):
    _fake_dns(monkeypatch, exc=AssertionError("DNS must not be consulted for loopback"))
    assert us.is_safe_provider_base_url("http://localhost:11434/v1")
    assert us.is_safe_provider_base_url("http://127.0.0.1:8080")
    assert us.is_safe_provider_base_url("http://[::1]:9000/v1")


def test_empty_base_url_passes():
    assert us.is_safe_provider_base_url("")
    assert us.is_safe_provider_base_url("   ")


def test_public_resolution_passes(monkeypatch):
    _fake_dns(monkeypatch, ips=["93.184.216.34"])
    assert us.is_safe_provider_base_url("https://gw.example.com/v1")


def test_private_resolution_blocked(monkeypatch):
    _fake_dns(monkeypatch, ips=["10.0.0.8"])
    assert not us.is_safe_provider_base_url("https://gw.internal.example/v1")


def test_metadata_hostname_blocked_before_dns(monkeypatch):
    _fake_dns(monkeypatch, exc=AssertionError("metadata hostnames must not hit DNS"))
    assert not us.is_safe_provider_base_url("http://metadata.google.internal/computeMetadata/v1/")


def test_metadata_literal_blocked_even_with_allow_private(monkeypatch):
    monkeypatch.setattr(us, "_global_allow_private_urls", lambda: True)
    _fake_dns(monkeypatch, exc=AssertionError("literal IP needs no DNS"))
    assert not us.is_safe_provider_base_url("http://169.254.169.254/latest/meta-data")


def test_allow_private_urls_opts_out(monkeypatch):
    monkeypatch.setattr(us, "_global_allow_private_urls", lambda: True)
    _fake_dns(monkeypatch, ips=["192.168.1.10"])
    assert us.is_safe_provider_base_url("http://nas.example:8000/v1")


def test_non_http_scheme_blocked(monkeypatch):
    _fake_dns(monkeypatch, ips=["93.184.216.34"])
    assert not us.is_safe_provider_base_url("ftp://gw.example.com/v1")


def test_dns_failure_passes_under_pytest_fails_closed_in_prod(monkeypatch):
    for v in us._PROXY_ENV_VARS:
        monkeypatch.delenv(v, raising=False)
    _fake_dns(monkeypatch, exc=socket.gaierror("nxdomain"))
    assert us.is_safe_provider_base_url("https://api.example.com/v1")  # PYTEST_CURRENT_TEST is set
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    us._provider_base_url_cache.clear()  # drop the memoized pytest verdict
    assert not us.is_safe_provider_base_url("https://api.example.com/v1")


def test_literal_private_ip_blocked_in_prod_allowed_under_pytest(monkeypatch):
    _fake_dns(monkeypatch, exc=AssertionError("literal IP needs no DNS"))
    assert us.is_safe_provider_base_url("http://10.1.2.3:8080/v1")  # pytest carve-out
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    us._provider_base_url_cache.clear()  # drop the memoized pytest verdict
    assert not us.is_safe_provider_base_url("http://10.1.2.3:8080/v1")


def test_result_memoized(monkeypatch):
    calls = _fake_dns(monkeypatch, ips=["93.184.216.34"])
    assert us.is_safe_provider_base_url("https://gw.example.com/v1")
    first = calls["n"]
    assert first > 0
    assert us.is_safe_provider_base_url("https://gw.example.com/v1")
    assert calls["n"] == first  # second call served from cache, no new DNS


# --- agent-level guard ---

class _Agent:
    def __init__(self, provider=""):
        self.provider = provider


def test_guard_passes_default_provider_route_without_dns(monkeypatch):
    import agent.agent_init as ai
    monkeypatch.setattr(ai, "_provider_default_routes",
                        lambda provider: {"https://api.openai.com/v1"} if provider == "openai" else set())
    _fake_dns(monkeypatch, exc=AssertionError("default routes must not hit DNS"))
    ai._guard_provider_base_url(_Agent("openai"), "https://api.openai.com/v1")  # no raise


def test_guard_blocks_private_custom_base_url(monkeypatch):
    from agent.agent_init import _guard_provider_base_url
    _fake_dns(monkeypatch, ips=["10.20.30.40"])
    with pytest.raises(RuntimeError, match="SSRF"):
        _guard_provider_base_url(_Agent("my-custom"), "http://llm.internal:8080/v1")


def test_guard_allows_loopback_custom_provider(monkeypatch):
    from agent.agent_init import _guard_provider_base_url
    _fake_dns(monkeypatch, exc=AssertionError("loopback must not hit DNS"))
    _guard_provider_base_url(_Agent("ollama-local"), "http://localhost:11434/v1")


def test_agent_init_blocks_private_base_url(monkeypatch):
    from run_agent import AIAgent
    _fake_dns(monkeypatch, ips=["10.1.2.3"])
    with pytest.raises(RuntimeError, match="SSRF"):
        AIAgent(provider="my-custom", model="m", base_url="http://llm.internal:8080/v1",
                quiet_mode=True, skip_context_files=True, skip_memory=True)
