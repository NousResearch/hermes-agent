"""A hostname that resolves into a private range is a local endpoint, like the literal it answers with."""

import socket
import threading

import pytest

from agent import model_metadata_dns
from agent.model_metadata import is_local_endpoint


@pytest.fixture(autouse=True)
def _clear_dns_answers():
    model_metadata_dns._dns_local_answers.clear()
    yield
    model_metadata_dns._dns_local_answers.clear()


def _stub_resolver(monkeypatch, answers):
    """``answers``: host -> addresses it resolves to, or None for NXDOMAIN. Returns the queried hosts."""
    calls = []

    def _fake_getaddrinfo(host, *args, **kwargs):
        calls.append(host)
        addresses = answers.get(host)
        if addresses is None:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        rows = []
        for address in addresses:
            if ":" in address:
                rows.append((socket.AF_INET6, socket.SOCK_STREAM, 6, "", (address, 0, 0, 0)))
            else:
                rows.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0)))
        return rows

    monkeypatch.setattr(model_metadata_dns.socket, "getaddrinfo", _fake_getaddrinfo)
    return calls


def test_hostname_resolving_private_is_local(monkeypatch):
    _stub_resolver(monkeypatch, {"newapi.home.example": ["10.10.15.253"]})
    assert is_local_endpoint("http://newapi.home.example:3000/v1") is True


def test_hostname_resolving_public_is_not_local(monkeypatch):
    _stub_resolver(monkeypatch, {"api.example.com": ["8.8.8.8"]})
    assert is_local_endpoint("https://api.example.com/v1") is False


def test_split_horizon_name_is_not_local(monkeypatch):
    # Reachable over the internet too: only an address that is always private earns the local reading.
    _stub_resolver(monkeypatch, {"api.example.com": ["10.0.0.5", "8.8.8.8"]})
    assert is_local_endpoint("https://api.example.com/v1") is False


def test_unresolvable_name_is_not_local(monkeypatch):
    _stub_resolver(monkeypatch, {"nope.example.com": None})
    assert is_local_endpoint("https://nope.example.com/v1") is False


def test_ipv6_link_local_answer_is_local(monkeypatch):
    _stub_resolver(monkeypatch, {"box.home.example": ["fe80::1%eth0"]})
    assert is_local_endpoint("http://box.home.example:8080/v1") is True


def test_literal_and_mdns_hosts_never_resolve(monkeypatch):
    calls = _stub_resolver(monkeypatch, {})
    assert is_local_endpoint("http://127.0.0.1:11434/v1") is True
    assert is_local_endpoint("http://byron.local:11434/v1") is True
    assert is_local_endpoint("http://ollama:11434/v1") is True
    assert is_local_endpoint("http://10.10.15.253:3000/v1") is True
    assert is_local_endpoint("https://8.8.8.8/v1") is False
    assert calls == []


def test_answer_is_cached(monkeypatch):
    calls = _stub_resolver(monkeypatch, {"newapi.home.example": ["10.10.15.253"]})
    assert is_local_endpoint("http://newapi.home.example:3000/v1") is True
    assert is_local_endpoint("http://newapi.home.example:3000/v1") is True
    assert calls == ["newapi.home.example"]


def test_slow_resolver_is_not_local_and_not_remembered(monkeypatch):
    monkeypatch.setattr(model_metadata_dns, "_DNS_LOOKUP_TIMEOUT_S", 0.05)
    release = threading.Event()

    def _blocked_getaddrinfo(host, *args, **kwargs):
        # The stand-in outlives the lookup timeout: it hangs until the test releases it.
        release.wait(5)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 0))]

    monkeypatch.setattr(model_metadata_dns.socket, "getaddrinfo", _blocked_getaddrinfo)
    try:
        assert is_local_endpoint("http://slow.home.example:3000/v1") is False
        assert "slow.home.example" not in model_metadata_dns._dns_local_answers
    finally:
        release.set()
