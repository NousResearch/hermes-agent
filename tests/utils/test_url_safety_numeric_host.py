"""Hosts a WHATWG client (browser, Node fetch) or curl reads as an IPv4 address in octal, hex or
fewer than four parts. ``ipaddress`` refuses them and the system resolver decides what they mean:
macOS reads ``0177.0.0.1`` as 177.0.0.1, a browser dials 127.0.0.1. The resolver here answers
every non-canonical spelling with a public address, so only reading the host the way the client
does can block it."""

import importlib.util
import ipaddress
import socket
from unittest.mock import patch

import pytest

from tools import browser_url_policy
from tools.browser_url_policy import url_is_private
from utils import url_safety
from utils.ipv4_spellings import whatwg_ipv4
from utils.url_safety import is_always_blocked_url, is_safe_url


def _resolve(host, *_args, **_kwargs):
    """A canonical dotted quad is itself; anything else is whatever the resolver makes of it."""
    try:
        address = str(ipaddress.IPv4Address(host))
    except ValueError:
        address = "1.1.1.1"
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0))]


@pytest.fixture(autouse=True)
def _resolver_reads_every_other_host_as_public():
    with patch("socket.getaddrinfo", side_effect=_resolve):
        yield


PRIVATE = [
    "0177.0.0.1",            # 127.0.0.1, octal
    "0x7f.0.0.1",            # hex
    "0X7F.1",                # two parts: the last one fills the remaining three bytes
    "2130706433",            # one part
    "017700000001",
    "012.0.0.1",             # 10.0.0.1
    "0xc0.0250.1.1",         # 192.168.1.1, mixed
    "0144.0100.0.1",         # 100.64.0.1, CGNAT
    "0177.0.0.1.",           # trailing dot
    "0x7f.0x.0x.1",          # a bare 0x is 0
]
METADATA = ["0251.0376.0251.0376", "0xa9fea9fe", "0xa9.0xfe.43518", "2852039166"]
# Spellings the resolver may read as an internal address while a browser reads a public one or none:
# macOS takes every leading-zero octet as decimal, and other clients dial what it answers.
RESOLVER_INTERNAL = [("010.0.0.1", "10.0.0.1"), ("010.08.0.1", "10.8.0.1"),
                     ("0169.0254.0169.0254", "169.254.169.254"),
                     ("169.0254.169.254", "169.254.169.254")]
PUBLIC = ["010.010.010.010", "0x8.0x8.0x8.0x8", "134744072", "8.8.8.8"]
NOT_AN_ADDRESS = ["08.example.com", "1.2.3.example", "0x7f.example.org", "v1.2.3.4.cdn.example"]


@pytest.mark.parametrize("host", PRIVATE + METADATA)
def test_a_numeric_host_is_judged_as_the_address_a_browser_dials(host):
    assert is_safe_url(f"http://{host}/") is False
    assert is_safe_url(f"https://{host}:8443/x?y=1") is False


@pytest.mark.parametrize("host", METADATA)
def test_a_numeric_spelling_of_the_metadata_address_hits_the_floor(host):
    assert is_always_blocked_url(f"http://{host}/latest/meta-data/") is True


@pytest.mark.parametrize("host", PRIVATE)
def test_a_numeric_spelling_of_a_private_address_routes_as_private(host):
    assert url_is_private(f"http://{host}/") is True


@pytest.mark.parametrize("host", PUBLIC + NOT_AN_ADDRESS)
def test_public_numeric_hosts_and_ordinary_names_stay_allowed(host):
    assert is_safe_url(f"http://{host}/") is True
    assert is_always_blocked_url(f"http://{host}/") is False


@pytest.mark.parametrize("host,answer", RESOLVER_INTERNAL)
def test_the_resolvers_reading_of_a_numeric_host_still_counts(host, answer):
    with patch("socket.getaddrinfo", side_effect=lambda name, *_a: _resolve(answer if name == host else name)):
        assert is_safe_url(f"http://{host}/") is False
        assert is_always_blocked_url(f"http://{host}/") is (answer == "169.254.169.254")


def test_a_private_numeric_host_the_resolver_cannot_read_is_not_left_to_a_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    with patch("socket.getaddrinfo", side_effect=socket.gaierror):
        assert is_safe_url("http://0x7f.1/") is False
        assert is_always_blocked_url("http://0xa9fea9fe/") is True


@pytest.mark.parametrize("host", ["08.0.0.1", "0.0.0.09", "0xg.1", "1.2.3.4.0", "256.1.1.1", "4294967296", "1..2"])
def test_a_host_no_browser_reads_as_an_address_has_no_reading(host):
    assert whatwg_ipv4(host) is None


def test_the_browser_policy_loads_next_to_a_url_safety_from_before_this_reading(monkeypatch):
    """A gateway updated in place holds the old ``url_safety`` and imports the policy on its first browser call."""
    monkeypatch.delattr(url_safety, "whatwg_ipv4")
    spec = importlib.util.spec_from_file_location("browser_url_policy_after_update", browser_url_policy.__file__)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    assert policy.url_is_private("http://0177.0.0.1/") is True


@pytest.mark.parametrize("host", METADATA)
def test_a_numeric_metadata_host_is_refused_next_to_a_url_safety_without_this_reading(monkeypatch, host):
    """Same updated process, and a resolver that cannot read the host: the URL must not reach the local sidecar,
    where only the old metadata floor would judge it."""
    monkeypatch.setattr(url_safety, "whatwg_ipv4", lambda _host: None)
    monkeypatch.setattr("browser.session_cloud.is_local_backend", lambda: False)
    url = f"http://{host}/"
    with patch("socket.getaddrinfo", side_effect=socket.gaierror):
        assert browser_url_policy.evaluate_url_safety(url, auto_local=url_is_private(url)) is not None
