"""SSRF-safe httpx clients check a redirect before sending it, proxied or not.

The connect-time guard dials a vetted IP for direct connections; a hop that leaves through a
proxy mount never reaches it. These rows drive the real clients through a stand-in forward proxy
on loopback that answers every request itself, so nothing leaves the machine.
"""

from __future__ import annotations

import http.server
import ipaddress
import socket
import threading

import httpx
import pytest

from utils import url_safety
from utils.url_safety import SSRFConnectionBlocked, create_ssrf_safe_async_client, create_ssrf_safe_client

START = "http://media.example/start"
INTERNAL = "http://127.0.0.1:9/internal"
PUBLIC = "http://cdn.example/final"
_PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy")


class _StandInProxy(http.server.BaseHTTPRequestHandler):
    """Answers absolute-form GETs itself: a URL in ``server.redirects`` gets that status and
    ``Location``, anything else a 200."""

    def do_GET(self):
        self.server.seen.append(self.path)
        if self.path in self.server.redirects:
            status, location = self.server.redirects[self.path]
            self.send_response(status)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = b"final-body"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def proxy(monkeypatch, public_dns):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StandInProxy)
    server.seen, server.redirects = [], {START: (302, INTERNAL)}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for name in _PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{server.server_address[1]}")
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def test_sync_client_refuses_a_proxied_redirect_to_an_internal_address(proxy):
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            client.get(START)
    assert proxy.seen == [START]


@pytest.mark.asyncio
async def test_async_client_refuses_a_proxied_redirect_to_an_internal_address(proxy):
    async with create_ssrf_safe_async_client(timeout=5, follow_redirects=True) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            await client.get(START)
    assert proxy.seen == [START]


def test_image_reference_download_refuses_a_proxied_redirect_to_an_internal_address(proxy):
    """A caller that builds the client with ``follow_redirects=True`` and no hook of its own."""
    import plugins.image_gen.openai as openai_images

    with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
        openai_images._load_image_bytes(START)
    assert proxy.seen == [START]


def test_a_redirect_followed_for_one_request_only_is_checked_too(proxy):
    with create_ssrf_safe_client(timeout=5) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            client.get(START, follow_redirects=True)
    assert proxy.seen == [START]


PROXY_ONLY = "http://proxy-only.example/final"


@pytest.fixture
def unresolvable(monkeypatch, proxy):
    """``proxy-only.example`` and address literals do not resolve on this machine."""
    resolve = url_safety._getaddrinfo

    def lookup(hostname, port=None):
        if hostname in ("proxy-only.example", "127.0.0.1"):
            raise socket.gaierror(socket.EAI_NONAME, "not known")
        return resolve(hostname, port)

    monkeypatch.setattr(url_safety, "_getaddrinfo", lookup)


@pytest.fixture(params=["system-proxy", "proxy-argument", "mounts-argument"])
def proxy_without_variable(request, proxy, unresolvable, monkeypatch):
    """Client options that lead to the proxy while no ``*_PROXY`` variable is set."""
    address = f"http://127.0.0.1:{proxy.server_address[1]}"
    monkeypatch.delenv("HTTP_PROXY")
    if request.param == "system-proxy":
        monkeypatch.setattr("httpx._utils.getproxies", lambda: {"http": address})
        return lambda transport: {}
    if request.param == "proxy-argument":
        return lambda transport: {"proxy": address}
    return lambda transport: {"mounts": {"http://": transport(proxy=address)}}


def test_a_name_only_the_proxy_resolves_is_followed_without_a_proxy_variable(proxy, proxy_without_variable):
    proxy.redirects = {START: (302, PROXY_ONLY)}
    options = proxy_without_variable(httpx.HTTPTransport)
    with create_ssrf_safe_client(timeout=5, follow_redirects=True, **options) as client:
        assert client.get(START).content == b"final-body"
    assert proxy.seen == [START, PROXY_ONLY]


@pytest.mark.asyncio
async def test_async_name_only_the_proxy_resolves_is_followed_without_a_proxy_variable(proxy, proxy_without_variable):
    proxy.redirects = {START: (302, PROXY_ONLY)}
    options = proxy_without_variable(httpx.AsyncHTTPTransport)
    async with create_ssrf_safe_async_client(timeout=5, follow_redirects=True, **options) as client:
        assert (await client.get(START)).content == b"final-body"
    assert proxy.seen == [START, PROXY_ONLY]


@pytest.mark.parametrize("target", [INTERNAL, "http://metadata.google.internal/"])
def test_a_failed_lookup_does_not_let_an_address_or_metadata_host_through(proxy, unresolvable, target):
    proxy.redirects = {START: (302, target)}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            client.get(START)
    assert proxy.seen == [START]


@pytest.fixture
def no_local_lookup(monkeypatch, proxy):
    """Every local lookup fails, as for ``app.localhost`` with a resolver that does not know the
    ``.localhost`` zone."""

    def lookup(hostname, port=None):
        raise socket.gaierror(socket.EAI_NONAME, "not known")

    monkeypatch.setattr(url_safety, "_getaddrinfo", lookup)


@pytest.mark.parametrize("host", [
    "localhost", "app.localhost", "127.1", "0x7f.1", "2130706433", "0", "10.1", "0xa9fea9fe",
    "0x7f.0x.0x.1", "0x.0x.0.1", "0x", "0XA.0X.1",  # a bare 0x is 0 to a WHATWG parser, not to glibc
    "localhost.localdomain", "localhost4", "localhost4.localdomain4", "localhost6", "localhost6.localdomain6",
    "ip6-localhost", "ip6-loopback", "ipv6-localhost", "ipv6-loopback", "instance-data.ec2.internal",
])
def test_another_spelling_of_an_internal_address_is_not_left_to_the_proxy(proxy, no_local_lookup, host):
    proxy.redirects = {START: (302, f"http://{host}/internal")}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            client.get(START)
    assert proxy.seen == [START]


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["app.localhost", "0x7f.0x.0x.1", "ip6-localhost"])
async def test_async_other_spelling_of_an_internal_address_is_not_left_to_the_proxy(proxy, no_local_lookup, host):
    proxy.redirects = {START: (302, f"http://{host}/internal")}
    async with create_ssrf_safe_async_client(timeout=5, follow_redirects=True) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            await client.get(START)
    assert proxy.seen == [START]


@pytest.mark.parametrize("host, followed", [
    ("app.localhost", True), ("10.1", True), ("0x7f.0x.0x.1", True), ("ip6-localhost", True),
    ("0xa9fea9fe", False), ("0xa9.0xfe.0x.1", False), ("instance-data.ec2.internal", False),
])
def test_allow_private_urls_covers_the_other_spellings_but_not_metadata(proxy, no_local_lookup, monkeypatch, host, followed):
    monkeypatch.setattr(url_safety, "_global_allow_private_urls", lambda: True)
    target = f"http://{host}/internal"
    proxy.redirects = {START: (302, target)}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        if followed:
            assert client.get(START).content == b"final-body"
        else:
            with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
                client.get(START)
    assert proxy.seen == ([START, target] if followed else [START])


@pytest.mark.parametrize("host", [
    "notlocalhost", "localhost.example", "127.1.example", "134744072", "8.0x.0x.8", "0x.example", "0xg.1", "metadata",
    "instance-data",
])
def test_a_name_or_public_address_that_only_looks_internal_is_still_left_to_the_proxy(proxy, no_local_lookup, host):
    target = f"http://{host}/final"
    proxy.redirects = {START: (302, target)}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        assert client.get(START).content == b"final-body"
    assert proxy.seen == [START, target]


@pytest.fixture
def fake_ip_lookup(monkeypatch, proxy):
    """A fake-ip proxy answers every local lookup from its declared block, whatever the name means."""
    monkeypatch.setattr(url_safety, "_global_fake_ip_ranges", lambda: (ipaddress.ip_network("198.18.0.0/15"),))
    monkeypatch.setattr(url_safety, "_getaddrinfo", lambda hostname, port=None: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.7", port or 0))])


@pytest.mark.parametrize("host, allow_private, followed", [
    ("app.localhost", False, False), ("0x7f.1", False, False), ("ip6-localhost", False, False),
    ("instance-data.ec2.internal", False, False), ("instance-data.ec2.internal", True, False),
    ("app.localhost", True, True), ("cdn.example", False, True), ("metadata", False, True), ("198.18.0.9", False, True),
])
def test_a_local_answer_does_not_excuse_another_spelling_of_an_internal_address(
        proxy, fake_ip_lookup, monkeypatch, host, allow_private, followed):
    monkeypatch.setattr(url_safety, "_global_allow_private_urls", lambda: allow_private)
    target = f"http://{host}/internal"
    proxy.redirects = {START: (302, target)}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        if followed:
            assert client.get(START).content == b"final-body"
        else:
            with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
                client.get(START)
    assert proxy.seen == ([START, target] if followed else [START])


@pytest.mark.parametrize("target", [INTERNAL, "http://app.localhost/internal", "http://0x7f.1/internal"])
@pytest.mark.parametrize("opt_out", ["on", "unreadable"])
def test_a_public_only_client_reads_no_setting_for_a_redirect(proxy, monkeypatch, target, opt_out):
    def setting():
        if opt_out == "unreadable":
            raise SystemExit("config backend down")  # what ConfigBackendUnavailable is
        return True

    monkeypatch.setattr(url_safety, "_global_allow_private_urls", setting)
    proxy.redirects = {START: (302, target)}
    with create_ssrf_safe_client(public_only=True, timeout=5, follow_redirects=True) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            client.get(START)
    assert proxy.seen == [START]


def test_an_unresolvable_redirect_is_refused_at_connect_on_a_direct_connection(proxy, unresolvable, monkeypatch):
    proxy.redirects = {START: (302, PROXY_ONLY)}
    monkeypatch.delenv("HTTP_PROXY")
    start_only = {"http://media.example": httpx.HTTPTransport(proxy=f"http://127.0.0.1:{proxy.server_address[1]}")}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True, mounts=start_only) as client:
        with pytest.raises(SSRFConnectionBlocked, match="DNS resolution failed"):
            client.get(START)
    assert proxy.seen == [START]


WITH_LOGIN = "http://user:pw@media.example/start"


def test_a_redirect_that_keeps_the_callers_own_login_is_followed(proxy):
    proxy.redirects = {START: (302, "/next"), "http://media.example/next": (302, "/last")}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        response = client.get(WITH_LOGIN)
    assert response.status_code == 200
    assert response.request.headers["authorization"].startswith("Basic ")
    assert proxy.seen == [START, "http://media.example/next", "http://media.example/last"]


@pytest.mark.asyncio
async def test_async_redirect_that_keeps_the_callers_own_login_is_followed(proxy):
    proxy.redirects = {START: (302, "/next")}
    async with create_ssrf_safe_async_client(timeout=5, follow_redirects=True) as client:
        assert (await client.get(WITH_LOGIN)).status_code == 200
    assert proxy.seen == [START, "http://media.example/next"]


def test_a_kept_login_does_not_exempt_an_internal_host_from_the_check(proxy):
    start = "http://127.0.0.1:9/start"
    proxy.redirects = {start: (302, "/internal")}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            client.get("http://user:pw@127.0.0.1:9/start")
    assert proxy.seen == [start]


@pytest.mark.parametrize("first, location", [
    (START, "http://user:pw@media.example/next"),
    (WITH_LOGIN, "http://other:pw@media.example/next"),
    (WITH_LOGIN, "http://user:pw@cdn.example/next"),
    (WITH_LOGIN, "http://user:pw@media.example:8080/next"),
    (WITH_LOGIN, "https://user:pw@media.example/next"),
], ids=["added", "changed", "other-host", "other-port", "other-scheme"])
def test_a_login_the_redirect_brings_is_refused(proxy, first, location):
    proxy.redirects = {START: (302, location)}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            client.get(first)
    assert proxy.seen == [START]


def test_a_later_hop_of_a_redirect_chain_is_checked(proxy):
    proxy.redirects = {START: (302, PUBLIC), PUBLIC: (307, INTERNAL)}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            client.get(START)
    assert proxy.seen == [START, PUBLIC]


def test_sending_the_request_httpx_built_for_the_redirect_is_refused(proxy):
    """``response.next_request`` is how a caller follows a redirect by hand."""
    with create_ssrf_safe_client(timeout=5) as client:
        response = client.get(START)
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            client.send(response.next_request)
    assert proxy.seen == [START]


def test_a_proxied_redirect_to_a_public_address_is_still_followed(proxy):
    proxy.redirects = {START: (302, PUBLIC)}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        response = client.get(START)
    assert (response.status_code, response.content) == (200, b"final-body")
    assert proxy.seen == [START, PUBLIC]


@pytest.mark.asyncio
async def test_async_proxied_redirect_to_a_public_address_is_still_followed(proxy):
    proxy.redirects = {START: (302, PUBLIC)}
    async with create_ssrf_safe_async_client(timeout=5, follow_redirects=True) as client:
        response = await client.get(START)
    assert (response.status_code, response.content) == (200, b"final-body")
    assert proxy.seen == [START, PUBLIC]


@pytest.mark.parametrize("client_follows, request_follows", [(False, None), (True, False)],
                         ids=["client-does-not-follow", "request-opts-out"])
def test_a_redirect_that_is_not_followed_is_returned_to_the_caller(proxy, client_follows, request_follows):
    """Callers that walk redirects themselves read ``Location`` from this response."""
    options = {} if request_follows is None else {"follow_redirects": request_follows}
    with create_ssrf_safe_client(timeout=5, follow_redirects=client_follows) as client:
        response = client.get(START, **options)
    assert (response.status_code, response.headers["location"]) == (302, INTERNAL)
    assert proxy.seen == [START]


def test_a_3xx_httpx_does_not_follow_is_returned_to_the_caller(proxy):
    proxy.redirects = {START: (304, INTERNAL)}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        response = client.get(START)
    assert response.status_code == 304
    assert proxy.seen == [START]


def test_sending_the_redirected_request_again_is_not_a_redirect_hop(proxy):
    """Only the hop after a redirect is checked: the first request of a chain is the caller's to
    vet, also when the same request object is sent a second time."""
    proxy.redirects = {INTERNAL: (302, PUBLIC)}
    with create_ssrf_safe_client(timeout=5) as client:
        request = client.build_request("GET", INTERNAL)
        assert [client.send(request).status_code, client.send(request).status_code] == [302, 302]
    assert proxy.seen == [INTERNAL, INTERNAL]


def test_the_callers_own_hooks_are_kept_and_run_first(proxy):
    calls = []
    hooks = {"request": [lambda request: calls.append(str(request.url))],
             "response": [lambda response: calls.append(response.status_code)]}
    with create_ssrf_safe_client(timeout=5, follow_redirects=True, event_hooks=hooks) as client:
        with pytest.raises(SSRFConnectionBlocked):
            client.get(START)
    assert calls == [START, 302, INTERNAL]
    assert {name: len(listed) for name, listed in hooks.items()} == {"request": 1, "response": 1}


def test_a_client_given_no_hooks_can_still_be_given_some_later(proxy):
    proxy.redirects = {}
    seen = []
    with create_ssrf_safe_client(timeout=5, event_hooks=None) as client:
        client.event_hooks["response"].append(lambda response: seen.append(response.status_code))
        assert isinstance(client.get(START), httpx.Response)
    assert seen == [200]
