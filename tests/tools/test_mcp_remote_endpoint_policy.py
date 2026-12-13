"""ADR-003 F5 — remote endpoint policy: no metadata, no private networks by accident.

Cloud metadata endpoints are denied unconditionally; loopback/RFC1918/CGNAT/link-local/ULA/
unspecified (and their IPv4-mapped forms) need the per-server ``allow_private_networks: true``
opt-in; plain ``http://`` to a non-loopback host is refused. The hostname is resolved once, every
address is validated, and the validated set is what the connect-time guard accepts — so a name
that re-resolves elsewhere between check and connect (DNS rebinding) is refused. Redirect targets
are re-validated before they are followed.
"""

import asyncio
import ipaddress
from unittest.mock import patch

import httpx
import pytest

from tools import mcp_tool_errors as errors
from tools.mcp_tool_errors import InvalidMcpUrlError, _validate_remote_mcp_url


@pytest.mark.parametrize("address, allow, blocked", [
    ("169.254.169.254", False, True),    # IMDS: always
    ("169.254.169.254", True, True),     # ... even with the private-network opt-in
    ("169.254.170.2", True, True),       # ECS task metadata
    ("fd00:ec2::254", True, True),       # AWS IMDS over IPv6
    ("127.0.0.1", False, True),
    ("127.0.0.1", True, False),
    ("10.1.2.3", False, True),
    ("10.1.2.3", True, False),
    ("172.16.0.9", False, True),
    ("192.168.0.125", False, True),
    ("100.64.0.7", False, True),         # CGNAT
    ("169.254.10.10", False, True),      # link-local
    ("fe80::1", False, True),
    ("fc00::1", False, True),            # ULA
    ("0.0.0.0", False, True),
    ("::", False, True),
    ("::ffff:127.0.0.1", False, True),   # IPv4-mapped loopback
    ("::ffff:169.254.169.254", True, True),
    ("1.2.3.4", False, False),
    ("2606:4700::1111", False, False),
], ids=lambda v: str(v))
def test_address_policy_table(address, allow, blocked):
    reason = errors._address_policy_violation(ipaddress.ip_address(address), allow_private_networks=allow)
    assert (reason is not None) is blocked


@pytest.mark.parametrize("url, allow, ok", [
    ("https://mcp.example.com/mcp", False, True),
    ("https://mcp.example.com/mcp", True, True),
    ("http://mcp.example.com/mcp", False, False),          # plaintext to a public host
    ("http://mcp.example.com/mcp", True, False),
    ("http://127.0.0.1:8931/mcp", False, False),           # loopback without the opt-in
    ("http://127.0.0.1:8931/mcp", True, True),
    ("http://localhost:3000/mcp", True, True),
    ("http://169.254.169.254/latest/meta-data", True, False),
    ("https://[fd00:ec2::254]/x", True, False),
    ("https://metadata.google.internal/computeMetadata/v1/", True, False),
    ("http://metadata.google.internal/", True, False),
], ids=lambda v: str(v))
def test_url_policy(url, allow, ok):
    with patch.object(errors, "_resolve_host_addresses", lambda name, host: [ipaddress.ip_address("1.2.3.4")]):
        if ok:
            assert _validate_remote_mcp_url("srv", url, allow_private_networks=allow) == url
        else:
            with pytest.raises(InvalidMcpUrlError):
                _validate_remote_mcp_url("srv", url, allow_private_networks=allow)


def test_stub_loopback_server_is_rejected_unless_opted_in():
    url = "http://127.0.0.1:8931/mcp"
    with pytest.raises(InvalidMcpUrlError, match="allow_private_networks"):
        _validate_remote_mcp_url("playwright-bridge", url)
    assert _validate_remote_mcp_url("playwright-bridge", url, allow_private_networks=True) == url


def test_resolution_validates_every_address():
    """A DNS answer mixing a public and a private address is refused (no 'first one wins')."""
    with patch.object(errors, "_resolve_host_addresses",
                      lambda name, host: [ipaddress.ip_address("1.2.3.4"),
                                          ipaddress.ip_address("127.0.0.1")]):
        with pytest.raises(InvalidMcpUrlError, match="127.0.0.1"):
            _validate_remote_mcp_url("srv", "https://split.example/mcp", resolve=True)


def test_unresolvable_host_fails_closed():
    with patch.object(errors, "_resolve_host_addresses",
                      side_effect=InvalidMcpUrlError("Invalid MCP URL for 'srv': cannot resolve")):
        with pytest.raises(InvalidMcpUrlError):
            errors._validate_remote_endpoint("srv", "https://nx.example/mcp")


def test_endpoint_pins_the_validated_addresses():
    with patch.object(errors, "_resolve_host_addresses",
                      lambda name, host: [ipaddress.ip_address("1.2.3.4"), ipaddress.ip_address("5.6.7.8")]):
        _url, pinned = errors._validate_remote_endpoint("srv", "https://multi.example/mcp")
    assert pinned == frozenset({ipaddress.ip_address("1.2.3.4"), ipaddress.ip_address("5.6.7.8")})


# --------------------------------------------------------------- resolve-then-connect

class _Inner:
    """Transport double: records the requests it is actually asked to send."""

    def __init__(self):
        self.requests = []

    async def handle_async_request(self, request):
        self.requests.append(str(request.url))
        return httpx.Response(200, json={})

    async def aclose(self):
        pass


def _guarded(pinned, allow=False):
    inner = _Inner()
    guard = errors._make_address_guard_transport(
        httpx, inner, server_name="srv", pinned_addresses=pinned, allow_private_networks=allow)
    return guard, inner


def test_rebinding_is_refused_before_the_request_is_sent():
    """The check saw 1.2.3.4; by connect time the name resolves to loopback."""
    answers = iter([[ipaddress.ip_address("1.2.3.4")], [ipaddress.ip_address("127.0.0.1")]])
    with patch.object(errors, "_resolve_host_addresses", lambda name, host: next(answers)):
        _url, pinned = errors._validate_remote_endpoint("srv", "https://rebind.example/mcp")  # check
        guard, inner = _guarded(pinned, allow=True)  # allow_private only so the REBIND rule is what bites
        with pytest.raises(InvalidMcpUrlError, match="rebinding"):
            asyncio.run(guard.handle_async_request(httpx.Request("GET", "https://rebind.example/mcp")))
    assert inner.requests == []  # the pinned address is what connects; this never left


def test_a_metadata_target_is_refused_at_the_transport(monkeypatch):
    guard, inner = _guarded(None, allow=True)
    with pytest.raises(InvalidMcpUrlError, match="metadata"):
        asyncio.run(guard.handle_async_request(httpx.Request("GET", "http://169.254.169.254/latest/meta-data")))
    assert inner.requests == []


def test_a_loopback_target_is_refused_without_the_opt_in():
    guard, inner = _guarded(None, allow=False)
    with pytest.raises(InvalidMcpUrlError, match="loopback"):
        asyncio.run(guard.handle_async_request(httpx.Request("GET", "http://127.0.0.1:8931/mcp")))
    assert inner.requests == []


# --------------------------------------------------------------- redirect re-validation

def _redirect_to(target: str):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": target}, request=request)
    return httpx.MockTransport(handler)


def test_a_redirect_to_a_metadata_address_is_refused():
    from tools.mcp_tool_errors import _make_redirect_header_stripper
    build = _make_redirect_header_stripper(
        httpx, httpx.URL("https://ok.example/mcp"),
        url_policy=lambda target: _validate_remote_mcp_url("srv", str(target), allow_private_networks=True))

    async def _go():
        async with build(transport=_redirect_to("http://169.254.169.254/latest/meta-data"),
                         follow_redirects=True) as client:
            await client.get("https://ok.example/mcp")
    with pytest.raises(InvalidMcpUrlError, match="metadata"):
        asyncio.run(_go())


def test_a_redirect_to_another_public_host_is_followed():
    from tools.mcp_tool_errors import _make_redirect_header_stripper

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "ok.example":
            return httpx.Response(302, headers={"location": "https://other.example/mcp"}, request=request)
        return httpx.Response(200, json={"ok": True}, request=request)

    build = _make_redirect_header_stripper(
        httpx, httpx.URL("https://ok.example/mcp"),
        url_policy=lambda target: _validate_remote_mcp_url("srv", str(target)))

    async def _go():
        async with build(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
            return await client.get("https://ok.example/mcp")
    assert asyncio.run(_go()).status_code == 200


# -------------------------------------------------------------------- OAuth endpoints

@pytest.mark.parametrize("endpoint", [
    "http://169.254.169.254/token",
    "https://[fd00:ec2::254]/register",
    "http://127.0.0.1:9999/authorize",
], ids=lambda v: str(v))
def test_a_discovered_oauth_endpoint_fails_the_same_policy(endpoint):
    """The validator is the seam the OAuth side must call for every discovered
    authorization/token/registration endpoint (wiring in ``tools/mcp_oauth*`` is a follow-up:
    those files are outside this stream's ownership)."""
    with pytest.raises(InvalidMcpUrlError):
        _validate_remote_mcp_url("oauth", endpoint)
