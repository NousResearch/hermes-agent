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

def _oauth_metadata(**overrides):
    """An authorization-server metadata document with individual endpoints swapped."""
    from mcp.shared.auth import OAuthMetadata
    payload = {
        "issuer": "https://auth.example.com",
        "authorization_endpoint": "https://auth.example.com/authorize",
        "token_endpoint": "https://auth.example.com/token",
        "registration_endpoint": "https://auth.example.com/register",
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "code_challenge_methods_supported": ["S256"],
    }
    payload.update(overrides)
    return OAuthMetadata.model_validate(payload)


async def _get(client, url):
    async with client:
        return await client.get(url)


@pytest.mark.parametrize("endpoint", [
    "http://169.254.169.254/token",
    "https://[fd00:ec2::254]/register",
    "http://127.0.0.1:9999/authorize",
], ids=lambda v: str(v))
def test_a_discovered_oauth_endpoint_fails_the_same_policy(endpoint):
    """Every discovered authorization/token/registration endpoint is server-controlled input:
    ``tools/mcp_oauth*`` validates each one with this policy before it builds a request."""
    with pytest.raises(InvalidMcpUrlError):
        _validate_remote_mcp_url("oauth", endpoint)


def test_a_metadata_document_advertising_a_metadata_token_endpoint_is_refused():
    """The document is what decides where the client secret and token go."""
    from tools.mcp_oauth_provider import validate_oauth_metadata_endpoints
    doc = _oauth_metadata(token_endpoint="http://169.254.169.254/latest/meta-data/")
    with pytest.raises(InvalidMcpUrlError, match="metadata"):
        validate_oauth_metadata_endpoints("oauth", doc)
    # The private-network opt-in never opens a metadata address...
    with pytest.raises(InvalidMcpUrlError, match="metadata"):
        validate_oauth_metadata_endpoints("oauth", doc, allow_private_networks=True)
    # ... and link-local is never an authorization server either, opt-in or not.
    link_local = _oauth_metadata(token_endpoint="https://169.254.10.10/token")
    for allow in (False, True):
        with pytest.raises(InvalidMcpUrlError, match="link-local"):
            validate_oauth_metadata_endpoints("oauth", link_local, allow_private_networks=allow)


def test_a_private_oauth_endpoint_needs_the_entry_opt_in_and_works_with_it():
    from tools.mcp_oauth_provider import validate_oauth_metadata_endpoints
    doc = _oauth_metadata(token_endpoint="https://192.168.1.10/token")
    with pytest.raises(InvalidMcpUrlError, match="allow_private_networks"):
        validate_oauth_metadata_endpoints("oauth", doc)
    validate_oauth_metadata_endpoints("oauth", doc, allow_private_networks=True)  # no raise


def test_a_legitimate_public_cross_origin_token_endpoint_is_allowed():
    """Split-origin providers (BetterStack, Google, Figma) must keep working: the token endpoint
    lives on the authorization server's host, not the MCP server's."""
    from tools.mcp_oauth_provider import validate_oauth_metadata_endpoints
    doc = _oauth_metadata(issuer="https://auth.example.com",
                          token_endpoint="https://auth.example.com/oauth/token",
                          registration_endpoint="https://auth.example.com/oauth/register")
    validate_oauth_metadata_endpoints("mcp.example.com", doc)  # resource host differs on purpose


def test_an_oauth_client_refuses_a_loopback_endpoint_without_the_opt_in():
    """The OAuth clients ``mcp_oauth_manager``/``mcp_oauth_device`` build are guarded too."""
    client = errors._make_oauth_client(
        httpx, server_name="oauth", inner_transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    with pytest.raises(InvalidMcpUrlError, match="loopback"):
        asyncio.run(_get(client, "http://127.0.0.1:9999/token"))


def test_a_redirect_to_a_metadata_address_is_refused_by_the_oauth_client():
    """Redirects are re-validated: the address guard sits on the transport every follow-up uses."""

    def handler(request):
        if request.url.host == "auth.example.com":
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data"},
                                  request=request)
        return httpx.Response(200, json={}, request=request)

    client = errors._make_oauth_client(
        httpx, server_name="oauth", allow_private_networks=True, follow_redirects=True,
        inner_transport=httpx.MockTransport(handler))
    with patch.object(errors, "_resolve_host_addresses", lambda name, host: [ipaddress.ip_address("1.2.3.4")]):
        with pytest.raises(InvalidMcpUrlError, match="metadata"):
            asyncio.run(_get(client, "https://auth.example.com/.well-known/oauth-authorization-server"))


def test_preflight_metadata_discovery_goes_through_the_address_guard(monkeypatch, tmp_path):
    """``_prefetch_oauth_metadata`` builds its own client: it must not bypass the policy."""
    pytest.importorskip("mcp.client.auth.oauth2", reason="MCP SDK OAuth required")
    from mcp.shared.auth import OAuthClientMetadata
    from pydantic import AnyUrl

    from tools.mcp_oauth import HermesTokenStorage
    from tools.mcp_oauth_manager import _HERMES_PROVIDER_CLS

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    async def _noop_redirect(_url):
        return None

    async def _noop_callback():
        raise AssertionError("callback handler must not run")

    provider = _HERMES_PROVIDER_CLS(
        server_name="srv", server_url="https://mcp.example.com/",
        client_metadata=OAuthClientMetadata(redirect_uris=[AnyUrl("http://127.0.0.1:12345/callback")],
                                            client_name="Hermes Agent"),
        storage=HermesTokenStorage("srv"),
        redirect_handler=_noop_redirect, callback_handler=_noop_callback)
    # The MCP host resolves to loopback: refused before any request leaves, because this client has
    # the address guard and the entry did not opt into private networks.
    with patch.object(errors, "_resolve_host_addresses", lambda name, host: [ipaddress.ip_address("127.0.0.1")]):
        with pytest.raises(InvalidMcpUrlError, match="loopback"):
            asyncio.run(provider._prefetch_oauth_metadata())
    assert provider.context.oauth_metadata is None
