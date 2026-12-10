"""A proxy set without a scheme (``HTTPS_PROXY=proxy.corp:3128``) is an HTTP proxy.

curl, requests and httpx's own env reader all take a bare ``host:port`` as ``http://``. Hermes
hands the env value to clients explicitly (``proxy=`` on MCP transports, the messaging adapters'
aiohttp/httpx sessions, the agent's pooled client), and an explicit ``proxy=`` refuses a bare
value as an unknown scheme, so every remote MCP server and messaging adapter failed behind it.
"""

from __future__ import annotations

import httpx
import pytest

from utils import normalize_proxy_url


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("proxy.corp:3128", "http://proxy.corp:3128"),
        ("127.0.0.1:8080", "http://127.0.0.1:8080"),
        ("bob:pw@proxy.corp:3128", "http://bob:pw@proxy.corp:3128"),
        ("[::1]:8080", "http://[::1]:8080"),
        (" proxy.corp:3128 ", "http://proxy.corp:3128"),
        ("http://proxy.corp:3128", "http://proxy.corp:3128"),
        ("https://proxy.corp:3128", "https://proxy.corp:3128"),
        ("socks://127.0.0.1:7890", "socks5://127.0.0.1:7890"),
        ("socks5h://127.0.0.1:7890", "socks5h://127.0.0.1:7890"),
        ("", None),
        (None, None),
    ],
)
def test_bare_proxy_reads_as_http_and_schemes_are_kept(raw, expected):
    assert normalize_proxy_url(raw) == expected


@pytest.mark.parametrize("raw", ["proxy.corp:3128", "127.0.0.1:8080", "bob:pw@proxy.corp:3128"])
def test_normalized_bare_proxy_builds_a_real_httpx_proxy_transport(raw):
    # Red on base: httpx raises ``ValueError: Unknown scheme for proxy URL`` for the bare value.
    httpx.AsyncHTTPTransport(proxy=normalize_proxy_url(raw))
    httpx.Client(proxy=normalize_proxy_url(raw)).close()
