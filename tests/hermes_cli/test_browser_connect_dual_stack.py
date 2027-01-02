"""Dual-stack loopback discovery + port-squatter handling for /browser connect.

Regression context: on Windows, an IDE debugger (VS Code js-debug) holding
127.0.0.1:9222 pushes a Chrome launched with --remote-debugging-port=9222
onto [::1]:9222 only. The old IPv4-only probe missed the live browser AND
hung against the squatter (accepts TCP, never answers HTTP), driving the
whole connect past the desktop GUI's RPC timeout
("error: request timed out: browser.manage").
"""

from __future__ import annotations

import socket

import pytest

from hermes_cli.browser_connect import (
    discover_local_cdp_url,
    find_free_debug_port,
    local_port_in_use,
)
from tests.loopback_ports import listen_port as _free_port


class TestDiscoverLocalCdpUrl:
    def test_returns_none_when_nothing_listens(self):
        port = _free_port()
        assert discover_local_cdp_url(port, timeout=0.3) is None


    def test_finds_ipv6_only_endpoint(self, monkeypatch):
        """When only [::1] speaks CDP (IPv4 side squatted), discovery
        returns the IPv6 URL instead of giving up."""
        import hermes_cli.browser_connect as bc

        def _ready(url: str, timeout: float = 1.0) -> bool:
            return "[::1]" in url

        monkeypatch.setattr(bc, "is_browser_debug_ready", _ready)
        assert bc.discover_local_cdp_url(9222) == "http://[::1]:9222"


class TestLocalPortInUse:
    def test_free_port_reports_unused(self):
        assert local_port_in_use(_free_port(), timeout=0.3) is False


class TestFindFreeDebugPort:
    def test_skips_occupied_successor(self):
        """When preferred+1 is held on IPv4, the next candidate is chosen."""
        preferred = _free_port()
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            blocker.bind(("127.0.0.1", preferred + 1))
            blocker.listen(1)
            port = find_free_debug_port(preferred)
            assert port != preferred + 1
            assert port > preferred
        except OSError:
            pytest.skip("successor port unavailable to bind in this environment")
        finally:
            blocker.close()
