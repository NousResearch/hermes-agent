"""Tests for the API server bind-address startup guard.

Validates that is_network_accessible() correctly classifies addresses and
that connect() refuses to start without API_SERVER_KEY.
"""

import socket
from unittest.mock import patch

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.base import is_network_accessible
from gateway.platforms.tcp_site import has_live_listener


def _timeout_create_connection(address, timeout=None, source_address=None, *, all_errors=False):
    err = TimeoutError("timed out")
    if all_errors:
        raise ExceptionGroup("create_connection failed", [err])
    raise err


# ---------------------------------------------------------------------------
# Unit tests: is_network_accessible()
# ---------------------------------------------------------------------------


class TestIsNetworkAccessible:
    """Direct tests for the address classification helper."""

    # -- Loopback (safe, should return False) --


    def test_ipv4_mapped_loopback(self):
        # ::ffff:127.0.0.1 — Python's is_loopback returns False for mapped
        # addresses; the helper must unwrap and check ipv4_mapped.
        assert is_network_accessible("::ffff:127.0.0.1") is False

    # -- Network-accessible (should return True) --


    def test_ipv6_wildcard(self):
        # This is the bypass vector that the string-based check missed.
        assert is_network_accessible("::") is True


    def test_private_ipv4(self):
        assert is_network_accessible("10.0.0.1") is True


    # -- Hostname resolution --


    def test_hostname_mixed_resolution(self):
        """If a hostname resolves to both loopback and non-loopback, it's
        network-accessible (any non-loopback address is enough)."""
        mixed_result = [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("10.0.0.1", 0)),
        ]
        with patch("gateway.platforms.base._socket.getaddrinfo", return_value=mixed_result):
            assert is_network_accessible("dual-host.local") is True


# ---------------------------------------------------------------------------
# Integration tests: connect() startup guard
# ---------------------------------------------------------------------------


class TestConnectBindGuard:
    """Verify that connect() refuses dangerous configurations."""


    @pytest.mark.asyncio
    async def test_refuses_loopback_without_key(self):
        """Loopback binds are still an auth boundary and require API_SERVER_KEY."""
        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1"}))
        assert adapter._api_key == ""
        assert is_network_accessible(adapter._host) is False
        result = await adapter.connect()
        assert result is False
        assert adapter._app is None
        assert adapter._background_tasks == set()


        # Combined: the guard condition is False (key is set), so it passes


# ---------------------------------------------------------------------------
# Integration tests: bind mechanics (direct bind, no pre-probe — #10297)
# ---------------------------------------------------------------------------


class TestBindMechanics:
    """connect() binds directly instead of pre-probing 127.0.0.1.

    The old ``_port_is_available()`` probe connected to 127.0.0.1 only and
    reported a lingering TIME_WAIT socket as "in use", failing gateway
    restarts for up to ~60s (#10297). The fix removes the probe: bind
    directly, keep SO_REUSEADDR default semantics on Linux (rebind past
    TIME_WAIT), and surface a real bind conflict as a clean ``False`` with
    the runner torn down.
    """

    _KEY = "sk-test-strong-key-0123456789"

    def _make_adapter(self, port: int) -> APIServerAdapter:
        return APIServerAdapter(
            PlatformConfig(
                enabled=True,
                extra={"host": "127.0.0.1", "port": port, "key": self._KEY},
            )
        )

    @staticmethod
    def _free_port() -> int:
        with socket.socket() as s:
            s.bind(("", 0))
            return s.getsockname()[1]

    @pytest.mark.asyncio
    async def test_immediate_rebind_after_disconnect(self):
        """A restarted adapter can rebind the same port immediately.

        This is the #10297 symptom: the old pre-probe (and disabled address
        reuse) made a quick gateway restart fail while the previous socket
        sat in TIME_WAIT.
        """
        port = self._free_port()
        first = self._make_adapter(port)
        assert await first.connect() is True
        await first.disconnect()

        second = self._make_adapter(port)
        try:
            assert await second.connect() is True
        finally:
            await second.disconnect()


    @pytest.mark.platforms("macos")  # the exclusive bind (reuse_address=False) is a Darwin-only path
    @pytest.mark.asyncio
    async def test_rebind_over_time_wait(self):
        """A port held only by a server-side TIME_WAIT socket (the previous gateway closed a
        connection first) must not fail the bind on macOS, where address reuse is disabled."""
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        client = socket.create_connection(("127.0.0.1", port))
        accepted, _ = listener.accept()
        accepted.close()  # the side closing first enters TIME_WAIT
        client.close()
        listener.close()
        adapter = self._make_adapter(port)
        try:
            assert await adapter.connect() is True
            assert adapter.has_fatal_error is False
        finally:
            await adapter.disconnect()

    @pytest.mark.platforms("macos")
    @pytest.mark.asyncio
    async def test_rebind_over_time_wait_when_connect_probe_times_out(self):
        """Regression for #178709: connecting to a closed port on the host's own Tailscale/utun IP
        times out on macOS instead of raising ConnectionRefusedError, yet TIME_WAIT must still rebind."""
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        client = socket.create_connection(("127.0.0.1", port))
        accepted, _ = listener.accept()
        accepted.close()
        client.close()
        listener.close()
        adapter = self._make_adapter(port)
        with patch("gateway.platforms.tcp_site.socket.create_connection", side_effect=_timeout_create_connection):
            try:
                assert await adapter.connect() is True
                assert adapter.has_fatal_error is False
            finally:
                await adapter.disconnect()

    @pytest.mark.platforms("macos")
    def test_has_live_listener_darwin_timeout_probe_distinguishes_time_wait_from_listeners(self):
        """When the TCP connect probe times out on macOS, Darwin PCB bind probes allow TIME_WAIT and
        unrelated address families while still detecting exact, wildcard, mapped, and non-local binds."""
        # 1. Server-side TIME_WAIT on IPv4 and IPv6 -> False (no live listener).
        for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
            srv = socket.socket(family, socket.SOCK_STREAM)
            srv.bind((host, 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            cli = socket.create_connection((host, port))
            acc, _ = srv.accept()
            acc.close()
            cli.close()
            srv.close()
            with patch("gateway.platforms.tcp_site.socket.create_connection", side_effect=_timeout_create_connection):
                assert has_live_listener(host, port) is False

        # 2. Mixed multi-address connect outcomes ([refused, timeout] in either order) probe all resolved addresses.
        free_v4 = self._free_port()
        for errors in (
            [ConnectionRefusedError("refused"), TimeoutError("timed out")],
            [TimeoutError("timed out"), ConnectionRefusedError("refused")],
        ):
            group = ExceptionGroup("create_connection failed", errors)
            with patch("gateway.platforms.tcp_site.socket.create_connection", side_effect=group):
                assert has_live_listener("localhost", free_v4) is False
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
                    blocker.bind(("127.0.0.1", 0))
                    blocker.listen(1)
                    assert has_live_listener("localhost", blocker.getsockname()[1]) is True

        # 3. Exact, IPv4 wildcard (including against IPv4-mapped IPv6), and IPv6 wildcard listeners -> True;
        #    non-conflicting cross-family wildcard (IPv6-only :: vs 127.0.0.1, 0.0.0.0 vs ::1) -> False.
        with patch("gateway.platforms.tcp_site.socket.create_connection", side_effect=_timeout_create_connection):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as exact_v4:
                exact_v4.bind(("127.0.0.1", 0))
                exact_v4.listen(1)
                p = exact_v4.getsockname()[1]
                assert has_live_listener("127.0.0.1", p) is True

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as wild_v4:
                wild_v4.bind(("0.0.0.0", 0))
                wild_v4.listen(1)
                p = wild_v4.getsockname()[1]
                assert has_live_listener("127.0.0.1", p) is True
                assert has_live_listener("::ffff:127.0.0.1", p) is True
                assert has_live_listener("::1", p) is False

            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as wild_v6_only:
                wild_v6_only.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                wild_v6_only.bind(("::", 0))
                wild_v6_only.listen(1)
                p = wild_v6_only.getsockname()[1]
                assert has_live_listener("::1", p) is True
                assert has_live_listener("127.0.0.1", p) is False

            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as wild_v6_dual:
                wild_v6_dual.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                wild_v6_dual.bind(("::", 0))
                wild_v6_dual.listen(1)
                p = wild_v6_dual.getsockname()[1]
                assert has_live_listener("::1", p) is True
                assert has_live_listener("127.0.0.1", p) is True

            # Fail-closed boundaries: unassigned non-local IP (EADDRNOTAVAIL), wildcard host, port 0.
            assert has_live_listener("198.51.100.1", free_v4) is True
            assert has_live_listener("0.0.0.0", free_v4) is True
            assert has_live_listener("127.0.0.1", 0) is True

    @pytest.mark.asyncio
    async def test_port_conflict_sets_non_retryable_fatal_error(self):
        """A real port conflict (EADDRINUSE) must set a non-retryable fatal
        error so the reconnect watcher drops the platform from the retry
        queue instead of looping indefinitely.

        Previously connect() returned bare ``False``, which the reconnect
        watcher treated as retryable — retrying every 5 minutes forever,
        filling errors.log and leaking 2 fds per retry (#52132: 1568+
        retries over 5 days in a multi-profile setup).
        """
        port = self._free_port()
        first = self._make_adapter(port)
        assert await first.connect() is True
        second = self._make_adapter(port)
        try:
            result = await second.connect()
            assert result is False
            assert second.has_fatal_error is True
            assert second.fatal_error_retryable is False
            assert second.fatal_error_code == "api_server_port_in_use"
            assert str(port) in (second.fatal_error_message or "")
        finally:
            await first.disconnect()
            await second.disconnect()
