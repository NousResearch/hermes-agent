"""Tests for plugins.platforms.telegram.telegram_network – fallback transport layer.

Background
----------
api.telegram.org resolves to an IP (e.g. 149.154.166.110) that is unreachable
from some networks.  The workaround: route TCP through a different IP in the
same Telegram-owned 149.154.160.0/20 block (e.g. 149.154.167.220) while
keeping TLS SNI and the Host header as api.telegram.org so Telegram's edge
servers still accept the request.  This is the programmatic equivalent of:

    curl --resolve api.telegram.org:443:149.154.167.220 https://api.telegram.org/bot<token>/getMe

The TelegramFallbackTransport implements this: try known IPv4 Telegram API
IPs first (so a blackholed IPv6 AAAA for the hostname cannot hang
initialize — #87015), then fall through to the dual-stack hostname last,
and "stick" to whichever path works.
"""

import asyncio
import contextlib
import logging

import httpx
import pytest
import socket

import plugins.platforms.telegram.telegram_network as tnet

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeTransport(httpx.AsyncBaseTransport):
    """Records calls and raises / returns based on a host→action mapping."""

    def __init__(self, calls, behavior):
        self.calls = calls
        self.behavior = behavior
        self.closed = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(
            {
                "url_host": request.url.host,
                "host_header": request.headers.get("host"),
                "sni_hostname": request.extensions.get("sni_hostname"),
                "path": request.url.path,
            }
        )
        action = self.behavior.get(request.url.host, "ok")
        if action == "timeout":
            raise httpx.ConnectTimeout("timed out")
        if action == "connect_error":
            raise httpx.ConnectError("connect error")
        if isinstance(action, Exception):
            raise action
        return httpx.Response(200, request=request, text="ok")

    async def aclose(self) -> None:
        self.closed = True

def _fake_transport_factory(calls, behavior):
    """Returns a factory that creates FakeTransport instances."""
    instances = []

    def factory(**kwargs):
        t = FakeTransport(calls, behavior)
        instances.append(t)
        return t

    factory.instances = instances
    return factory

def _telegram_request(path="/botTOKEN/getMe"):
    return httpx.Request("GET", f"https://api.telegram.org{path}")

# ═══════════════════════════════════════════════════════════════════════════
# IP parsing & validation
# ═══════════════════════════════════════════════════════════════════════════

class TestParseFallbackIpEnv:
    def test_filters_invalid_and_ipv6(self):
        ips = tnet.parse_fallback_ip_env("149.154.167.220, bad, 2001:67c:4e8:f004::9,149.154.167.220")
        assert ips == ["149.154.167.220", "149.154.167.220"]

    def test_none_returns_empty(self):
        assert tnet.parse_fallback_ip_env(None) == []

# ═══════════════════════════════════════════════════════════════════════════
# Request rewriting
# ═══════════════════════════════════════════════════════════════════════════

class TestRewriteRequestForIp:
    def test_preserves_host_and_sni(self):
        request = _telegram_request()
        rewritten = tnet._rewrite_request_for_ip(request, "149.154.167.220")

        assert rewritten.url.host == "149.154.167.220"
        assert rewritten.headers["host"] == "api.telegram.org"
        assert rewritten.extensions["sni_hostname"] == "api.telegram.org"
        assert rewritten.url.path == "/botTOKEN/getMe"

# ═══════════════════════════════════════════════════════════════════════════
# Fallback transport – core behavior
# ═══════════════════════════════════════════════════════════════════════════

class TestFallbackTransport:
    """IPv4 literals first → hostname last → stick to whichever works."""

    @pytest.mark.asyncio
    async def test_ipv4_literal_tried_before_hostname_and_becomes_sticky(self, monkeypatch):
        calls = []
        behavior = {"api.telegram.org": "timeout", "149.154.167.220": "ok"}
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", _fake_transport_factory(calls, behavior))

        transport = tnet.TelegramFallbackTransport(["149.154.167.220"])
        resp = await transport.handle_async_request(_telegram_request())

        assert resp.status_code == 200
        assert transport._sticky_ip == "149.154.167.220"
        assert [c["url_host"] for c in calls] == ["149.154.167.220"]
        assert calls[0]["host_header"] == "api.telegram.org"
        assert calls[0]["sni_hostname"] == "api.telegram.org"

        # Second request goes straight to sticky IP
        calls.clear()
        resp2 = await transport.handle_async_request(_telegram_request())
        assert resp2.status_code == 200
        assert calls[0]["url_host"] == "149.154.167.220"

    @pytest.mark.asyncio
    async def test_sticky_ip_tried_first_but_falls_through_if_stale(self, monkeypatch):
        """If the sticky IP stops working, the transport retries others."""
        calls = []
        behavior = {
            "api.telegram.org": "timeout",
            "149.154.167.220": "ok",
            "149.154.167.221": "ok",
        }
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", _fake_transport_factory(calls, behavior))

        transport = tnet.TelegramFallbackTransport(["149.154.167.220", "149.154.167.221"])

        # First request: .220 works immediately (IPv4-first) → becomes sticky
        await transport.handle_async_request(_telegram_request())
        assert transport._sticky_ip == "149.154.167.220"

        # Now .220 goes bad too
        calls.clear()
        behavior["149.154.167.220"] = "timeout"

        resp = await transport.handle_async_request(_telegram_request())
        assert resp.status_code == 200
        # Sticky .220 fails → remaining IPv4 .221 works. Hostname is last
        # and is never needed.
        assert [c["url_host"] for c in calls] == ["149.154.167.220", "149.154.167.221"]
        assert transport._sticky_ip == "149.154.167.221"

    @pytest.mark.asyncio
    async def test_hostname_tried_last_when_ipv4_fails(self, monkeypatch):
        """IPv6-only / seed-IP-blocked hosts still reach the hostname last."""
        calls = []
        behavior = {"149.154.167.220": "timeout", "api.telegram.org": "ok"}
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", _fake_transport_factory(calls, behavior))
        transport = tnet.TelegramFallbackTransport(["149.154.167.220"])
        resp = await transport.handle_async_request(_telegram_request())
        assert resp.status_code == 200
        assert [c["url_host"] for c in calls] == ["149.154.167.220", "api.telegram.org"]
        assert transport._sticky_ip is None

    @pytest.mark.asyncio
    async def test_recovered_request_logs_failures_at_info_not_warning(self, monkeypatch, caplog):
        """A pinned-IP failure that recovers on the next IP in the same
        request must not log WARNING; WARNING is reserved for all-paths
        exhaustion (#152898)."""
        calls = []
        behavior = {
            "api.telegram.org": "timeout",
            "149.154.167.220": "ok",
            "149.154.167.221": "ok",
        }
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", _fake_transport_factory(calls, behavior))
        transport = tnet.TelegramFallbackTransport(["149.154.167.220", "149.154.167.221"])

        await transport.handle_async_request(_telegram_request())
        assert transport._sticky_ip == "149.154.167.220"

        behavior["149.154.167.220"] = "timeout"
        calls.clear()
        with caplog.at_level(logging.INFO, logger=tnet.__name__):
            resp = await transport.handle_async_request(_telegram_request())
        assert resp.status_code == 200
        assert [c["url_host"] for c in calls] == ["149.154.167.220", "149.154.167.221"]
        assert transport._sticky_ip == "149.154.167.221"
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            "149.154.167.220" in r.getMessage() and r.levelno == logging.INFO
            for r in caplog.records
        )

    @pytest.mark.asyncio
    async def test_all_paths_failing_logs_one_warning(self, monkeypatch, caplog):
        """When every path fails, the walk logs a single WARNING naming all
        of them (#152898)."""
        calls = []
        behavior = {
            "149.154.167.220": "timeout",
            "149.154.167.221": "timeout",
            "api.telegram.org": "timeout",
        }
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", _fake_transport_factory(calls, behavior))
        transport = tnet.TelegramFallbackTransport(["149.154.167.220", "149.154.167.221"])
        with caplog.at_level(logging.INFO, logger=tnet.__name__):
            with pytest.raises(httpx.ConnectTimeout):
                await transport.handle_async_request(_telegram_request())
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "149.154.167.220" in warnings[0].getMessage()
        assert "149.154.167.221" in warnings[0].getMessage()
        assert "api.telegram.org" in warnings[0].getMessage()

    @pytest.mark.asyncio
    async def test_non_retryable_error_after_a_failed_path_still_logs_the_warning(self, monkeypatch, caplog):
        """IP 1 times out on connect, IP 2 read-times out: the request fails, so the earlier
        connect failure (INFO so far) must reach the WARNING too (#153448 review)."""
        calls = []
        behavior = {"149.154.167.220": "timeout", "149.154.167.221": httpx.ReadTimeout("read timed out")}
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", _fake_transport_factory(calls, behavior))
        transport = tnet.TelegramFallbackTransport(["149.154.167.220", "149.154.167.221"])
        with caplog.at_level(logging.INFO, logger=tnet.__name__):
            with pytest.raises(httpx.ReadTimeout):
                await transport.handle_async_request(_telegram_request())
        assert [c["url_host"] for c in calls] == ["149.154.167.220", "149.154.167.221"]
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "149.154.167.220" in warnings[0] and "149.154.167.221" in warnings[0]
        assert "all paths" not in warnings[0]

    @pytest.mark.asyncio
    async def test_budget_exhaustion_does_not_claim_untried_paths_failed(self, monkeypatch, caplog):
        """A slow pool reset consumes the stock 15s connect budget, leaving later
        pinned IPs and the hostname untried (#152898)."""

        class Clock:
            now = 0.0

            def monotonic(self):
                return self.now

        clock = Clock()
        monkeypatch.setattr(tnet, "time", clock)
        calls = []
        behavior = {"149.154.167.220": "timeout"}
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", _fake_transport_factory(calls, behavior))
        transport = tnet.TelegramFallbackTransport(
            ["149.154.167.220", "149.154.167.221"],
            connect_budget=tnet._WALK_CONNECT_BUDGET_S,
        )

        async def slow_pool_reset(_ip, _transport):
            clock.now = tnet._WALK_CONNECT_BUDGET_S + 1.0

        monkeypatch.setattr(transport, "_reset_fallback", slow_pool_reset)
        with caplog.at_level(logging.INFO, logger=tnet.__name__):
            with pytest.raises(httpx.ConnectTimeout):
                await transport.handle_async_request(_telegram_request())

        assert [call["url_host"] for call in calls] == ["149.154.167.220"]
        warnings = [
            record for record in caplog.records
            if record.name == tnet.__name__ and record.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        message = warnings[0].getMessage()
        assert "connect budget exhausted before all paths were tried" in message
        assert "149.154.167.220" in message
        assert "149.154.167.221" not in message
        assert "api.telegram.org" not in message

class TestFallbackTransportPassthrough:
    """Requests that don't need fallback behavior."""

    @pytest.mark.asyncio
    async def test_non_telegram_host_bypasses_fallback(self, monkeypatch):
        calls = []
        behavior = {}
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", _fake_transport_factory(calls, behavior))

        transport = tnet.TelegramFallbackTransport(["149.154.167.220"])
        request = httpx.Request("GET", "https://example.com/path")
        resp = await transport.handle_async_request(request)

        assert resp.status_code == 200
        assert calls[0]["url_host"] == "example.com"
        assert transport._sticky_ip is tnet._UNSET

class TestFallbackTransportInit:

    def test_uses_proxy_env_for_primary_and_fallback_transports(self, monkeypatch):
        seen_kwargs = []

        def factory(**kwargs):
            seen_kwargs.append(kwargs.copy())
            return FakeTransport([], {})

        for key in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy", "TELEGRAM_PROXY", "NO_PROXY", "no_proxy"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:8080")
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", factory)

        transport = tnet.TelegramFallbackTransport(["149.154.167.220"])

        assert transport._fallback_ips == ["149.154.167.220"]
        # Fallback pools are now built lazily (#63311), so __init__ constructs
        # only the primary transport. Force the fallback pool to materialize to
        # observe its kwargs.
        import asyncio

        asyncio.run(transport._get_fallback("149.154.167.220"))
        assert len(seen_kwargs) == 2
        assert all(kwargs["proxy"] == "http://proxy.example:8080" for kwargs in seen_kwargs)

    def test_no_proxy_bypasses_fallback_ip_cidr(self, monkeypatch):
        seen_kwargs = []

        def factory(**kwargs):
            seen_kwargs.append(kwargs.copy())
            return FakeTransport([], {})

        for key in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy", "TELEGRAM_PROXY", "NO_PROXY", "no_proxy"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:8080")
        monkeypatch.setenv("NO_PROXY", "149.154.160.0/20")
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", factory)

        transport = tnet.TelegramFallbackTransport(["149.154.167.220"])

        assert transport._fallback_ips == ["149.154.167.220"]
        # Lazy fallback build (#63311): materialize the fallback pool.
        import asyncio

        asyncio.run(transport._get_fallback("149.154.167.220"))
        assert len(seen_kwargs) == 2
        assert all("proxy" not in kwargs for kwargs in seen_kwargs)

    def test_forwards_limits_to_inner_transports(self, monkeypatch):
        """Verify that caller-supplied limits reach the inner
        AsyncHTTPTransport instances (#58790).  httpx ignores the
        client-level limits kwarg when a custom transport is
        supplied, so the limits must be forwarded via transport_kwargs.
        """
        seen_kwargs = []

        def factory(**kwargs):
            seen_kwargs.append(kwargs.copy())
            return FakeTransport([], {})

        for key in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy", "TELEGRAM_PROXY", "NO_PROXY", "no_proxy"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", factory)

        custom_limits = httpx.Limits(
            max_connections=42,
            max_keepalive_connections=10,
            keepalive_expiry=30.0,
        )
        transport = tnet.TelegramFallbackTransport(
            ["149.154.167.220"], limits=custom_limits
        )

        # Lazy fallback build (#63311): __init__ builds only the primary; the
        # fallback pool is constructed on demand. Materialize it so both the
        # primary and the fallback are observed.
        import asyncio

        asyncio.run(transport._get_fallback("149.154.167.220"))
        # 1 primary + 1 fallback = 2 AsyncHTTPTransport instances
        assert len(seen_kwargs) == 2
        for kw in seen_kwargs:
            assert "limits" in kw
            # Caller-supplied limits must win over the setdefault default.
            assert kw["limits"] is custom_limits
            assert "socket_options" in kw
            assert any(
                opt[0] == socket.SOL_SOCKET
                and opt[1] == socket.SO_KEEPALIVE
                and opt[2] == 1
                for opt in kw["socket_options"]
            )

class TestFallbackTransportClose:
    @pytest.mark.asyncio
    async def test_aclose_closes_all_transports(self, monkeypatch):
        factory = _fake_transport_factory([], {})
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", factory)

        transport = tnet.TelegramFallbackTransport(["149.154.167.220", "149.154.167.221"])
        # Lazy fallback build (#63311): materialize both fallback pools so
        # aclose() has something to tear down.
        await transport._get_fallback("149.154.167.220")
        await transport._get_fallback("149.154.167.221")
        await transport.aclose()

        # 1 primary + 2 fallback transports
        assert len(factory.instances) == 3
        assert all(t.closed for t in factory.instances)

# ═══════════════════════════════════════════════════════════════════════════
# Config layer – TELEGRAM_FALLBACK_IPS env → config.extra
# ═══════════════════════════════════════════════════════════════════════════

class TestConfigFallbackIps:
    def test_env_var_populates_config_extra(self, monkeypatch):
        from gateway.config import GatewayConfig, Platform, PlatformConfig, _apply_env_overrides

        monkeypatch.setenv("TELEGRAM_FALLBACK_IPS", "149.154.167.220,149.154.167.221")
        config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="tok")})
        _apply_env_overrides(config)

        assert config.platforms[Platform.TELEGRAM].extra["fallback_ips"] == [
            "149.154.167.220", "149.154.167.221",
        ]

# ═══════════════════════════════════════════════════════════════════════════
# Adapter layer – _fallback_ips() reads config correctly
# ═══════════════════════════════════════════════════════════════════════════

class TestAdapterFallbackIps:
    def _make_adapter(self, extra=None):
        import sys
        from unittest.mock import MagicMock

        # Ensure telegram mock is in place
        if "telegram" not in sys.modules or not hasattr(sys.modules["telegram"], "__file__"):
            mod = MagicMock()
            mod.ext.ContextTypes.DEFAULT_TYPE = type(None)
            mod.constants.ParseMode.MARKDOWN_V2 = "MarkdownV2"
            mod.constants.ChatType.GROUP = "group"
            mod.constants.ChatType.SUPERGROUP = "supergroup"
            mod.constants.ChatType.CHANNEL = "channel"
            mod.constants.ChatType.PRIVATE = "private"
            for name in ("telegram", "telegram.ext", "telegram.constants", "telegram.request"):
                sys.modules.setdefault(name, mod)

        from gateway.config import PlatformConfig
        from plugins.platforms.telegram.adapter import TelegramAdapter

        config = PlatformConfig(enabled=True, token="test-token")
        if extra:
            config.extra.update(extra)
        return TelegramAdapter(config)

    def test_list_in_extra(self):
        adapter = self._make_adapter(extra={"fallback_ips": ["149.154.167.220"]})
        assert adapter._fallback_ips() == ["149.154.167.220"]

    def test_csv_string_in_extra(self):
        adapter = self._make_adapter(extra={"fallback_ips": "149.154.167.220,149.154.167.221"})
        assert adapter._fallback_ips() == ["149.154.167.220", "149.154.167.221"]

# ═══════════════════════════════════════════════════════════════════════════
# DoH auto-discovery
# ═══════════════════════════════════════════════════════════════════════════

def _doh_answer(*ips: str) -> dict:
    """Build a minimal DoH JSON response with A records."""
    return {"Answer": [{"type": 1, "data": ip} for ip in ips]}

class FakeDoHClient:
    """Mock httpx.AsyncClient for DoH queries."""

    def __init__(self, responses: dict):
        # responses: URL prefix → (status, json_body) | Exception
        self._responses = responses
        self.requests_made: list[dict] = []

    @staticmethod
    def _make_response(status, body, url):
        """A streamed httpx.Response with a request attached (needed for raise_for_status)."""
        import json as _json
        return httpx.Response(status, stream=httpx.ByteStream(_json.dumps(body).encode()), request=httpx.Request("GET", url))

    @contextlib.asynccontextmanager
    async def stream(self, method, url, *, params=None, headers=None, **kwargs):
        self.requests_made.append({"url": url, "params": params, "headers": headers})
        for prefix, action in self._responses.items():
            if url.startswith(prefix):
                if isinstance(action, Exception):
                    raise action
                status, body = action
                yield self._make_response(status, body, url)
                return
        yield self._make_response(200, {}, url)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

class TestDiscoverFallbackIps:
    """Tests for discover_fallback_ips() — DoH-based auto-discovery."""

    def _patch_doh(self, monkeypatch, responses, system_dns_ips=None):
        """Wire up fake DoH client and system DNS."""
        client = FakeDoHClient(responses)
        monkeypatch.setattr(tnet.httpx, "AsyncClient", lambda **kw: client)

        if system_dns_ips is not None:
            addrs = [(None, None, None, None, (ip, 443)) for ip in system_dns_ips]
            monkeypatch.setattr(tnet.socket, "getaddrinfo", lambda *a, **kw: addrs)
        else:
            def _fail(*a, **kw):
                raise OSError("dns failed")
            monkeypatch.setattr(tnet.socket, "getaddrinfo", _fail)
        return client

    @pytest.mark.asyncio
    async def test_google_and_cloudflare_ips_collected(self, monkeypatch):
        self._patch_doh(monkeypatch, {
            "https://dns.google": (200, _doh_answer("149.154.167.220")),
            "https://cloudflare-dns.com": (200, _doh_answer("149.154.167.221")),
        }, system_dns_ips=["149.154.166.110"])

        ips = await tnet.discover_fallback_ips()
        assert "149.154.167.220" in ips
        assert "149.154.167.221" in ips

    @pytest.mark.asyncio
    async def test_system_dns_ip_kept_when_doh_confirms(self, monkeypatch):
        """DoH-confirmed IPs are kept even when they match system DNS (#14520).

        The system-DNS IP is often the most reliable path; including it as a
        fallback lets the IP-rewrite retry recover from transient primary-path
        failures instead of jumping straight to the hardcoded seed list.
        """
        self._patch_doh(monkeypatch, {
            "https://dns.google": (200, _doh_answer("149.154.166.110", "149.154.167.220")),
            "https://cloudflare-dns.com": (200, _doh_answer("149.154.166.110")),
        }, system_dns_ips=["149.154.166.110"])

        ips = await tnet.discover_fallback_ips()
        assert ips == ["149.154.166.110", "149.154.167.220"]

    @pytest.mark.asyncio
    async def test_doh_results_deduplicated(self, monkeypatch):
        self._patch_doh(monkeypatch, {
            "https://dns.google": (200, _doh_answer("149.154.167.220")),
            "https://cloudflare-dns.com": (200, _doh_answer("149.154.167.220")),
        }, system_dns_ips=["149.154.166.110"])

        ips = await tnet.discover_fallback_ips()
        assert ips == ["149.154.167.220", "149.154.166.110"]

    @pytest.mark.asyncio
    async def test_all_doh_ips_same_as_system_dns_kept(self, monkeypatch):
        """DoH agrees with system DNS — that IP stays first (#14520); the seeds
        follow it so a dead lone edge cannot strand the fallback path."""
        self._patch_doh(monkeypatch, {
            "https://dns.google": (200, _doh_answer("149.154.166.110")),
            "https://cloudflare-dns.com": (200, _doh_answer("149.154.166.110")),
        }, system_dns_ips=["149.154.166.110"])

        ips = await tnet.discover_fallback_ips()
        assert ips == ["149.154.166.110", "149.154.167.220"]

    @pytest.mark.asyncio
    async def test_hung_system_dns_does_not_gate_doh_results(self, monkeypatch):
        """#63309: socket.getaddrinfo has no timeout of its own — a wedged OS
        resolver must not stall discovery. DoH answers must come back promptly
        even while the system-DNS worker thread is still hanging."""
        import time as _time

        self._patch_doh(monkeypatch, {
            "https://dns.google": (200, _doh_answer("149.154.167.220")),
            "https://cloudflare-dns.com": (200, _doh_answer()),
        }, system_dns_ips=["149.154.166.110"])
        monkeypatch.setattr(tnet, "_DOH_TIMEOUT", 0.2)

        def _hung_getaddrinfo(*a, **kw):
            _time.sleep(0.2)  # far beyond the discovery bound
            raise OSError("resolver wedged")

        monkeypatch.setattr(tnet.socket, "getaddrinfo", _hung_getaddrinfo)

        start = _time.monotonic()
        ips = await tnet.discover_fallback_ips()
        elapsed = _time.monotonic() - start

        assert ips == ["149.154.167.220", "149.154.166.110"]
        assert elapsed < 1.4, f"discovery gated on hung system DNS ({elapsed:.2f}s)"

    def _patch_providers(self, monkeypatch, by_url, *, timeout):
        """Patch _query_doh_provider with per-URL coroutines (deterministic mocks, no real I/O)."""
        self._patch_doh(monkeypatch, {}, system_dns_ips=["149.154.166.110"])
        monkeypatch.setattr(tnet, "_DOH_TIMEOUT", timeout)

        async def _query(_client, provider):
            return await by_url[provider["url"]]()

        monkeypatch.setattr(tnet, "_query_doh_provider", _query)

    @staticmethod
    def _assert_no_pending_tasks():
        current = asyncio.current_task()
        pending = [t for t in asyncio.all_tasks() if t is not current and not t.done()]
        assert pending == [], f"unfinished tasks left behind: {pending}"

    @pytest.mark.asyncio
    async def test_fast_valid_reply_does_not_wait_for_slow_provider(self, monkeypatch):
        """First usable A records win: a provider gated forever must be
        cancelled after the short aggregation grace, not hold discovery
        until the shared budget expires."""
        gate = asyncio.Event()
        state = {"slow_cancelled": False}

        async def fast():
            return ["149.154.167.220"]

        async def slow():
            try:
                await gate.wait()
            except asyncio.CancelledError:
                state["slow_cancelled"] = True
                raise
            return ["149.154.167.221"]

        google, cloudflare = (p["url"] for p in tnet._DOH_PROVIDERS)
        self._patch_providers(monkeypatch, {google: fast, cloudflare: slow}, timeout=30.0)

        start = asyncio.get_running_loop().time()
        ips = await asyncio.wait_for(tnet.discover_fallback_ips(), timeout=2.0)
        elapsed = asyncio.get_running_loop().time() - start

        assert ips == ["149.154.167.220", "149.154.166.110"]
        assert elapsed < 1.0, f"fast valid reply gated on slow provider ({elapsed:.2f}s)"
        assert state["slow_cancelled"]
        self._assert_no_pending_tasks()

    @pytest.mark.asyncio
    async def test_fast_empty_reply_does_not_win_over_later_valid(self, monkeypatch):
        """An empty answer is not usable: discovery keeps waiting for the
        other provider's later valid reply."""
        first_replied = asyncio.Event()

        async def empty():
            first_replied.set()
            return []

        async def later():
            await first_replied.wait()
            for _ in range(10):  # let discovery consume the first reply before answering
                await asyncio.sleep(0)
            return ["149.154.167.221"]

        google, cloudflare = (p["url"] for p in tnet._DOH_PROVIDERS)
        self._patch_providers(monkeypatch, {google: empty, cloudflare: later}, timeout=2.0)
        # No grace: a first reply wrongly counted as usable cancels `later` at once.
        monkeypatch.setattr(tnet, "_DOH_AGGREGATION_GRACE_S", 0.0)

        ips = await asyncio.wait_for(tnet.discover_fallback_ips(), timeout=1.0)
        assert ips == ["149.154.167.221", "149.154.166.110", "149.154.167.220"]
        self._assert_no_pending_tasks()

    @pytest.mark.asyncio
    async def test_fast_error_does_not_win_over_later_valid(self, monkeypatch):
        """A raising provider counts as no answer, not as the answer."""
        first_replied = asyncio.Event()

        async def boom():
            first_replied.set()
            raise RuntimeError("provider exploded")

        async def later():
            await first_replied.wait()
            for _ in range(10):  # let discovery consume the first reply before answering
                await asyncio.sleep(0)
            return ["149.154.167.221"]

        google, cloudflare = (p["url"] for p in tnet._DOH_PROVIDERS)
        self._patch_providers(monkeypatch, {google: boom, cloudflare: later}, timeout=2.0)
        # No grace: a first reply wrongly counted as usable cancels `later` at once.
        monkeypatch.setattr(tnet, "_DOH_AGGREGATION_GRACE_S", 0.0)

        ips = await asyncio.wait_for(tnet.discover_fallback_ips(), timeout=1.0)
        assert ips == ["149.154.167.221", "149.154.166.110", "149.154.167.220"]
        self._assert_no_pending_tasks()

    @pytest.mark.asyncio
    async def test_invalid_only_reply_does_not_shortcut_the_deadline(self, monkeypatch):
        """Records that IPv4 filtering rejects are not usable, so the slow
        provider still gets the full budget before seed fallback."""
        gate = asyncio.Event()
        state = {"slow_cancelled": False}

        async def invalid():
            return ["999.0.0.1", "2001:db8::1", "10.0.0.1"]

        async def slow():
            try:
                await gate.wait()
            except asyncio.CancelledError:
                state["slow_cancelled"] = True
                raise
            return ["149.154.167.221"]

        google, cloudflare = (p["url"] for p in tnet._DOH_PROVIDERS)
        self._patch_providers(monkeypatch, {google: invalid, cloudflare: slow}, timeout=0.6)

        start = asyncio.get_running_loop().time()
        ips = await asyncio.wait_for(tnet.discover_fallback_ips(), timeout=2.0)
        elapsed = asyncio.get_running_loop().time() - start

        assert ips == tnet.SEED_FALLBACK_IPS
        assert 0.5 <= elapsed < 1.5, f"unexpected discovery duration ({elapsed:.2f}s)"
        assert state["slow_cancelled"]
        self._assert_no_pending_tasks()

    @pytest.mark.asyncio
    async def test_no_reply_within_budget_falls_back_to_seeds_and_cleans_up(self, monkeypatch):
        """Both providers gated forever: the overall deadline still applies,
        seeds are returned, and provider tasks are cancelled, not leaked."""
        gate = asyncio.Event()
        cancelled = []

        def make_slow(name):
            async def slow():
                try:
                    await gate.wait()
                except asyncio.CancelledError:
                    cancelled.append(name)
                    raise
                return []
            return slow

        google, cloudflare = (p["url"] for p in tnet._DOH_PROVIDERS)
        self._patch_providers(
            monkeypatch, {google: make_slow("google"), cloudflare: make_slow("cloudflare")}, timeout=0.3)

        start = asyncio.get_running_loop().time()
        ips = await asyncio.wait_for(tnet.discover_fallback_ips(), timeout=2.0)
        elapsed = asyncio.get_running_loop().time() - start

        assert ips == tnet.SEED_FALLBACK_IPS
        assert elapsed < 1.0, f"deadline not enforced ({elapsed:.2f}s)"
        assert sorted(cancelled) == ["cloudflare", "google"]
        self._assert_no_pending_tasks()



# ═══════════════════════════════════════════════════════════════════════════
# A path that dies after the request was written is retired, never resent (#156504)
# ═══════════════════════════════════════════════════════════════════════════

class _StalledBody(httpx.AsyncByteStream):
    async def __aiter__(self):
        raise httpx.ReadTimeout("stale connection after headers")
        yield b""  # keep this an async iterator

    async def aclose(self):
        pass


def _pool_factory(first_fallback):
    """Pools in creation order: [0] primary, [1] first fallback (``first_fallback`` decides how it
    fails), then fresh healthy ones."""
    pools = []

    class Pool(httpx.AsyncBaseTransport):
        def __init__(self, index):
            self.index, self.closed, self.calls = index, False, 0

        async def handle_async_request(self, request):
            self.calls += 1
            if self.index == 1:
                return first_fallback(request)
            return httpx.Response(200, request=request, content=b'{"ok":true}')

        async def aclose(self):
            self.closed = True

    def factory(**_kwargs):
        pools.append(Pool(len(pools)))
        return pools[-1]

    return factory, pools


class TestPostSendFailureRetiresPath:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("fail", ["before_headers", "in_body"])
    async def test_dead_socket_is_retired_not_resent_and_the_retry_gets_a_fresh_pool(self, monkeypatch, fail):
        def first_fallback(request):
            if fail == "before_headers":
                raise httpx.ReadTimeout("half-closed keep-alive socket")
            return httpx.Response(200, request=request, stream=_StalledBody())

        factory, pools = _pool_factory(first_fallback)
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", factory)
        transport = tnet.TelegramFallbackTransport(["149.154.166.110", "149.154.167.220"], proxy=None)
        request = _telegram_request("/botTOKEN/sendMessage")

        first = None
        with pytest.raises(httpx.ReadTimeout):
            first = await transport.handle_async_request(request)
            await first.aread()
        if first is not None:
            await first.aclose()  # the caller closing the response returns the generation's lease
        for _ in range(3):
            await asyncio.sleep(0)  # the retired generation closes on a spawned task
        # Never resent on another path: Telegram may already have the message.
        assert [p.calls for p in pools] == [0, 1]
        assert pools[1].closed and transport._sticky_ip is tnet._UNSET

        retried = await transport.handle_async_request(request)
        assert await retried.aread() == b'{"ok":true}'
        assert pools[1].calls == 1 and pools[2].calls == 1
        await transport.aclose()

    @pytest.mark.asyncio
    async def test_pool_timeout_never_sent_so_the_walk_moves_on(self, monkeypatch):
        def first_fallback(request):
            raise httpx.PoolTimeout("connection pool is full")

        factory, pools = _pool_factory(first_fallback)
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", factory)
        transport = tnet.TelegramFallbackTransport(["149.154.166.110", "149.154.167.220"], proxy=None)

        resp = await transport.handle_async_request(_telegram_request())

        assert resp.status_code == 200
        assert pools[1].closed and transport._sticky_ip == "149.154.167.220"
        await transport.aclose()

    @pytest.mark.asyncio
    async def test_late_body_failure_keeps_the_pin_a_replacement_pool_earned(self, monkeypatch):
        factory, pools = _pool_factory(lambda request: httpx.Response(200, request=request, stream=_StalledBody()))
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", factory)
        transport = tnet.TelegramFallbackTransport(["149.154.166.110", "149.154.167.220"], proxy=None)
        stalled = await transport.handle_async_request(_telegram_request())
        failed_generation = transport._fallbacks["149.154.166.110"]
        # The path's generation is replaced and the replacement succeeds before the old body fails.
        await transport._reset_fallback("149.154.166.110", failed_generation)
        assert (await transport.handle_async_request(_telegram_request())).status_code == 200

        with pytest.raises(httpx.ReadTimeout):
            await stalled.aread()

        assert transport._sticky_ip == "149.154.166.110"
        assert transport._fallbacks["149.154.166.110"] is not failed_generation and not pools[2].closed
        await transport.aclose()

    @pytest.mark.asyncio
    async def test_write_error_retires_pool_without_replaying_media(self, monkeypatch):
        """A broken media upload must use a fresh pool on the caller's next attempt."""
        def failed_write(_request):
            raise httpx.WriteError("stale keep-alive socket while writing")

        factory, pools = _pool_factory(failed_write)
        monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", factory)
        transport = tnet.TelegramFallbackTransport(
            ["149.154.166.110"], proxy=None, connect_budget=tnet._WALK_CONNECT_BUDGET_S,
        )
        request = httpx.Request(
            "POST", "https://api.telegram.org/botTOKEN/sendVoice", content=b"audio",
        )

        with pytest.raises(httpx.WriteError):
            await transport.handle_async_request(request)

        # Do not resend this ambiguous POST inside the transport.
        assert [p.calls for p in pools] == [0, 1]
        assert pools[1].closed

        # The caller's separate retry gets a new generation, not the dead socket.
        retried = await transport.handle_async_request(request)
        assert await retried.aread() == b'{"ok":true}'
        await retried.aclose()
        assert [p.calls for p in pools] == [0, 1, 1]
        await transport.aclose()
