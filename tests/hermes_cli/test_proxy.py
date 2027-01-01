"""Tests for the `hermes proxy` subcommand and its upstream adapters."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli.proxy.adapters import ADAPTERS, get_adapter
from hermes_cli.proxy.adapters.base import UpstreamAdapter, UpstreamCredential
from hermes_cli.proxy.adapters.nous_portal import NousPortalAdapter
from hermes_cli.proxy.adapters.xai import XAIGrokAdapter


# ---------------------------------------------------------------------------
# Adapter registry
# ---------------------------------------------------------------------------


def test_registry_lists_opencode_go_with_aliases():
    from hermes_cli.proxy.adapters.opencode_go import OpenCodeGoAdapter

    assert ADAPTERS["opencode-go"] is OpenCodeGoAdapter
    assert isinstance(get_adapter("opencode-go"), OpenCodeGoAdapter)
    # Provider alias from hermes_cli.providers.ALIASES.
    assert isinstance(get_adapter("go"), OpenCodeGoAdapter)


def test_opencode_go_adapter_not_authenticated_without_key(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_GO_BASE_URL", raising=False)
    adapter = get_adapter("opencode-go")
    assert not adapter.is_authenticated()
    with pytest.raises(RuntimeError, match="OPENCODE_GO_API_KEY"):
        adapter.get_credential()


def test_opencode_go_adapter_resolves_env_key_and_base_url(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "go-test-key")
    monkeypatch.setenv("OPENCODE_GO_BASE_URL", "https://relay.example/v1/")
    adapter = get_adapter("opencode-go")
    assert adapter.is_authenticated()
    cred = adapter.get_credential()
    assert cred.bearer == "go-test-key"
    assert cred.base_url == "https://relay.example/v1"
    assert cred.token_type == "Bearer"
    headers = dict(cred.extra_headers)
    assert headers["x-opencode-session"].startswith("oneshot-")
    assert headers["x-api-key"] == "go-test-key"
    # A fresh ephemeral id per credential resolution (each request).
    assert dict(adapter.get_credential().extra_headers)["x-opencode-session"] != headers["x-opencode-session"]


def test_opencode_go_adapter_forwards_every_relay_surface():
    paths = get_adapter("opencode-go").allowed_paths
    assert {"/chat/completions", "/messages", "/responses", "/models"} <= paths


def test_provider_env_file_applies_to_the_proxy_process(tmp_path, monkeypatch):
    """``<HERMES_HOME>/proxy-<provider>.env`` is applied to this proxy process only; variables
    already in the process environment win, and Hermes's own .env tokenizer reads the file the
    same way on every OS (BOM, CRLF, comments and quotes included)."""
    from hermes_cli.proxy.cli import load_provider_env, provider_env_path

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "proxy-fake.env").write_bytes(
        b"\xef\xbb\xbf# provider-scoped settings\r\n"
        b"export HERMES_PROXY_ALLOWED_ORIGINS=null,file://\r\n"
        b'FAKE_PROVIDER_FLAG="from-file"\r\n'
    )
    monkeypatch.setenv("FAKE_PROVIDER_FLAG", "from-env")
    monkeypatch.delenv("HERMES_PROXY_ALLOWED_ORIGINS", raising=False)
    try:
        applied = load_provider_env("fake")
        assert provider_env_path("fake") == tmp_path / "proxy-fake.env"
        assert applied == {"HERMES_PROXY_ALLOWED_ORIGINS": "null,file://"}
        assert os.environ["HERMES_PROXY_ALLOWED_ORIGINS"] == "null,file://"
        assert os.environ["FAKE_PROVIDER_FLAG"] == "from-env"
        assert load_provider_env("missing-provider") == {}
    finally:
        os.environ.pop("HERMES_PROXY_ALLOWED_ORIGINS", None)


# ---------------------------------------------------------------------------
# NousPortalAdapter
# ---------------------------------------------------------------------------


def _write_auth_store(hermes_home: Path, nous_state: dict[str, Any]) -> Path:
    """Write an auth.json with the given nous state into a hermetic HERMES_HOME."""
    auth_path = hermes_home / "auth.json"
    auth_path.write_text(json.dumps({
        "version": 1,
        "providers": {"nous": nous_state},
    }))
    return auth_path


def test_nous_adapter_never_waits_on_a_free_tier_challenge_under_its_lock(tmp_path, monkeypatch):
    """Every proxied request queues on the adapter lock, so the credential read inside it is a
    background caller: a browser challenge is announced and raised, never waited on."""
    from hermes_cli import anon_challenge
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_auth_store(tmp_path, {"access_token": "a", "refresh_token": "r"})
    seen = []

    def resolve(**_kwargs):
        seen.append(anon_challenge._background.get())
        return {"api_key": "k", "expires_at": "2099-01-01T00:00:00Z",
                "base_url": "https://inference-api.nousresearch.com/v1"}

    with patch("hermes_cli.proxy.adapters.nous_portal.resolve_nous_runtime_credentials", side_effect=resolve):
        NousPortalAdapter().get_credential()
    assert seen == [True]


def test_nous_adapter_concurrent_refresh_serialized(tmp_path, monkeypatch):
    """Two parallel get_credential() calls must serialize through the lock."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_auth_store(tmp_path, {
        "access_token": "a", "refresh_token": "r",
    })

    call_log: list = []
    in_flight = threading.Event()
    overlap_detected = threading.Event()
    counter = [0]
    counter_lock = threading.Lock()

    def serializing_refresh(**kwargs):
        # If another thread is already inside refresh, the lock is broken.
        if in_flight.is_set():
            overlap_detected.set()
        in_flight.set()
        try:
            call_log.append(threading.current_thread().ident)
            # Simulate refresh latency so any race window is exposed.
            import time
            time.sleep(0.05)
            with counter_lock:
                counter[0] += 1
                idx = counter[0]
            return {
                "api_key": f"key-{idx}",
                "expires_at": "2099-01-01T00:00:00Z",
                "base_url": "https://inference-api.nousresearch.com/v1",
            }
        finally:
            in_flight.clear()

    adapter = NousPortalAdapter()
    results: list = []
    errors: list = []

    def worker():
        try:
            results.append(adapter.get_credential().bearer)
        except Exception as exc:  # pragma: no cover - shouldn't happen
            errors.append(exc)

    with patch(
        "hermes_cli.proxy.adapters.nous_portal.resolve_nous_runtime_credentials",
        side_effect=serializing_refresh,
    ):
        threads = [threading.Thread(target=worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert not errors, f"workers errored: {errors}"
    assert len(results) == 3
    assert len(call_log) == 3
    assert not overlap_detected.is_set(), "refresh calls overlapped — lock is broken"
    assert all(r.startswith("key-") for r in results)


# ---------------------------------------------------------------------------
# XAIGrokAdapter
# ---------------------------------------------------------------------------


def _write_xai_pool_entry(
    hermes_home: Path,
    *,
    access_token: str = "xai-access-token",
    refresh_token: str = "xai-refresh-token",
    base_url: str = "https://api.x.ai/v1",
    source: str = "manual:xai_pkce",
) -> Path:
    """Write an xai-oauth pool entry into a hermetic HERMES_HOME."""
    auth_path = hermes_home / "auth.json"
    auth_path.write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {
            "xai-oauth": [
                {
                    "id": "xai123",
                    "label": "xai-test",
                    "auth_type": "oauth",
                    "priority": 0,
                    "source": source,
                    "access_token": access_token,
                    "refresh_token": refresh_token,
                    "base_url": base_url,
                }
            ]
        },
    }))
    return auth_path


def test_xai_adapter_not_authenticated_when_no_pool_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {},
    }))
    assert not XAIGrokAdapter().is_authenticated()


def test_xai_adapter_retry_rotates_pool_entry_on_429(tmp_path, monkeypatch):
    """429 from xAI must rotate to the next pool entry, not attempt refresh.

    Pre-fix (#28932) ``get_retry_credential`` only fired on 401, so a 429
    rate-limit response flowed back to the client unchanged AND the
    rate-limited bearer stayed active for the next request — defeating
    the whole point of pool rotation.

    Post-fix: 429 lands on ``mark_exhausted_and_rotate`` (no refresh —
    that's irrelevant for rate limits), stamps the 1-hour cooldown
    via ``EXHAUSTED_TTL_429_SECONDS`` on the offending key, and
    returns the next available credential.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    # Two pool entries so rotation has somewhere to go.
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {
            "xai-oauth": [
                {
                    "id": "xai-first",
                    "label": "xai-first",
                    "auth_type": "oauth",
                    "priority": 0,
                    "source": "manual:xai_pkce",
                    "access_token": "first-access-token",
                    "refresh_token": "first-refresh-token",
                    "base_url": "https://api.x.ai/v1",
                },
                {
                    "id": "xai-second",
                    "label": "xai-second",
                    "auth_type": "oauth",
                    "priority": 1,
                    "source": "manual:xai_pkce",
                    "access_token": "second-access-token",
                    "refresh_token": "second-refresh-token",
                    "base_url": "https://api.x.ai/v1",
                },
            ]
        },
    }))

    # Refresh must NOT be called on the 429 path — guard against
    # the fix accidentally trying to refresh-on-rate-limit.
    def _refresh_must_not_run(*args, **kwargs):
        raise AssertionError("refresh_xai_oauth_pure must not run on 429")

    monkeypatch.setattr("hermes_cli.auth.refresh_xai_oauth_pure", _refresh_must_not_run)

    adapter = XAIGrokAdapter()
    failed = adapter.get_credential()
    assert failed.bearer == "first-access-token", "starting bearer should be the first entry"

    retry = adapter.get_retry_credential(
        failed_credential=failed,
        status_code=429,
    )

    assert retry is not None, "429 must rotate to next pool entry"
    assert retry.bearer == "second-access-token", (
        f"expected rotation to second entry, got {retry.bearer!r}"
    )


# ---------------------------------------------------------------------------
# Server: path filtering + forwarding
#
# We run the proxy AND a fake upstream as real aiohttp servers on ephemeral
# ports. Avoids pytest-aiohttp's fixtures (extra dependency for one test file).
# ---------------------------------------------------------------------------

aiohttp = pytest.importorskip("aiohttp")
from aiohttp import web

from hermes_cli.proxy.server import create_app, parse_allowed_origins

# Every /v1 caller presents the proxy's own token; the upstream sees only the adapter's.
PROXY_TOKEN = "proxy-caller-token"
PROXY_AUTH = {"Authorization": f"Bearer {PROXY_TOKEN}"}


class FakeAdapter(UpstreamAdapter):
    """A test adapter that returns a fixed credential without touching disk."""

    def __init__(self, base_url: str, bearer: str = "test-bearer",
                 allowed=None, raise_on_credential=False,
                 retry_bearer: str | None = None):
        self._base_url = base_url
        self._bearer = bearer
        self._allowed = frozenset(allowed or ["/chat/completions"])
        self._raise = raise_on_credential
        self._retry_bearer = retry_bearer
        self.calls = 0
        self.retry_calls = 0

    @property
    def name(self): return "fake"

    @property
    def display_name(self): return "Fake Provider"

    @property
    def allowed_paths(self): return self._allowed

    def is_authenticated(self): return True

    def get_credential(self):
        self.calls += 1
        if self._raise:
            raise RuntimeError("simulated auth failure")
        return UpstreamCredential(
            bearer=self._bearer, base_url=self._base_url,
            expires_at="2099-01-01T00:00:00Z",
        )

    def get_retry_credential(self, *, failed_credential, status_code):
        _ = failed_credential
        self.retry_calls += 1
        if status_code != 401 or not self._retry_bearer:
            return None
        return UpstreamCredential(
            bearer=self._retry_bearer,
            base_url=self._base_url,
            expires_at="2099-01-01T00:00:00Z",
        )


async def _start_runner(app: web.Application):
    """Spin up an aiohttp app on an ephemeral localhost port. Returns (runner, base_url)."""
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host="127.0.0.1", port=0)
    await site.start()
    sockets = list(site._server.sockets)  # type: ignore[union-attr]
    port = sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def _build_fake_upstream(captured: dict[str, Any]) -> web.Application:
    async def echo(request):
        body = await request.read()
        captured["requests"].append({
            "method": request.method,
            "path": request.path,
            "auth": request.headers.get("Authorization"),
            "body": body.decode("utf-8") if body else "",
        })
        return web.json_response({"echoed": True, "path": request.path})

    async def sse(request):
        resp = web.StreamResponse(
            status=200, headers={"Content-Type": "text/event-stream"},
        )
        await resp.prepare(request)
        for chunk in [b"data: hello\n\n", b"data: world\n\n", b"data: [DONE]\n\n"]:
            await resp.write(chunk)
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_route("*", "/v1/chat/completions", echo)
    app.router.add_route("*", "/v1/embeddings", echo)
    app.router.add_route("*", "/v1/sse", sse)
    return app


def _build_retrying_fake_upstream(captured: dict[str, Any]) -> web.Application:
    async def maybe_unauthorized(request):
        body = await request.read()
        auth = request.headers.get("Authorization")
        captured["requests"].append({
            "method": request.method,
            "path": request.path,
            "auth": auth,
            "body": body.decode("utf-8") if body else "",
        })
        if auth == "Bearer jwt-bearer":
            return web.json_response({"error": "bad token"}, status=401)
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_route("*", "/v1/chat/completions", maybe_unauthorized)
    return app






def test_alternate_key_headers_never_reach_the_upstream_including_on_retry():
    """A client that also sends its key as x-api-key / api-key / x-goog-api-key must not have
    that copy forwarded, on the first attempt or the refreshed-credential retry."""
    async def run():
        seen: list[dict[str, str]] = []

        async def upstream(request):
            seen.append({k.lower(): v for k, v in request.headers.items()})
            status = 401 if request.headers.get("Authorization") == "Bearer stale" else 200
            return web.json_response({}, status=status)

        upstream_app = web.Application()
        upstream_app.router.add_route("*", "/v1/chat/completions", upstream)
        upstream_runner, upstream_base = await _start_runner(upstream_app)
        adapter = FakeAdapter(f"{upstream_base}/v1", bearer="stale", retry_bearer="fresh")
        proxy_runner, proxy_base = await _start_runner(create_app(adapter, proxy_token=PROXY_TOKEN))
        alternates = {"x-api-key": PROXY_TOKEN, "api-key": PROXY_TOKEN, "x-goog-api-key": PROXY_TOKEN}
        try:
            async with aiohttp.ClientSession(headers=PROXY_AUTH) as session:
                async with session.post(f"{proxy_base}/v1/chat/completions", json={}, headers=alternates) as resp:
                    assert resp.status == 200
        finally:
            await proxy_runner.cleanup()
            await upstream_runner.cleanup()
        assert [h["authorization"] for h in seen] == ["Bearer stale", "Bearer fresh"]
        for headers in seen:
            assert not set(alternates) & set(headers)
            assert PROXY_TOKEN not in headers.values()

    asyncio.run(run())


@pytest.mark.parametrize("header", ["x-api-token", "X-Auth-Token", "x-access-token", "apikey", "Cookie"])
def test_client_token_headers_and_cookies_stay_at_the_proxy(header):
    """Token headers and cookies meant for a local service never reach the upstream, and an upstream
    cookie never reaches the client's 127.0.0.1 jar; ordinary headers still pass both ways."""
    async def run():
        seen: list[dict[str, str]] = []

        async def upstream(request):
            seen.append({k.lower(): v for k, v in request.headers.items()})
            return web.json_response({}, headers={"Set-Cookie": "up=1", "X-Request-Id": "r-1"})

        upstream_app = web.Application()
        upstream_app.router.add_route("*", "/v1/chat/completions", upstream)
        upstream_runner, upstream_base = await _start_runner(upstream_app)
        proxy_runner, proxy_base = await _start_runner(
            create_app(FakeAdapter(f"{upstream_base}/v1"), proxy_token=PROXY_TOKEN))
        try:
            async with aiohttp.ClientSession(headers=PROXY_AUTH) as session:
                async with session.post(f"{proxy_base}/v1/chat/completions", json={},
                                        headers={header: "session=local-only", "X-Trace": "t-1"}) as resp:
                    assert resp.status == 200
                    assert "Set-Cookie" not in resp.headers
                    assert resp.headers["X-Request-Id"] == "r-1"
        finally:
            await proxy_runner.cleanup()
            await upstream_runner.cleanup()
        assert len(seen) == 1
        assert header.lower() not in seen[0]
        assert "session=local-only" not in seen[0].values()
        assert seen[0]["x-trace"] == "t-1"

    asyncio.run(run())


@pytest.mark.parametrize("bound,headers,allowed", [
    ("127.0.0.1", {}, True),                                              # plain local client
    ("127.0.0.1", {"Origin": "http://{authority}"}, True),                # the proxy's own origin
    ("127.0.0.1", {"Host": "localhost:{port}"}, True),                    # loopback alias
    ("127.0.0.1", {"Host": "localhost.:{port}"}, True),                   # same alias, absolute form
    ("127.0.0.1", {"Host": "rebound.example:{port}"}, False),             # foreign Host
    ("127.0.0.1", {"Origin": "https://site.example"}, False),             # cross-site browser request
    ("127.0.0.1", {"Origin": "null"}, False),                             # opaque browser origin
    ("127.0.0.1", {"Host": "localhost:80", "Origin": "http://localhost"}, True),  # Origin omits :80
    ("127.0.0.1", {"Sec-Fetch-Site": "cross-site"}, False),               # cross-site GET, no Origin
    ("127.0.0.1", {"Host": "user@localhost:{port}"}, False),              # userinfo smuggled into Host
    ("127.0.0.1", {"Origin": "http://{authority}/path"}, False),          # an Origin never has a path
    ("192.0.2.10", {"Host": "192.0.2.10:{port}",                          # specific-IP bind: its own
                    "Origin": "http://192.0.2.10:{port}"}, True),           # address and origin...
    ("192.0.2.10", {"Host": "192.0.2.11:{port}"}, False),                 # ...but not a neighbour's
    ("0.0.0.0", {"Host": "lan-name.example:{port}"}, True),               # LAN API client, no Origin
    ("0.0.0.0", {"Host": "rebound.example:{port}",                        # DNS-rebound page: its
                 "Origin": "http://rebound.example:{port}"}, False),      # Origin equals its Host
    ("0.0.0.0", {"Host": "rebound.example:{port}",                        # ...and its same-origin
                 "Sec-Fetch-Site": "same-origin"}, False),                # GET carries no Origin
    ("::", {"Host": "rebound.example:{port}",
            "Origin": "http://rebound.example:{port}"}, False),
])
def test_loopback_proxy_serves_only_local_non_browser_requests(bound, headers, allowed):
    """The proxy forwards with the operator's credential only for requests whose Host names its
    listener (any name on a wildcard LAN bind) and that carry no browser Origin it cannot vouch for;
    refused ones never go upstream. A wildcard bind has no single origin of its own, and a
    DNS-rebound page's Origin always equals its Host, so no Origin is trusted there."""
    async def run():
        captured: dict[str, Any] = {"requests": []}
        upstream_runner, upstream_base = await _start_runner(_build_fake_upstream(captured))
        proxy_runner, proxy_base = await _start_runner(create_app(FakeAdapter(f"{upstream_base}/v1"), bound_host=bound, proxy_token=PROXY_TOKEN))
        authority = proxy_base.removeprefix("http://")
        sent = {k: v.format(authority=authority, port=authority.rsplit(":", 1)[1]) for k, v in headers.items()}
        try:
            async with aiohttp.ClientSession(headers=PROXY_AUTH) as session:
                async with session.post(f"{proxy_base}/v1/chat/completions", json={}, headers=sent) as resp:
                    await resp.read()
                    status = resp.status
        finally:
            await proxy_runner.cleanup()
            await upstream_runner.cleanup()
        assert status == (200 if allowed else 403)
        assert len(captured["requests"]) == int(allowed)

    asyncio.run(run())


def test_desktop_origin_allowlist_permits_electron_clients_only_when_configured():
    """Electron desktop apps (Chatbox) fetch via net.fetch with an opaque ``Origin: null`` or a
    non-HTTP scheme origin plus cross-site fetch metadata. The opt-in allowlist lets those
    through while web origins stay refused."""
    async def run():
        captured: dict[str, Any] = {"requests": []}
        upstream_runner, upstream_base = await _start_runner(_build_fake_upstream(captured))
        proxy_runner, proxy_base = await _start_runner(
            create_app(FakeAdapter(f"{upstream_base}/v1"), proxy_token=PROXY_TOKEN,
                       allowed_origins=parse_allowed_origins("null, file://, app://, cross-site")))
        try:
            async with aiohttp.ClientSession(headers=PROXY_AUTH) as session:
                for origin in ("null", "app://chatbox", "file://"):
                    async with session.post(
                        f"{proxy_base}/v1/chat/completions", json={},
                        headers={"Origin": origin, "Sec-Fetch-Site": "cross-site"},
                    ) as resp:
                        assert resp.status == 200, origin
                # Electron net.fetch without an Origin still carries Sec-Fetch-Site: cross-site.
                async with session.post(
                    f"{proxy_base}/v1/chat/completions", json={},
                    headers={"Sec-Fetch-Site": "cross-site"},
                ) as resp:
                    assert resp.status == 200
                for origin in ("https://site.example", "http://site.example", "custom://x"):
                    async with session.post(
                        f"{proxy_base}/v1/chat/completions", json={}, headers={"Origin": origin},
                    ) as resp:
                        assert resp.status == 403, origin
        finally:
            await proxy_runner.cleanup()
            await upstream_runner.cleanup()
        assert len(captured["requests"]) == 4

    asyncio.run(run())


def test_a_browser_request_without_the_token_is_still_refused_as_a_browser():
    """local_only runs before the token check, so a browser request without the token keeps the
    403 it got before the token existed."""
    async def run():
        proxy_runner, proxy_base = await _start_runner(
            create_app(FakeAdapter("http://127.0.0.1:1/v1"), proxy_token=PROXY_TOKEN))
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{proxy_base}/v1/chat/completions", json={},
                                        headers={"Origin": "https://site.example"}) as resp:
                    return resp.status
        finally:
            await proxy_runner.cleanup()

    assert asyncio.run(run()) == 403


def _build_sse_upstream(
    frames: list[bytes],
    *,
    path: str = "/v1/chat/completions",
) -> web.Application:
    async def sse(request):
        _ = await request.read()
        resp = web.StreamResponse(
            status=200, headers={"Content-Type": "text/event-stream"},
        )
        await resp.prepare(request)
        for chunk in frames:
            await resp.write(chunk)
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_route("*", path, sse)
    return app


def test_proxy_appends_done_when_upstream_omits_sentinel():
    """#90848: complete Portal-shaped SSE without [DONE] gets one appended."""
    async def run():
        frames = [
            b'data: {"choices":[{"delta":{"content":"LONGCAT_OK"}}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
            b'data: {"choices":[],"lastOne":true,"usage":{"prompt_tokens":1}}\n\n',
        ]
        upstream_runner, upstream_base = await _start_runner(
            _build_sse_upstream(frames)
        )
        adapter = FakeAdapter(f"{upstream_base}/v1", bearer="ours")
        proxy_runner, proxy_base = await _start_runner(create_app(adapter, proxy_token=PROXY_TOKEN))
        try:
            async with aiohttp.ClientSession(headers=PROXY_AUTH) as session:
                async with session.post(
                    f"{proxy_base}/v1/chat/completions",
                    json={"stream": True},
                ) as resp:
                    body = await resp.read()
            text = body.decode("utf-8")
            assert 'data: {"choices":[{"delta":{"content":"LONGCAT_OK"}}]}' in text
            assert '"finish_reason":"stop"' in text
            assert '"lastOne":true' in text
            assert text.count("data: [DONE]") == 1
            assert text.rstrip().endswith("data: [DONE]")
        finally:
            await proxy_runner.cleanup()
            await upstream_runner.cleanup()

    asyncio.run(run())


def test_proxy_does_not_duplicate_existing_done():
    async def run():
        frames = [
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        upstream_runner, upstream_base = await _start_runner(
            _build_sse_upstream(frames)
        )
        adapter = FakeAdapter(f"{upstream_base}/v1", bearer="ours")
        proxy_runner, proxy_base = await _start_runner(create_app(adapter, proxy_token=PROXY_TOKEN))
        try:
            async with aiohttp.ClientSession(headers=PROXY_AUTH) as session:
                async with session.post(
                    f"{proxy_base}/v1/chat/completions",
                    json={"stream": True},
                ) as resp:
                    body = await resp.read()
            assert body.decode("utf-8").count("data: [DONE]") == 1
        finally:
            await proxy_runner.cleanup()
            await upstream_runner.cleanup()

    asyncio.run(run())


def test_proxy_does_not_append_done_after_error_event():
    async def run():
        frames = [
            b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
            b'data: {"error":{"message":"boom","type":"api_error"}}\n\n',
        ]
        upstream_runner, upstream_base = await _start_runner(
            _build_sse_upstream(frames)
        )
        adapter = FakeAdapter(f"{upstream_base}/v1", bearer="ours")
        proxy_runner, proxy_base = await _start_runner(create_app(adapter, proxy_token=PROXY_TOKEN))
        try:
            async with aiohttp.ClientSession(headers=PROXY_AUTH) as session:
                async with session.post(
                    f"{proxy_base}/v1/chat/completions",
                    json={"stream": True},
                ) as resp:
                    body = await resp.read()
            assert "data: [DONE]" not in body.decode("utf-8")
        finally:
            await proxy_runner.cleanup()
            await upstream_runner.cleanup()

    asyncio.run(run())


def test_proxy_does_not_append_done_after_malformed_trailing_frame():
    async def run():
        frames = [
            b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
            b'data: {"choices": [MALFORMED]}\n\n',
        ]
        upstream_runner, upstream_base = await _start_runner(
            _build_sse_upstream(frames)
        )
        adapter = FakeAdapter(f"{upstream_base}/v1", bearer="ours")
        proxy_runner, proxy_base = await _start_runner(create_app(adapter, proxy_token=PROXY_TOKEN))
        try:
            async with aiohttp.ClientSession(headers=PROXY_AUTH) as session:
                async with session.post(
                    f"{proxy_base}/v1/chat/completions",
                    json={"stream": True},
                ) as resp:
                    body = await resp.read()
            assert "data: [DONE]" not in body.decode("utf-8")
        finally:
            await proxy_runner.cleanup()
            await upstream_runner.cleanup()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# CLI handlers
# ---------------------------------------------------------------------------






