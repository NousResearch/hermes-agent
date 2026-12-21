"""Real gateway MCP reload, cooldown, disabled-reconcile, and multiplex discovery journeys."""

from __future__ import annotations

import json

import pytest

import gateway.run as gateway_run
import hermes_cli.config as config_mod
import hermes_startup_watchdog
import tools.mcp.manager as mcp_manager
import tools.mcp.models as mcp_models
import tools.mcp.runtime as mcp_runtime
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.manager import (
    discover_mcp_tools,
    mcp_servers_not_connected,
    mcp_servers_ready,
    retry_mcp_connections_now,
)
from tools.mcp.runtime import reconcile_mcp_servers_with_config, wake_disconnected_mcp_servers
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_gateway_reconcile_adds_updates_and_disables_without_respawning_disabled(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv1, RunningFakeHttpMcpServer() as srv2:
        hermes_home.write_config({"mcp_servers": {"s1": {"url": srv1.url, "trust": "full"}}})
        discover_mcp_tools()
        assert "s1" in mcp_servers_ready()
        assert registry.get_entry("mcp__s1__read_item") is not None

        hermes_home.write_config({
            "mcp_servers": {
                "s1": {"url": srv1.url, "trust": "full"},
                "s2": {"url": srv2.url, "trust": "full"},
            }
        })
        res = reconcile_mcp_servers_with_config()
        assert "s2" in res.get("added", []) or "s2" in mcp_servers_ready()
        entry2 = registry.get_entry("mcp__s2__read_item")
        assert entry2 is not None
        assert json.loads(json.loads(entry2.handler({"item_id": "g2"}))["result"])["item_id"] == "g2"

        hermes_home.write_config({
            "mcp_servers": {
                "s1": {"url": srv1.url, "enabled": False, "trust": "full"},
                "s2": {"url": srv2.url, "trust": "full"},
            }
        })
        reconcile_mcp_servers_with_config()
        wake_disconnected_mcp_servers()
        assert "s1" not in mcp_servers_ready()
        assert registry.get_entry("mcp__s1__read_item") is None
        assert "s2" in mcp_servers_ready()


def test_gateway_failed_server_respects_cooldown_until_explicit_retry(hermes_home, fake_clock) -> None:
    from tools.mcp import manager as mcp_manager

    fake_clock.install(mcp_manager)
    hermes_home.write_config({"mcp_servers": {"dead": {"url": "http://127.0.0.1:1/mcp", "connect_timeout": 1}}})
    discover_mcp_tools()
    assert "dead" in mcp_servers_not_connected()

    retry_mcp_connections_now()
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"dead": {"url": srv.url, "trust": "full"}}})
        reconcile_mcp_servers_with_config()
        assert "dead" in mcp_servers_ready()


@pytest.mark.asyncio
async def test_gateway_webhook_mcp_event_route_challenge_dedup_and_control_envelopes(hermes_home) -> None:
    import base64
    import hashlib
    import hmac
    import time
    import uuid

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from gateway.config import PlatformConfig
    from gateway.platforms.webhook import WebhookAdapter
    from tests.gateway.fixtures.webhook_route_authority import mount_authority
    from tests.waiting import async_wait_until

    secret = "whsec_" + base64.b64encode(b"k" * 32).decode()
    wrong_secret = "whsec_" + base64.b64encode(b"x" * 32).decode()
    route = "mcp-ambush-0123456789ab"
    route_doc = {
        route: {
            "secret": secret,
            "prompt": "Event {eventId}: {data.feed_id}",
            "deliver": "log",
            "profile": "default",
            "mcp_event": {"server": "ambush", "name": "feed.emission.created", "arguments": {}},
        }
    }
    (hermes_home.path / "webhook_subscriptions.json").write_text(json.dumps(route_doc), encoding="utf-8")

    def _signed_headers(body: bytes, signing_secret: str = secret) -> dict[str, str]:
        msg_id, ts = f"msg_{uuid.uuid4().hex}", str(int(time.time()))
        key = base64.b64decode(signing_secret.removeprefix("whsec_"))
        sig = hmac.new(key, f"{msg_id}.{ts}.".encode() + body, hashlib.sha256).digest()
        return {
            "webhook-id": msg_id,
            "webhook-timestamp": ts,
            "webhook-signature": "v1," + base64.b64encode(sig).decode(),
            "X-MCP-Subscription-Id": "sub_1",
            "Content-Type": "application/json",
        }

    dispatched: list[object] = []

    async def _record(event) -> None:
        dispatched.append(event)

    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 0}))
    adapter.handle_message = _record  # type: ignore[method-assign]
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)

    async with TestClient(TestServer(app)) as cli:
        challenge_body = json.dumps({"type": "verification", "challenge": "nonce-123"}).encode()
        resp = await cli.post(f"/webhooks/{route}", data=challenge_body, headers=_signed_headers(challenge_body))
        assert resp.status == 200 and await resp.json() == {"challenge": "nonce-123"}
        forged = await cli.post(f"/webhooks/{route}", data=challenge_body, headers=_signed_headers(challenge_body, wrong_secret))
        assert forged.status == 404
        assert dispatched == []

        occ_body = json.dumps({
            "eventId": "e-1",
            "name": "feed.emission.created",
            "timestamp": "2026-10-16T00:00:00Z",
            "data": {"feed_id": "f-1"},
            "cursor": None,
        }).encode()
        first = await cli.post(f"/webhooks/{route}", data=occ_body, headers=_signed_headers(occ_body))
        retry = await cli.post(f"/webhooks/{route}", data=occ_body, headers=_signed_headers(occ_body))
        assert first.status == 202
        assert retry.status == 200 and (await retry.json())["status"] == "duplicate"
        await async_wait_until(lambda: len(dispatched) == 1, timeout=5.0, what="webhook event dispatch")
        assert getattr(dispatched[0], "text", "") == "Event e-1: f-1"

        gap_body = json.dumps({"type": "gap", "cursor": "c-9"}).encode()
        gap_resp = await cli.post(f"/webhooks/{route}", data=gap_body, headers=_signed_headers(gap_body))
        assert gap_resp.status == 200
        assert json.loads((hermes_home.path / "mcp_event_subscriptions.json").read_text(encoding="utf-8"))[route]["cursor"] == "c-9"
        assert len(dispatched) == 1

        term_body = json.dumps({"type": "terminated", "error": {"code": -32024, "message": "Forbidden"}}).encode()
        term_resp = await cli.post(f"/webhooks/{route}", data=term_body, headers=_signed_headers(term_body))
        assert term_resp.status == 200
        assert route not in json.loads((hermes_home.path / "webhook_subscriptions.json").read_text(encoding="utf-8"))
        assert route not in json.loads((hermes_home.path / "mcp_event_subscriptions.json").read_text(encoding="utf-8"))
        assert len(dispatched) == 1


@pytest.mark.asyncio
async def test_gateway_headless_discovery_suppresses_interactive_oauth_even_under_force(
    hermes_home,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    import webbrowser

    from gateway.run import _discover_gateway_mcp_tools
    from tests.tools.mcp.fixtures import RunningFakeOAuthServer
    from tools.mcp.auth import force_interactive_oauth

    browser_opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **kw: browser_opened.append(url) or False)

    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth_srv.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url
        hermes_home.write_config({
            "mcp_servers": {
                "headless_oauth": {"url": mcp_srv.url, "auth": "oauth", "connect_timeout": 5}
            }
        })
        with force_interactive_oauth():
            await _discover_gateway_mcp_tools(types.SimpleNamespace(multiplex_profiles=False))

    assert browser_opened == []
    assert "headless_oauth" not in mcp_servers_ready()


@pytest.mark.asyncio
async def test_multiplex_mcp_discovery_runs_profiles_concurrently_in_isolated_scopes(
    hermes_home,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Served profiles discover in parallel (bounded), each in its own scope context."""
    import contextlib
    import contextvars
    import threading
    import time
    import types

    names = ["default", "argus", "bronze", "titane"]
    probe: contextvars.ContextVar[str] = contextvars.ContextVar("discovery_profile_probe", default="unset")
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}
    seen: list[str] = []
    phases: list[str] = []

    @contextlib.asynccontextmanager
    async def fake_scope(profile_home):
        token = probe.set(profile_home.name)
        try:
            yield
        finally:
            probe.reset(token)

    def fake_discover(*_args, **_kwargs):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            seen.append(probe.get())
        time.sleep(0.3)
        with lock:
            state["active"] -= 1
        return []

    monkeypatch.setattr(gateway_run, "_multiplex_profile_homes",
                        lambda cfg: [(n, hermes_home.path / "profiles" / n) for n in names])
    monkeypatch.setattr(gateway_run, "_async_profile_runtime_scope", fake_scope)
    monkeypatch.setattr(mcp_manager, "discover_mcp_tools", fake_discover)
    monkeypatch.setattr(mcp_runtime, "discovery_pass_lease_seconds", lambda: 60.0)
    monkeypatch.setattr(hermes_startup_watchdog, "report_startup_progress",
                        lambda lease, phase=None: phases.append(phase))
    monkeypatch.setattr(config_mod, "load_config", lambda *a, **k: {})

    started = time.monotonic()
    await gateway_run._discover_gateway_mcp_tools(types.SimpleNamespace(multiplex_profiles=True))
    elapsed = time.monotonic() - started

    assert state["peak"] == 3, "default profile_discovery_concurrency must bound the fan-out"
    assert sorted(seen) == sorted(names), "each profile's pass must run in its own scope context"
    assert sorted(phases) == sorted(f"mcp_discovery:{n}" for n in names)
    assert elapsed < 0.3 * len(names), "profiles must overlap instead of running one after another"


@pytest.mark.asyncio
async def test_multiplex_mcp_discovery_zero_concurrency_and_one_failure_is_contained(
    hermes_home,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``profile_discovery_concurrency: 0`` means all at once; one profile's error must not
    abort or skip the other profiles' discovery."""
    import contextlib
    import contextvars
    import threading
    import time
    import types

    names = ["default", "argus", "bronze", "titane"]
    probe: contextvars.ContextVar[str] = contextvars.ContextVar("discovery_failure_probe", default="unset")
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}
    seen: list[str] = []

    @contextlib.asynccontextmanager
    async def fake_scope(profile_home):
        token = probe.set(profile_home.name)
        try:
            yield
        finally:
            probe.reset(token)

    def fake_discover(*_args, **_kwargs):
        name = probe.get()
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            seen.append(name)
        time.sleep(0.2)
        with lock:
            state["active"] -= 1
        if name == "argus":
            raise RuntimeError("boom")
        return []

    monkeypatch.setattr(gateway_run, "_multiplex_profile_homes",
                        lambda cfg: [(n, hermes_home.path / "profiles" / n) for n in names])
    monkeypatch.setattr(gateway_run, "_async_profile_runtime_scope", fake_scope)
    monkeypatch.setattr(mcp_manager, "discover_mcp_tools", fake_discover)
    monkeypatch.setattr(mcp_runtime, "discovery_pass_lease_seconds", lambda: 60.0)
    monkeypatch.setattr(hermes_startup_watchdog, "report_startup_progress", lambda *a, **k: None)
    monkeypatch.setattr(config_mod, "load_config",
                        lambda *a, **k: {"mcp": {"profile_discovery_concurrency": 0}})

    await gateway_run._discover_gateway_mcp_tools(types.SimpleNamespace(multiplex_profiles=True))

    assert state["peak"] == len(names), "0 = every served profile discovers at once"
    assert sorted(seen) == sorted(names), "the failing profile must not skip the others"


@pytest.mark.parametrize(("raw", "count", "expected"), [
    (None, 6, 3),          # unset -> default
    (0, 6, 6),             # 0 = all served profiles
    (2, 6, 2),             # explicit bound
    ("bad", 6, 3),         # invalid -> default (warns)
    (-1, 6, 3),            # negative -> default (warns)
])
def test_multiplex_discovery_concurrency_config(hermes_home, monkeypatch: pytest.MonkeyPatch,
                                                raw: object, count: int, expected: int) -> None:
    config = {} if raw is None else {"mcp": {"profile_discovery_concurrency": raw}}
    monkeypatch.setattr(config_mod, "load_config", lambda *a, **k: config)
    assert gateway_run._multiplex_discovery_concurrency(count) == expected


@pytest.mark.asyncio
async def test_gateway_startup_discovery_applies_and_resets_connect_timeout_cap(
    hermes_home,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup discovery sees mcp.startup_connect_timeout; normal connects keep their own
    connect_timeout once discovery has returned (the cap is a startup-only contextvar)."""
    import contextlib
    import types

    seen_caps: list[float] = []

    @contextlib.asynccontextmanager
    async def fake_scope(_profile_home):
        yield

    def fake_discover(*_args, **_kwargs):
        seen_caps.append(mcp_models.connect_timeout_for({"connect_timeout": 60}))
        return []

    monkeypatch.setattr(config_mod, "load_config",
                        lambda *a, **k: {"mcp": {"startup_connect_timeout": 4}})
    monkeypatch.setattr(gateway_run, "_multiplex_profile_homes",
                        lambda cfg: [("default", hermes_home.path)])
    monkeypatch.setattr(gateway_run, "_async_profile_runtime_scope", fake_scope)
    monkeypatch.setattr(mcp_manager, "discover_mcp_tools", fake_discover)
    monkeypatch.setattr(mcp_runtime, "discovery_pass_lease_seconds", lambda: 60.0)
    monkeypatch.setattr(hermes_startup_watchdog, "report_startup_progress", lambda *a, **k: None)

    await gateway_run._discover_gateway_mcp_tools(types.SimpleNamespace(multiplex_profiles=True))

    assert seen_caps == [4.0]
    assert mcp_models.connect_timeout_for({"connect_timeout": 60}) == 60.0


@pytest.mark.parametrize(("raw", "expected"), [
    (None, 10.0),    # unset -> default cap
    (4, 4.0),        # explicit cap
    (0, 0.0),        # 0 = no cap
    ("bad", 10.0),   # invalid -> default
    (-1, 10.0),      # negative -> default
])
def test_startup_mcp_connect_timeout_config(hermes_home, monkeypatch: pytest.MonkeyPatch,
                                            raw: object, expected: float) -> None:
    config = {} if raw is None else {"mcp": {"startup_connect_timeout": raw}}
    monkeypatch.setattr(config_mod, "load_config", lambda *a, **k: config)
    assert gateway_run._startup_mcp_connect_timeout() == expected


def test_connect_timeout_for_applies_startup_cap_only() -> None:
    """A down server's 60 s connect_timeout becomes the startup cap; short or uncapped
    timeouts are left alone."""
    assert mcp_models.connect_timeout_for({"connect_timeout": 60}) == 60.0
    token = mcp_models._startup_connect_timeout_cap.set(10.0)
    try:
        assert mcp_models.connect_timeout_for({"connect_timeout": 60}) == 10.0
        assert mcp_models.connect_timeout_for({}) == 10.0       # default 60 capped to 10
        assert mcp_models.connect_timeout_for({"connect_timeout": 5}) == 5.0
        assert mcp_models.connect_timeout_for({"connect_timeout": "bad"}) == 10.0
    finally:
        mcp_models._startup_connect_timeout_cap.reset(token)
    token = mcp_models._startup_connect_timeout_cap.set(0.0)   # 0 = no cap
    try:
        assert mcp_models.connect_timeout_for({"connect_timeout": 60}) == 60.0
    finally:
        mcp_models._startup_connect_timeout_cap.reset(token)
