"""A warm-pool slot: idle without an owner, claimed once over ``POST /api/pool/claim``, no restart."""
from __future__ import annotations

import asyncio
import json
import os
import stat
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from cron.scheduler_provider import InProcessCronScheduler
from cron.scheduler_thread import SupervisedTickerThread
from gateway import relay
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.pool_claim import apply_claim, apply_claim_verb
from gateway.run_api import GatewayDashboardMount
from gateway.run_platform_reconcile import GatewayPlatformReconcileMixin
from gateway.run_shutdown import GatewayShutdownMixin
from gateway.webapp_listener import WebappMount
from hermes_cli.config import load_config, load_env
from hermes_cli.pool_claim import POOL_CLAIM_SECRET_ENV, claim_marker
from hermes_constants import get_process_hermes_home
from tests.gateway.status_report.support import Receiver, make_reporter, new_credential, stamped_url

ROUTE = "/api/pool/claim"
SECRET = "pool-claim-secret-" + "x" * 32
AUTH = {"Authorization": f"Bearer {SECRET}"}
APP_URL = "https://alice--app.agents.example.com"


@pytest.fixture
def slot(monkeypatch):
    monkeypatch.setenv(POOL_CLAIM_SECRET_ENV, SECRET)
    home = get_process_hermes_home()
    monkeypatch.setattr("gateway.run._hermes_home", home)  # read at import, by an earlier test's home
    return home


@pytest.fixture
def client(monkeypatch):
    from hermes_cli import web_server

    monkeypatch.setattr(web_server.app.state, "bound_host", "127.0.0.1", raising=False)
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    return TestClient(web_server.app, base_url="http://127.0.0.1")


@pytest.fixture
def webapp_mount(slot, monkeypatch):
    """The gateway's Webapp listener on one address of the host, behind sign-in, with no public URL yet."""
    from hermes_cli import web_server

    monkeypatch.setattr("hermes_cli.dashboard_auth.list_providers", lambda: [SimpleNamespace(name="password")])
    for name, value in (("auth_required", True), ("listener_public_url", ""),
                        ("trusted_public_hosts", frozenset()), ("trusted_public_origins", frozenset())):
        monkeypatch.setattr(web_server.app.state, name, value, raising=False)
    mount = GatewayDashboardMount(None, SimpleNamespace(bound_host="10.0.0.5", webapp=WebappMount(dist=slot, home=slot)))
    mount.web = web_server
    return mount


def test_only_an_unclaimed_slots_own_secret_opens_the_route(client, monkeypatch):
    from hermes_cli import web_server

    assert client.post(ROUTE, headers=AUTH, json={}).status_code == 404  # an ordinary instance
    monkeypatch.setenv(POOL_CLAIM_SECRET_ENV, "short")
    assert client.post(ROUTE, headers={"Authorization": "Bearer short"}, json={}).status_code == 404

    monkeypatch.setenv(POOL_CLAIM_SECRET_ENV, SECRET)
    for bearer in ("", "wrong", web_server._SESSION_TOKEN):
        assert client.post(ROUTE, headers={"Authorization": f"Bearer {bearer}"}, json={}).status_code == 401
    assert client.get("/api/env", headers=AUTH).status_code == 401  # and the secret opens nothing else
    assert not claim_marker().exists()


def test_a_claim_writes_the_owner_and_closes_the_route(client, slot, monkeypatch):
    (slot / "config.yaml").write_text("max_concurrent_sessions: 4\n", encoding="utf-8")
    (slot / "SOUL.md").write_text("stock", encoding="utf-8")
    (slot / "auth.json").write_text("{}", encoding="utf-8")  # whatever the slot wrote for itself gives way
    assert load_config()["max_concurrent_sessions"] == 4  # the cached config the claim must show through
    verbs, agent_pass = [], new_credential()
    monkeypatch.setattr("gateway.control_socket.query_gateway_control",
                        lambda home, verb, **sent: verbs.append((verb, sent["params"])) or {"applied": True})
    login = {"nous": {"access_token": "access", "refresh_token": "refresh"}}

    response = client.post(ROUTE, headers=AUTH, json={
        "auth_json": {"active_provider": "nous", "providers": login}, "env": {"POOL_USER_KEY": "value"},
        "config": {"webapp": {"public_url": APP_URL}, "gateway": {"relay_display_name": "Alice"}},
        "soul": "claimed", "status_report_url": stamped_url(agent_pass)})

    assert (response.status_code, response.json()) == (200, {"ok": True})
    assert verbs == [("apply-claim", {"status_report_url": stamped_url(agent_pass)})]
    assert not [path for path in slot.rglob("*") if path.is_file() and agent_pass.encode() in path.read_bytes()]
    assert json.loads((slot / "auth.json").read_text(encoding="utf-8"))["providers"] == login
    if os.name != "nt":
        assert stat.S_IMODE((slot / "auth.json").stat().st_mode) == 0o600
    assert load_env()["POOL_USER_KEY"] == "value"
    config = load_config()
    assert (config["max_concurrent_sessions"], config["webapp"]["public_url"]) == (4, APP_URL)
    assert (slot / "SOUL.md").read_text(encoding="utf-8") == "claimed"
    assert relay.relay_display_name() == "Alice"
    assert client.post(ROUTE, headers=AUTH, json={}).status_code == 404  # single use


@pytest.mark.parametrize("lock, setting, locked", [
    ("hermes_cli.config.get_managed_system", {"env": {"POOL_USER_KEY": "value"}}, "POOL_USER_KEY"),
    ("hermes_cli.config.get_managed_system", {"config": {"webapp": {"public_url": APP_URL}}}, "config.yaml"),
    ("hermes_cli.managed_scope.load_managed_env", {"env": {"POOL_USER_KEY": "value"}}, "POOL_USER_KEY"),
    ("hermes_cli.managed_scope.load_managed_config", {"config": {"webapp": {"public_url": APP_URL}}},
     "webapp.public_url"),
    # A pin also locks what sits above it and under it: both lose to the pinned value at load.
    ("hermes_cli.managed_scope.load_managed_config", {"config": {"model": "vendor/model"}}, "model"),
    ("hermes_cli.managed_scope.load_managed_config", {"config": {"webapp": {"public_url": {"host": "x"}}}},
     "webapp.public_url.host")])
def test_a_claim_naming_a_locked_setting_is_refused_before_anything_is_written(
        client, slot, monkeypatch, lock, setting, locked):
    """The writers refuse a locked setting by returning: unasked, the claim would answer ok without it."""
    monkeypatch.setattr("gateway.control_socket.query_gateway_control", lambda *_, **__: {"applied": True})
    pins = {"POOL_USER_KEY": "pinned", "webapp": {"public_url": "https://pinned.example.com"},
            "model": {"default": "pinned/model"}}
    monkeypatch.setattr(lock, lambda *_, **__: pins)

    response = client.post(ROUTE, headers=AUTH, json={"soul": "claimed", **setting})

    assert response.status_code == 409 and locked in response.json()["detail"]
    assert not claim_marker().exists() and not (slot / "SOUL.md").exists()
    assert client.post(ROUTE, headers=AUTH, json={"soul": "claimed"}).status_code == 200  # still claimable


def test_a_claim_the_gateway_does_not_apply_still_retires_the_slot(client, slot, monkeypatch):
    monkeypatch.setattr("gateway.control_socket.query_gateway_control", lambda *_, **__: None)
    assert client.post(ROUTE, headers=AUTH, json={}).status_code == 502
    assert client.post(ROUTE, headers=AUTH, json={}).status_code == 404


def test_an_unclaimed_slot_leaves_the_relay_alone_and_stays_awake(slot, monkeypatch):
    monkeypatch.setenv("GATEWAY_RELAY_URL", "wss://relay.example.com/relay")
    monkeypatch.setenv("HERMES_SCALE_TO_ZERO", "1")  # with a wake URL too, boot would arm the sleep watcher
    monkeypatch.setenv("GATEWAY_RELAY_WAKE_URL", "https://alice.agents.example.com")
    monkeypatch.setattr(relay, "_resolve_relay_identity_token", lambda: pytest.fail("asked for a login"))
    runner = type("Runner", (GatewayPlatformReconcileMixin, GatewayShutdownMixin), {
        "_multiplex_on": lambda self: False, "_scale_to_zero_active_messaging_platforms": lambda self: []})()
    relay_config = PlatformConfig(enabled=True)

    assert not relay.self_provision_relay() and not relay.relay_provision_pending()
    assert not runner._primary_platform_wanted(Platform.RELAY, relay_config)
    assert not runner._scale_to_zero_should_arm()

    claim_marker().touch()
    assert relay.relay_provision_pending() and runner._primary_platform_wanted(Platform.RELAY, relay_config)
    assert runner._scale_to_zero_should_arm()  # the claim arms it, once


@pytest.mark.asyncio
async def test_apply_claim_brings_the_running_gateway_in_line(slot, webapp_mount, monkeypatch):
    from hermes_cli import web_server
    from plugins.cron_providers.chronos import ChronosCronScheduler

    (slot / "auth.json").write_text(json.dumps({"version": 1, "active_provider": "nous", "providers": {
        "nous": {"access_token": "access", "refresh_token": "refresh"}}}), encoding="utf-8")
    (slot / "config.yaml").write_text(
        "cron:\n  provider: chronos\n  chronos:\n    portal_url: https://portal.example.com\n"
        f"    callback_url: https://alice.agents.example.com/api/cron/fire\nwebapp:\n  public_url: {APP_URL}\n",
        encoding="utf-8")
    # A setting the claim sent as an env var: saved by the dashboard's process, unseen by this one so far.
    (slot / ".env").write_text("GATEWAY_RELAY_WAKE_URL=https://alice.agents.example.com\n", encoding="utf-8")
    monkeypatch.setenv("GATEWAY_RELAY_WAKE_URL", "")
    steps, tasks = [], []
    monkeypatch.setattr(ChronosCronScheduler, "reconcile", lambda self: None)
    monkeypatch.setattr(relay, "self_provision_relay", lambda: steps.append("provision"))
    monkeypatch.setattr(relay, "register_relay_adapter", lambda: steps.append("register"))

    async def reconcile(_profile, *, reason):
        steps.append(reason)

    ticker_stop = threading.Event()
    ticker = threading.Thread(target=ticker_stop.wait, daemon=True)
    ticker.start()
    receiver, agent_pass = Receiver(), new_credential()
    reporter = make_reporter(receiver)
    await reporter.poll()  # the slot's own beat: the next is an interval away
    runner = SimpleNamespace(
        config=GatewayConfig(), adapters={}, session_api=SimpleNamespace(app=webapp_mount), _status_reporter=reporter,
        _cron_provider=InProcessCronScheduler(), _cron_ticker_stop=ticker_stop, _cron_thread=ticker,
        _scale_to_zero_should_arm=lambda: bool(relay.relay_wake_url()), _scale_to_zero_watcher=None,
        _spawn_supervised=lambda _target, name: steps.append(name), _retain_background_task=tasks.append,
        _on_relay_provisioned=lambda: None, reconcile_profile_platforms=reconcile,
        _start_relay_provision_retry=lambda: steps.append("retry"))

    assert await apply_claim(runner, stamped_url(agent_pass)) == {"applied": True}
    await asyncio.gather(*tasks)
    await reporter.poll()

    sent_as = [seen.headers["Authorization"] for seen in receiver.requests]
    assert len(sent_as) == 2 and sent_as[1] == f"Bearer {agent_pass}" != sent_as[0]  # the claim's credential, at once

    assert webapp_mount._state.webapp.public_url == web_server.app.state.listener_public_url == APP_URL
    assert web_server._is_accepted_host("alice--app.agents.example.com", "10.0.0.5",
                                        web_server.app.state.trusted_public_hosts)
    assert ticker_stop.is_set() and not ticker.is_alive()  # the built-in ticker is gone before the next starts
    assert runner._cron_provider.name == "chronos" and not runner._cron_ticker_stop.is_set()
    assert isinstance(runner._cron_thread, SupervisedTickerThread)  # the one housekeeping watches from now on
    assert steps == ["scale_to_zero_watcher", "provision", "register", "pool-claim", "retry"]


@pytest.mark.asyncio
@pytest.mark.parametrize("url, reports", [
    ("https://elsewhere.example/v1/gateways/report?t=" + "x" * 32, True),  # only the launch env says where
    ("not a report URL", True),
    (stamped_url("x" * 32), False),  # nor does a claim turn reports on
])
async def test_a_claim_neither_moves_status_reports_nor_turns_them_on(slot, url, reports):
    receiver = Receiver()
    reporter = make_reporter(receiver) if reports else None

    verb = apply_claim_verb(SimpleNamespace(_status_reporter=reporter), asyncio.get_running_loop())
    with pytest.raises((RuntimeError, ValueError), match="status report"):  # before the gateway changes anything
        await asyncio.to_thread(verb, {"status_report_url": url})

    if reporter:
        await reporter.poll()
        assert [seen.headers["Authorization"] for seen in receiver.requests] == [f"Bearer {reporter._target.credential}"]


def test_a_loopback_listener_refuses_a_public_address(webapp_mount, monkeypatch):
    """Its server was built without the sign-in gate: only a restart can put a public address behind one."""
    monkeypatch.setattr(webapp_mount.web.app.state, "auth_required", False)
    webapp_mount._state.bound_host = "127.0.0.1"

    with pytest.raises(RuntimeError, match="restart"):
        webapp_mount.refresh_public_url(APP_URL)
    assert (webapp_mount._state.webapp.public_url, webapp_mount.web.app.state.trusted_public_hosts) == ("", frozenset())


def test_housekeeping_restarts_the_scheduler_a_claim_swapped_in(monkeypatch):
    import gateway.run as gateway_run

    class OneTick(threading.Event):
        def wait(self, timeout=None):
            self.set()
            return True

    starts, stop = [], threading.Event()

    def failing_start(_stop):
        starts.append(1)
        raise RuntimeError("could not arm")

    monkeypatch.setattr(threading, "excepthook", lambda _args: None)
    boot = SupervisedTickerThread(lambda _stop: None, args=(stop,), stop_event=stop)
    swapped = SupervisedTickerThread(failing_start, args=(stop,), stop_event=stop)
    swapped.start()
    swapped.join(5)

    gateway_run._start_gateway_housekeeping(
        OneTick(), interval=0, cron_thread=boot, runner=SimpleNamespace(_cron_thread=swapped))
    swapped.join(5)
    assert len(starts) == 2
