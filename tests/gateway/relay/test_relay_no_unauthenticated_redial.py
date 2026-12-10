"""A relay without credentials must not keep dialing a connector that requires them.

Field report: hosted agents whose boot provision was refused (a revoked gatewayId, a
binding owned by another tenant, a logged-out Nous Portal session) kept dialing the
relay WebSocket with no bearer. The connector closed every upgrade 4401, so each agent
produced hundreds of rejected upgrades an hour, never recovered on its own, and its
status said nothing more specific than "unauthorized".

Production code end to end; only the connector is fake, at its network boundary
(``tests/gateway/relay/fake_connector.py``: a real WebSocket server for ``/relay`` and
an ``urlopen`` stub for ``/relay/provision``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

import pytest
import pytest_asyncio
import websockets

from gateway import relay
from gateway.config import Platform, PlatformConfig
from gateway.platform_registry import platform_registry
from gateway.relay import ws_transport
from gateway.run_startup import GatewayStartupMixin
from tests.gateway.relay.fake_connector import FakeConnector, relay_refusal

TOKEN = "nas-identity-token-must-never-be-logged"
REVOKED = relay_refusal(409, "gatewayId was revoked and cannot be re-provisioned; choose a new gatewayId")


@pytest.fixture(autouse=True)
def _relay_env(monkeypatch):
    for k in ("GATEWAY_RELAY_URL", "GATEWAY_RELAY_ID", "GATEWAY_RELAY_SECRET", "GATEWAY_RELAY_DELIVERY_KEY",
              "GATEWAY_RELAY_ENDPOINT", "GATEWAY_RELAY_ROUTE_KEYS", "GATEWAY_RELAY_INSTANCE_ID",
              "GATEWAY_RELAY_WAKE_URL", "GATEWAY_RELAY_BOT_IDS", "GATEWAY_RELAY_IDP_TOKEN_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "slack")
    monkeypatch.setattr("gateway.run._load_gateway_config", dict, raising=False)
    monkeypatch.setattr("hermes_cli.auth.resolve_nous_access_token", lambda: TOKEN)
    monkeypatch.setattr(ws_transport, "_CREDENTIALS_REQUIRED_URLS", set(), raising=False)
    monkeypatch.setattr(relay, "_last_provision_problem", None, raising=False)
    platform_registry.unregister("relay")
    yield
    platform_registry.unregister("relay")


@pytest_asyncio.fixture
async def connector(monkeypatch):
    conn = FakeConnector()
    await conn.start()
    conn.install_http(monkeypatch)
    monkeypatch.setenv("GATEWAY_RELAY_URL", conn.url)
    yield conn
    await conn.stop()


def _build_adapter():
    """What the reconnect watcher does on every pass: a fresh adapter from the registered factory."""
    return platform_registry.get("relay").adapter_factory(PlatformConfig(enabled=True))


def _boot_with_refused_provision(connector) -> None:
    connector.provision_script = [REVOKED]
    assert relay.self_provision_relay() is False
    assert relay.relay_connection_auth() == (None, None)
    assert relay.register_relay_adapter()


@pytest.mark.asyncio
async def test_refused_provision_dials_the_connector_once_not_forever(connector):
    _boot_with_refused_provision(connector)
    first = _build_adapter()
    try:
        assert await first.connect() is False
        # No dialer may be armed: neither the backoff supervisor nor a fresh-token retry.
        assert not first._transport._dialer_running(), "the transport armed an unauthenticated re-dial"
    finally:
        await first.disconnect()
    assert connector.ws_auth == ["rejected"]

    # The reconnect watcher's later passes build fresh adapters; none of them dials again.
    for _ in range(3):
        again = _build_adapter()
        try:
            assert await again.connect() is False
        finally:
            await again.disconnect()
    assert connector.ws_auth == ["rejected"]


@pytest.mark.asyncio
async def test_status_names_the_connector_refusal_and_stays_retryable(connector):
    _boot_with_refused_provision(connector)
    adapter = _build_adapter()
    try:
        assert await adapter.connect() is False
        assert adapter.fatal_error_code == "relay_credentials_missing"
        assert adapter.fatal_error_retryable is True
        assert "gatewayId was revoked" in adapter.fatal_error_message
        assert TOKEN not in adapter.fatal_error_message
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_credentials_from_the_provision_retry_reconnect_without_restart(connector, monkeypatch):
    monkeypatch.setattr(relay, "_PROVISION_REFUSAL_RETRY_S", 0.01, raising=False)
    monkeypatch.setattr(relay, "_PROVISION_RETRY_DELAYS_S", (0.01,), raising=False)
    _boot_with_refused_provision(connector)

    refused = _build_adapter()
    try:
        assert await refused.connect() is False
    finally:
        await refused.disconnect()

    # The operator fixes the binding; the background retry's next provision succeeds.
    runner = object.__new__(GatewayStartupMixin)
    runner._running = True
    runner._background_tasks = set()
    runner._failed_platforms = {Platform.RELAY: {"attempts": 4, "next_retry": time.monotonic() + 300}}
    runner._retain_background_task = lambda task: (runner._background_tasks.add(task), task)[1]
    GatewayStartupMixin._start_relay_provision_retry(runner)
    await asyncio.wait_for(asyncio.gather(*runner._background_tasks), timeout=10)
    assert relay.relay_connection_auth() == (connector.gateway_id, connector.secret)
    assert relay.relay_provision_problem() is None
    # The reconnect watcher's queued relay retry is pulled forward, not left on its backoff.
    assert runner._failed_platforms[Platform.RELAY]["next_retry"] == 0.0
    assert runner._failed_platforms[Platform.RELAY]["retry_now"] is True

    adapter = _build_adapter()
    try:
        assert await adapter.connect() is True
        assert connector.ws_auth == ["rejected", "ok"]
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_re_registering_the_relay_adapter_tries_an_uncredentialed_dial_again(connector):
    """The refusal is remembered per process, not forever: a re-registration (config
    reload, restart) dials once more, so a connector switched to accept uncredentialed
    upgrades is picked up."""
    _boot_with_refused_provision(connector)
    refused = _build_adapter()
    try:
        assert await refused.connect() is False
    finally:
        await refused.disconnect()
    assert connector.ws_auth == ["rejected"]

    assert relay.register_relay_adapter()
    again = _build_adapter()
    try:
        assert await again.connect() is False
    finally:
        await again.disconnect()
    assert connector.ws_auth == ["rejected", "rejected"]


@pytest.mark.parametrize("configured", ["https://connector.example", "wss://connector.example/relay/"])
def test_re_registration_forgets_the_refusal_for_any_supported_url_form(configured):
    """The refusal is keyed by the normalised dial URL; forgetting must normalise too."""
    dial_url = ws_transport.WebSocketRelayTransport(configured, "slack", "bot")._url
    ws_transport._CREDENTIALS_REQUIRED_URLS.add(dial_url)
    ws_transport.forget_credentials_refusal(configured)
    assert dial_url not in ws_transport._CREDENTIALS_REQUIRED_URLS


@pytest.mark.asyncio
async def test_a_connector_that_accepts_uncredentialed_upgrades_still_connects(monkeypatch):
    """Dev connectors and harnesses run with no per-gateway secret: nothing changes for them."""
    async def open_connector(ws):
        async for raw in ws:
            for line in str(raw).split("\n"):
                if line.strip():
                    await ws.send(
                        '{"type":"descriptor","descriptor":{"contract_version":1,"platform":"slack",'
                        '"label":"Slack","max_message_length":4000,"supports_draft_streaming":false,'
                        '"supports_edit":true,"supports_threads":true,"markdown_dialect":"slack_mrkdwn",'
                        '"len_unit":"chars","supported_ops":["send"]}}\n'
                    )

    server = await websockets.serve(open_connector, "127.0.0.1", 0)
    port = next(iter(server.sockets)).getsockname()[1]
    monkeypatch.setenv("GATEWAY_RELAY_URL", f"ws://127.0.0.1:{port}/relay")
    try:
        assert relay.register_relay_adapter()
        adapter = _build_adapter()
        try:
            assert await adapter.connect() is True
        finally:
            await adapter.disconnect()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_credentialed_4401_keeps_the_existing_revocation_path(connector, caplog):
    """A 4401 on an upgrade that DID carry credentials is not this guard's business."""
    assert relay.self_provision_relay() is True
    assert relay.register_relay_adapter()
    connector.secret = "rotated-elsewhere" * 4  # the connector no longer accepts our secret
    caplog.set_level(logging.WARNING)
    adapter = _build_adapter()
    try:
        with contextlib.suppress(Exception):  # how a bad secret surfaces is not this test's subject
            await adapter.connect()
        assert adapter.fatal_error_code != "relay_credentials_missing"
    finally:
        await adapter.disconnect()
    assert ws_transport._CREDENTIALS_REQUIRED_URLS == set()


@pytest.mark.asyncio
async def test_established_uncredentialed_transport_still_reconnects_after_url_is_marked():
    """A URL marked by a fresh uncredentialed transport's 4401 must not stall reconnects
    for a transport that already completed an uncredentialed handshake — neither before
    opening the socket nor if a transient close lands mid-hello."""
    descriptor_frame = (
        '{"type":"descriptor","descriptor":{"contract_version":1,"platform":"slack",'
        '"label":"Slack","max_message_length":4000,"supports_draft_streaming":false,'
        '"supports_edit":true,"supports_threads":true,"markdown_dialect":"slack_mrkdwn",'
        '"len_unit":"chars","supported_ops":["send"]}}\n'
    )
    release_first = asyncio.Event()
    reconnected = asyncio.Event()
    seen_conns = 0

    async def scripted_connector(ws):
        nonlocal seen_conns
        seen_conns += 1
        conn_no = seen_conns
        if conn_no == 2:
            # A second uncredentialed transport hits 4401 and marks this URL process-wide.
            await ws.close(code=4401, reason="unauthorized")
            return
        if conn_no == 3:
            # First reconnect attempt drops transiently while hello is in flight.
            await ws.close(code=1011, reason="transient drop")
            return
        async for raw in ws:
            for line in str(raw).split("\n"):
                if line.strip():
                    await ws.send(descriptor_frame)
                    if conn_no == 1:
                        await release_first.wait()
                        await ws.close(code=1011, reason="blip")
                        return
                    reconnected.set()

    server = await websockets.serve(scripted_connector, "127.0.0.1", 0)
    port = next(iter(server.sockets)).getsockname()[1]
    url = f"ws://127.0.0.1:{port}/relay"
    established = ws_transport.WebSocketRelayTransport(
        url, "slack", "bot", reconnect=True, reconnect_backoff_s=0.01, reconnect_max_backoff_s=0.02,
    )
    second = ws_transport.WebSocketRelayTransport(url, "slack", "bot", reconnect=False)
    try:
        assert await established.connect() is True
        await established.handshake()
        assert established._handshake_succeeded is True

        with pytest.raises(ws_transport.RelayCredentialsMissing):
            await second.connect()
            await second.handshake()
        assert established._url in ws_transport._CREDENTIALS_REQUIRED_URLS

        release_first.set()
        await asyncio.wait_for(reconnected.wait(), timeout=2.0)
        assert seen_conns == 4
    finally:
        await second.disconnect()
        await established.disconnect()
        server.close()
        await server.wait_closed()


_SLACK_DESCRIPTOR = (
    '{"type":"descriptor","descriptor":{"contract_version":1,"platform":"slack",'
    '"label":"Slack","max_message_length":4000,"supports_draft_streaming":false,'
    '"supports_edit":true,"supports_threads":true,"markdown_dialect":"slack_mrkdwn",'
    '"len_unit":"chars","supported_ops":["send"]}}\n'
)


@contextlib.asynccontextmanager
async def _first_socket_drops_during_handshake(monkeypatch, redial):
    """A fresh relay adapter whose first uncredentialed socket drops (1011, not 4401) while
    handshake() waits for its descriptor; ``redial(ws)`` serves the supervisor's re-dials.
    Yields ``(adapter, dials)``."""
    handshake_waiting = asyncio.Event()
    dials: list = []

    async def connector(ws):
        dials.append(ws)
        if len(dials) > 1:
            await redial(ws)
            return
        async for _hello in ws:
            await handshake_waiting.wait()
            await ws.close(code=1011, reason="blip")
            return

    server = await websockets.serve(connector, "127.0.0.1", 0)
    port = next(iter(server.sockets)).getsockname()[1]
    monkeypatch.setenv("GATEWAY_RELAY_URL", f"ws://127.0.0.1:{port}/relay")
    assert relay.register_relay_adapter()
    adapter = _build_adapter()
    real_handshake = adapter._transport.handshake

    async def handshake():
        handshake_waiting.set()  # the connector acts only once the real handshake() below waits
        return await real_handshake()

    monkeypatch.setattr(adapter._transport, "handshake", handshake)
    try:
        yield adapter, dials
    finally:
        await adapter.disconnect()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_a_refusal_on_the_redial_reaches_the_handshake_still_waiting(monkeypatch):
    """The supervisor's re-dial, not the first socket, gets the 4401. connect() must report
    relay_credentials_missing from it, not wait out the handshake timeout on the first
    dial's descriptor future and report a generic failure."""
    async def refuse(ws):
        await ws.close(code=4401, reason="unauthorized")

    async with _first_socket_drops_during_handshake(monkeypatch, refuse) as (adapter, dials):
        assert await adapter.connect() is False
        assert adapter.fatal_error_code == "relay_credentials_missing"
        assert adapter.fatal_error_retryable is True
    assert len(dials) == 2


@pytest.mark.asyncio
async def test_a_descriptor_on_the_redial_completes_the_handshake_still_waiting(monkeypatch):
    """The same re-dial accepted: its descriptor completes the waiting handshake."""
    async def accept(ws):
        async for _hello in ws:
            await ws.send(_SLACK_DESCRIPTOR)

    async with _first_socket_drops_during_handshake(monkeypatch, accept) as (adapter, dials):
        assert await adapter.connect() is True
        assert adapter.descriptor.markdown_dialect == "slack_mrkdwn"
    assert len(dials) == 2


@pytest.mark.asyncio
async def test_non_refusal_provision_error_uses_generic_label_and_replaces_stale_refusal(
    connector, monkeypatch
):
    """Non-refusal failures (identity errors, non-JSON 200) must not read as connector
    refusals and must replace any stale refusal instead of crashing or sticking on screen."""
    _boot_with_refused_provision(connector)
    first = _build_adapter()
    try:
        assert await first.connect() is False
        assert "(last provision error: " in first.fatal_error_message
        assert "last refusal:" not in first.fatal_error_message
        assert "gatewayId was revoked" in first.fatal_error_message
    finally:
        await first.disconnect()

    class _Html200:
        status = 200
        headers = {"Content-Type": "text/html"}

        def read(self, *_a):
            return b"<html>maintenance</html>"

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr("gateway.relay.open_tls_or_loopback_url", lambda req, timeout=None, **kw: _Html200())
    assert relay.self_provision_relay() is False
    problem = relay.relay_provision_problem()
    assert problem is not None and "non-JSON" in problem
    assert "gatewayId was revoked" not in problem

    second = _build_adapter()
    try:
        assert await second.connect() is False
        assert "non-JSON" in second.fatal_error_message
        assert "gatewayId was revoked" not in second.fatal_error_message
    finally:
        await second.disconnect()


@pytest.mark.asyncio
async def test_retry_self_provision_records_unexpected_exception_over_stale_refusal(
    connector, monkeypatch
):
    """An unexpected exception escaping `_self_provision` during background retry must
    replace the previous refusal (redacted), not leave the stale reason on screen."""
    _boot_with_refused_provision(connector)
    assert "gatewayId was revoked" in (relay.relay_provision_problem() or "")

    def _boom():
        raise OSError("network unreachable with sk-ant-api03-secretvalue1234567890")

    monkeypatch.setattr(relay, "_self_provision", _boom)
    sleeps = 0

    async def _stop_after_one_attempt(_delay: float) -> None:
        nonlocal sleeps
        sleeps += 1
        if sleeps >= 2:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await relay.retry_self_provision(sleep=_stop_after_one_attempt)

    problem = relay.relay_provision_problem()
    assert problem is not None
    assert "network unreachable" in problem
    assert "gatewayId was revoked" not in problem
    assert "secretvalue1234567890" not in problem
