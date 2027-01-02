"""The adapter's connection lifecycle: key probe, event subscription, cursor and reconnects.

The SDK's real subscription runs over a scripted Socket.IO client; REST calls (the key probe) go to
the in-process fake API.
"""
from __future__ import annotations

from typing import Any, Callable

import httpx
import pytest
import pytest_asyncio
import socketio

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent
from plugins.platforms.photon.v2 import adapter as photon_adapter
from plugins.platforms.photon.v2 import auth as photon_auth
from plugins.platforms.photon.v2.adapter import PhotonV2Adapter
from tests.plugins.platforms.photon.v2.conftest import FakePhotonApi
from tests.waiting import async_wait_until

PROJECT = f"/v1/projects/{FakePhotonApi.PROJECT_ID}"


class FakeSocket:
    """Stands in for ``socketio.AsyncClient``: records the connect and the subscribe, and answers it with
    the factory's scripted ack."""

    def __init__(self, factory: Sockets) -> None:
        self.factory = factory
        self.handlers: dict[str, Callable[..., None]] = {}
        self.url: str | None = None
        self.connect_kwargs: dict[str, Any] = {}
        self.subscribed: dict[str, Any] | None = None
        self.disconnected = False

    def on(self, event: str) -> Callable[[Callable[..., None]], Callable[..., None]]:
        def register(handler: Callable[..., None]) -> Callable[..., None]:
            self.handlers[event] = handler
            return handler
        return register

    async def connect(self, url: str, **kwargs: Any) -> None:
        if self.factory.connect_errors:
            raise self.factory.connect_errors.pop(0)
        self.url, self.connect_kwargs = url, kwargs

    async def emit(self, event: str, data: dict[str, Any], callback: Callable[..., None]) -> None:
        assert event == "subscribe"
        self.subscribed = data
        callback(self.factory.ack or {"ok": True, "apiVersion": data["apiVersion"],
                                      "startSeq": data["startSeq"] or self.factory.live_seq})

    async def disconnect(self) -> None:
        self.disconnected = True

    def deliver(self, message: dict, seq: int) -> None:
        self.handlers["delivery"](FakePhotonApi.envelope(message), {"seq": seq})

    def drop(self) -> None:
        self.handlers["disconnect"]("transport close")


class Sockets:
    def __init__(self) -> None:
        self.made: list[FakeSocket] = []
        self.ack: dict[str, Any] | None = None  # None: accept, with this many events already on the stream
        self.live_seq = 0
        self.connect_errors: list[BaseException] = []

    def __call__(self, **kwargs: Any) -> FakeSocket:
        self.made.append(FakeSocket(self))
        return self.made[-1]

    def start_seqs(self) -> list[int]:
        return [s.subscribed["startSeq"] for s in self.made if s.subscribed is not None]


@pytest.fixture
def sockets(monkeypatch: pytest.MonkeyPatch) -> Sockets:
    factory = Sockets()
    monkeypatch.setattr(socketio, "AsyncClient", factory)
    monkeypatch.setattr(photon_adapter.random, "uniform", lambda a, b: 0.0)  # reconnect without backoff
    return factory


@pytest_asyncio.fixture
async def adapter():
    made: list[PhotonV2Adapter] = []

    def make() -> PhotonV2Adapter:
        made.append(PhotonV2Adapter(PlatformConfig(enabled=True, extra={})))
        return made[-1]

    yield make
    for a in made:
        await a.disconnect()


def _capture(adapter: PhotonV2Adapter, monkeypatch: pytest.MonkeyPatch) -> list[MessageEvent]:
    captured: list[MessageEvent] = []

    async def fake_handle(event: MessageEvent) -> None:
        captured.append(event)

    monkeypatch.setattr(adapter, "handle_message", fake_handle)
    return captured


def _text(n: int) -> dict:
    return FakePhotonApi.message({"type": "text", "format": "plain", "text": f"m{n}"}, message_id=f"pho_msg_{n:026d}")


async def _saved(seq: int) -> None:
    """The cursor file is written off the loop after the in-memory cursor moves: wait for the file."""
    await async_wait_until(
        lambda: photon_adapter._load_cursor(FakePhotonApi.PROJECT_ID) == seq, what=f"cursor {seq} saved")


@pytest.fixture
def api(photon_async_api: FakePhotonApi, monkeypatch: pytest.MonkeyPatch) -> FakePhotonApi:
    monkeypatch.setenv("PHOTON_READ_RECEIPTS", "false")
    photon_async_api.on("GET", PROJECT, FakePhotonApi.project())
    return photon_async_api


@pytest.mark.asyncio
async def test_connect_subscribes_from_the_saved_cursor(api, sockets, adapter):
    photon_adapter._save_cursor(FakePhotonApi.PROJECT_ID, 41)
    a = adapter()

    assert await a.connect() is True

    [socket] = sockets.made
    assert socket.url == photon_auth._api_host()
    assert socket.connect_kwargs["socketio_path"] == f"{PROJECT}/events/ws"
    assert httpx.Headers(socket.connect_kwargs["headers"])["authorization"] == f"Bearer {FakePhotonApi.API_KEY}"
    assert socket.subscribed == {"startSeq": 41, "apiVersion": "2026-07-01"}
    [probe] = api.calls("GET", PROJECT)
    assert probe.headers["authorization"] == f"Bearer {FakePhotonApi.API_KEY}"


@pytest.mark.asyncio
async def test_a_first_connect_starts_live_and_remembers_where(api, sockets, adapter):
    """Another project's cursor means nothing here. The point the stream went live at is saved, so a
    restart before the first message still misses nothing."""
    photon_adapter._save_cursor("pho_prj_00000000000000000000000009", 41)
    sockets.live_seq = 7

    assert await adapter().connect() is True

    assert sockets.start_seqs() == [0]
    await _saved(7)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 404])
async def test_a_rejected_key_is_fatal_before_the_socket_opens(api, sockets, adapter, status):
    api.on("GET", PROJECT, FakePhotonApi.problem(status, "UNAUTHORIZED"))
    a = adapter()

    assert await a.connect() is False

    assert a.fatal_error_code == "AUTH_REJECTED"
    assert a._fatal_error_retryable is False
    assert "hermes photon setup" in a.fatal_error_message
    assert sockets.made == []


@pytest.mark.asyncio
async def test_an_unreachable_api_is_retryable(api, sockets, adapter):
    _, body = FakePhotonApi.problem(503, "SERVICE_UNAVAILABLE")
    api.on("GET", PROJECT, lambda request: httpx.Response(503, json=body, headers={"retry-after": "0"}))
    a = adapter()

    assert await a.connect() is False

    assert (a.fatal_error_code, a._fatal_error_retryable) == ("CONNECT_FAILED", True)


@pytest.mark.asyncio
async def test_no_credentials_asks_for_setup(photon_home, sockets, adapter):
    a = adapter()

    assert await a.connect() is False

    assert (a.fatal_error_code, a._fatal_error_retryable) == ("MISSING_CREDENTIALS", False)


@pytest.mark.asyncio
@pytest.mark.parametrize("retryable", [True, False])
async def test_a_refused_subscription_fails_the_connect(api, sockets, adapter, retryable):
    sockets.ack = {"ok": False, "error": {"code": "invalid_cursor", "message": "no", "retryable": retryable}}
    a = adapter()

    assert await a.connect() is False

    assert (a.fatal_error_code, a._fatal_error_retryable) == ("STREAM_INVALID_CURSOR", retryable)
    assert sockets.made[0].disconnected


@pytest.mark.asyncio
async def test_a_retired_api_version_asks_for_an_update(api, sockets, adapter):
    sockets.ack = {"ok": False, "error": {"reason": "api_version_retired", "supportedVersions": ["2027-01-01"]}}
    a = adapter()

    assert await a.connect() is False

    assert (a.fatal_error_code, a._fatal_error_retryable) == ("STREAM_API_VERSION", False)
    assert "hermes update" in a.fatal_error_message


@pytest.mark.asyncio
async def test_deliveries_are_handled_in_order_and_checkpointed(api, sockets, adapter, monkeypatch):
    a = adapter()
    captured = _capture(a, monkeypatch)
    assert await a.connect()
    [socket] = sockets.made

    socket.deliver(_text(1), 1)
    socket.deliver(_text(2), 2)
    socket.deliver(_text(1), 1)  # at or before the cursor: already handled
    await _saved(2)

    assert [e.text for e in captured] == ["m1", "m2"]


@pytest.mark.asyncio
async def test_an_event_nobody_can_handle_does_not_block_the_next(api, sockets, adapter, monkeypatch):
    """One Photon sent in a shape this SDK cannot read, one whose handler raises."""
    a = adapter()
    handled: list[str] = []

    async def handle(event: MessageEvent) -> None:
        if event.text == "m2":
            raise ValueError("handler bug")
        handled.append(event.text)

    monkeypatch.setattr(a, "handle_message", handle)
    assert await a.connect()
    [socket] = sockets.made

    socket.handlers["delivery"]({**FakePhotonApi.envelope(_text(1)), "data": None}, {"seq": 1})
    socket.deliver(_text(2), 2)
    socket.deliver(_text(3), 3)
    await _saved(3)

    assert handled == ["m3"]


@pytest.mark.asyncio
async def test_a_dropped_stream_resubscribes_from_the_last_handled_cursor(api, sockets, adapter, monkeypatch):
    a = adapter()
    captured = _capture(a, monkeypatch)
    assert await a.connect()
    sockets.made[0].deliver(_text(1), 1)
    await _saved(1)

    sockets.made[0].drop()
    await async_wait_until(lambda: len(sockets.start_seqs()) == 2, what="resubscribe")

    assert sockets.start_seqs() == [0, 1]
    sockets.made[-1].deliver(_text(2), 2)
    await _saved(2)
    assert [e.text for e in captured] == ["m1", "m2"]


@pytest.mark.asyncio
async def test_a_failed_reconnect_is_retried(api, sockets, adapter):
    a = adapter()
    assert await a.connect()
    sockets.connect_errors = [socketio.exceptions.ConnectionError("connection refused")]

    sockets.made[0].drop()
    await async_wait_until(lambda: len(sockets.start_seqs()) == 2, what="resubscribe after a failed attempt")

    assert len(sockets.made) == 3
    assert a.is_connected and a.fatal_error_code is None


@pytest.mark.asyncio
async def test_a_reconnect_with_a_revoked_key_stops_for_good(api, sockets, adapter):
    a = adapter()
    assert await a.connect()
    api.on("GET", PROJECT, FakePhotonApi.problem(401, "UNAUTHORIZED"))

    sockets.made[0].drop()
    await async_wait_until(lambda: a.fatal_error_code == "AUTH_REJECTED", what="fatal AUTH_REJECTED")

    assert a._fatal_error_retryable is False
    assert len(sockets.made) == 1


@pytest.mark.asyncio
async def test_photon_ending_the_stream_for_good_is_fatal(api, sockets, adapter):
    a = adapter()
    assert await a.connect()
    errors = sockets.made[0].handlers["delivery_error"]

    errors({"code": "lagging", "retryable": True, "fatal": False})
    errors({"code": "project_deleted", "retryable": False, "fatal": True})
    await async_wait_until(lambda: a.fatal_error_code is not None, what="fatal stream error")

    assert (a.fatal_error_code, a._fatal_error_retryable) == ("STREAM_PROJECT_DELETED", False)
    assert len(sockets.made) == 1


@pytest.mark.asyncio
async def test_disconnect_closes_the_socket_and_stops_reconnecting(api, sockets, adapter):
    a = adapter()
    assert await a.connect()

    await a.disconnect()

    assert sockets.made[0].disconnected
    assert a._stream_task is None and not a.is_connected
