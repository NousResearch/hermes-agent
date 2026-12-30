"""Regression for #165308.

``_monitor_sidecar_health`` used to call ``_sidecar_call``, which builds a fresh
``httpx.AsyncClient`` per call. Constructing an AsyncClient builds the default
SSL context synchronously and -- with truststore installed process-wide --
re-parses the OS trust store on the gateway event loop. On slow Linux/ARM that
froze the whole gateway for minutes until the loop-liveness watchdog killed it
(exit 75).

These tests pin the split: the health poll reuses the adapter's loop-local
``_http_client``; worker-thread sends keep the isolated fresh-client path.
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.photon import adapter as photon_adapter
from plugins.platforms.photon.adapter import PhotonAdapter

HEALTH_OK = {"ok": True, "stream": {"ok": True, "state": "healthy", "degradedForMs": 0}}


def _make_adapter(monkeypatch: pytest.MonkeyPatch) -> PhotonAdapter:
    monkeypatch.setenv("PHOTON_PROJECT_ID", "test-project-id")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "test-project-secret")
    adapter = PhotonAdapter(PlatformConfig(enabled=True, token="", extra={}))
    adapter._sidecar_bind = "127.0.0.1"
    adapter._sidecar_port = 6553
    adapter._sidecar_token = "test-token"
    adapter._sidecar_health_interval = 0.0
    return adapter


class _Resp:
    status_code = 200
    text = ""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


@pytest.mark.asyncio
async def test_health_poll_reuses_loop_local_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One health poll must not construct a fresh AsyncClient on the loop."""
    adapter = _make_adapter(monkeypatch)
    posts: list[str] = []

    class _LoopLocalClient:
        async def post(self, url: str, *args: Any, **kwargs: Any) -> _Resp:
            posts.append(url)
            adapter._inbound_running = False  # one poll is enough
            return _Resp(HEALTH_OK)

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "health poll constructed a fresh httpx.AsyncClient (issue #165308)")

    monkeypatch.setattr(photon_adapter.httpx, "AsyncClient", _forbidden)
    adapter._http_client = _LoopLocalClient()  # type: ignore[assignment]
    adapter._inbound_running = True

    await asyncio.wait_for(adapter._monitor_sidecar_health(), timeout=2.0)

    assert len(posts) == 1
    assert posts[0].endswith("/healthz")


@pytest.mark.asyncio
async def test_health_poll_skips_when_shared_client_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing (not-yet-connected / aclosed) client is skipped, never rebuilt."""
    adapter = _make_adapter(monkeypatch)
    adapter._http_client = None
    adapter._sidecar_health_interval = 0.01
    adapter._inbound_running = True

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("health poll must not build a client when none is shared")

    monkeypatch.setattr(photon_adapter.httpx, "AsyncClient", _forbidden)

    rounds = 0
    real_sleep = asyncio.sleep

    async def _tick(_delay: float) -> None:
        nonlocal rounds
        rounds += 1
        if rounds >= 3:
            adapter._inbound_running = False
        await real_sleep(0)  # yield to the loop instead of a wall-clock delay (HX013)

    monkeypatch.setattr(photon_adapter.asyncio, "sleep", _tick)

    await asyncio.wait_for(adapter._monitor_sidecar_health(), timeout=2.0)
    assert rounds >= 3


@pytest.mark.asyncio
async def test_worker_thread_send_keeps_isolated_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-health sends still get a fresh, loop-isolated client."""
    adapter = _make_adapter(monkeypatch)
    constructed: list[dict[str, Any]] = []

    class _SharedClient:
        async def post(self, *args: Any, **kwargs: Any) -> _Resp:
            raise AssertionError("_sidecar_call must not reuse the loop-local client")

    class _IsolatedClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            constructed.append(kwargs)

        async def __aenter__(self) -> _IsolatedClient:
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

        async def post(self, url: str, *args: Any, **kwargs: Any) -> _Resp:
            return _Resp({"ok": True, "messageId": "m1"})

    monkeypatch.setattr(photon_adapter.httpx, "AsyncClient", _IsolatedClient)
    adapter._http_client = _SharedClient()  # type: ignore[assignment]

    data = await adapter._sidecar_call("/send", {"spaceId": "s", "text": "hi"})

    assert data["messageId"] == "m1"
    assert len(constructed) == 1
    # The 30 s cap that keeps a hung sidecar from pinning a caller must survive.
    assert constructed[0].get("timeout") == 30.0