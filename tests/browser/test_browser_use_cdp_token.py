"""Browser Use's ``cdpUrl`` carries a ``?token=`` credential; tokenless connections are refused with 401.

The URL must reach every connection boundary exactly as the provider returned it: the provider's
session record, ``/json/version`` discovery (token kept as the query), the harness hand-off
(``BU_CDP_WS``), and the supervisor's initial and reconnect dials. Dummy tokens only."""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import Mock, patch

import pytest
import requests
import websockets

import tools.browser_use_cli as bu_cli
from browser import session as bs, session_cdp as bs_cdp, session_cloud as bs_cloud
from browser import supervisor as bs_supervisor
from browser.session_cdp import resolve_cdp_override
from plugins.browser.browser_use import provider as browser_use_provider

TOKEN = "dummy-bu-token-7f3a9c"
QUERY = f"token={TOKEN}&region=us-east&x=a%2Fb"
CDP_ROOT = f"https://b-123.cdp1.browser-use.example?{QUERY}"
VERSION_URL = f"https://b-123.cdp1.browser-use.example/json/version?{QUERY}"
WS_URL = f"wss://b-123.cdp1.browser-use.example/devtools/browser/abc?{QUERY}"


def _version_response(ws_url: str = WS_URL) -> Mock:
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"webSocketDebuggerUrl": ws_url}
    return response


def _unauthorized(*_args, **_kwargs):
    response = requests.Response()
    response.status_code = 401
    response.url = VERSION_URL
    raise requests.HTTPError(f"401 Client Error: Unauthorized for url: {VERSION_URL}", response=response)


@pytest.fixture
def _no_sessions(monkeypatch):
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr("browser.session_lifecycle.start_cleanup_thread", lambda: None)
    monkeypatch.setattr("browser.session_lifecycle.update_session_activity", lambda task_id: None)
    monkeypatch.setattr(bs_cdp, "ensure_cdp_supervisor", lambda task_id: None)


class TestDiscovery:
    @pytest.mark.parametrize("root", [CDP_ROOT, f"https://b-123.cdp1.browser-use.example/?{QUERY}"])
    def test_token_stays_in_the_query(self, root):
        with patch("requests.get", return_value=_version_response()) as get:
            assert resolve_cdp_override(root) == WS_URL
        get.assert_called_once_with(VERSION_URL, timeout=10)

    def test_explicit_json_version_url_is_requested_as_given(self):
        with patch("requests.get", return_value=_version_response()) as get:
            resolve_cdp_override(VERSION_URL)
        get.assert_called_once_with(VERSION_URL, timeout=10)

    def test_path_prefix_kept_before_json_version(self):
        with patch("requests.get", return_value=_version_response()) as get:
            resolve_cdp_override(f"https://cdp.browser-use.example/session/b-123?{QUERY}")
        get.assert_called_once_with(f"https://cdp.browser-use.example/session/b-123/json/version?{QUERY}",
                                    timeout=10)

    def test_websocket_url_with_token_is_not_rediscovered(self):
        with patch("requests.get") as get:
            assert resolve_cdp_override(WS_URL) == WS_URL
            assert resolve_cdp_override(f"wss://b-123.cdp1.browser-use.example?{QUERY}") == (
                f"wss://b-123.cdp1.browser-use.example?{QUERY}")
        get.assert_not_called()

    def test_401_is_not_retried_and_not_logged_with_token(self, caplog):
        with patch("requests.get", side_effect=_unauthorized) as get, \
                caplog.at_level(logging.DEBUG, logger="browser.session_cdp"):
            assert resolve_cdp_override(CDP_ROOT) == CDP_ROOT
        get.assert_called_once_with(VERSION_URL, timeout=10)
        assert TOKEN not in caplog.text


class TestProviderSession:
    def test_provider_returns_cdp_url_unchanged(self, monkeypatch):
        provider = browser_use_provider.BrowserUseBrowserProvider()
        response = Mock(ok=True, headers={"x-external-call-id": "call-1"})
        response.json.return_value = {"id": "bus_local_1", "cdpUrl": CDP_ROOT,
                                      "liveUrl": f"https://live.browser-use.example/b-123?{QUERY}"}
        monkeypatch.setattr(provider, "_get_config", lambda: {
            "api_key": "nous-token", "base_url": "https://browser-use-gateway.example", "managed_mode": True})
        monkeypatch.setattr(browser_use_provider.requests, "post", Mock(return_value=response))

        assert provider.create_session("task-1")["cdp_url"] == CDP_ROOT

    def test_session_stores_the_discovered_websocket_url(self, monkeypatch, _no_sessions):
        provider = Mock()
        provider.create_session.return_value = {"session_name": "s", "bb_session_id": "bus_local_1",
                                                "cdp_url": CDP_ROOT, "features": {"browser_use": True}}
        monkeypatch.setattr(bs_cdp, "get_cdp_override", lambda: "")
        monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: provider)

        with patch("requests.get", return_value=_version_response()) as get:
            info = bs.get_session_info("task-bu-token")

        assert info["cdp_url"] == WS_URL
        get.assert_called_once_with(VERSION_URL, timeout=10)


class TestHarnessHandoff:
    """The harness appends ``/json/version`` to ``BU_CDP_URL`` as a string, so a query-bearing discovery
    URL must never reach it; it gets the token-bearing WebSocket URL as ``BU_CDP_WS``."""

    def _provider_session(self, monkeypatch, cdp_url: str) -> None:
        class _BUProvider:
            name = "browser-use"

        monkeypatch.setattr(bs_cdp, "get_cdp_override", lambda: "")
        monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: _BUProvider())
        monkeypatch.setattr(bs, "get_session_info", lambda key: {"cdp_url": cdp_url})
        monkeypatch.setattr(bu_cli, "_read_browser_cfg", lambda: {"cloud_provider": "nous"})

    def test_resolved_websocket_url_exported_exactly(self, monkeypatch):
        self._provider_session(monkeypatch, WS_URL)
        env: dict = {}
        assert bu_cli._resolve_backend_cdp(env, "t1") is None
        assert env["BU_CDP_WS"] == WS_URL
        assert "BU_CDP_URL" not in env

    def test_unresolved_discovery_root_is_resolved_before_handoff(self, monkeypatch):
        self._provider_session(monkeypatch, CDP_ROOT)
        env: dict = {}
        with patch("requests.get", return_value=_version_response()) as get:
            assert bu_cli._resolve_backend_cdp(env, "t1") is None
        get.assert_called_once_with(VERSION_URL, timeout=10)
        assert env["BU_CDP_WS"] == WS_URL
        assert "BU_CDP_URL" not in env

    def test_discovery_401_refuses_handoff_without_leaking_token(self, monkeypatch, caplog):
        self._provider_session(monkeypatch, CDP_ROOT)
        env: dict = {}
        with patch("requests.get", side_effect=_unauthorized) as get, caplog.at_level(logging.DEBUG):
            err = bu_cli._resolve_backend_cdp(env, "t1")
        get.assert_called_once_with(VERSION_URL, timeout=10)
        assert err and TOKEN not in err
        assert "BU_CDP_URL" not in env and "BU_CDP_WS" not in env
        assert TOKEN not in caplog.text

    def test_plain_local_discovery_root_still_exported_as_url(self, monkeypatch):
        monkeypatch.setattr(bs_cdp, "get_cdp_override", lambda: "http://127.0.0.1:9222")
        env: dict = {}
        assert bu_cli._resolve_backend_cdp(env, "t1") is None
        assert env["BU_CDP_URL"] == "http://127.0.0.1:9222"


class _ClosingWebSocket:
    async def close(self):
        pass


def test_supervisor_dials_exact_url_on_connect_and_reconnect(monkeypatch, caplog):
    supervisor = bs_supervisor.CDPSupervisor(task_id="bu-token-reconnect", cdp_url=WS_URL)
    bs_supervisor.SUPERVISOR_REGISTRY._by_task[supervisor.task_id] = supervisor
    dialed: list[str] = []

    async def connect(url, **_kwargs):
        dialed.append(url)
        if len(dialed) == 1:
            return _ClosingWebSocket()
        raise ConnectionError(f"server rejected WebSocket connection to {url}: HTTP 401")

    async def _noop(*_a, **_k):
        pass

    real_sleep = asyncio.sleep

    async def fast_sleep(_delay):
        await real_sleep(0)

    monkeypatch.setattr(websockets, "connect", connect)
    monkeypatch.setattr(supervisor, "_attach_initial_page", _noop)
    monkeypatch.setattr(supervisor, "_read_loop", _noop)
    monkeypatch.setattr(bs_supervisor.asyncio, "sleep", fast_sleep)
    try:
        with caplog.at_level(logging.DEBUG, logger="browser.supervisor"):
            asyncio.run(asyncio.wait_for(supervisor._run(), timeout=2.0))
    finally:
        bs_supervisor.SUPERVISOR_REGISTRY._pop(supervisor.task_id)

    assert len(dialed) >= 2
    assert set(dialed) == {WS_URL}
    assert TOKEN not in caplog.text
