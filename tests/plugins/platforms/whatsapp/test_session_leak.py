"""Regression tests for aiohttp ClientSession cleanup on WhatsApp bridge failures.

When bridge adoption or startup creates a ClientSession and the following
poll-task setup fails, or startup raises after the session exists, the session
must be closed and cleared so it is not orphaned.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig


class _FakeSession:
    def __init__(self):
        self.closed = False
        self.close = AsyncMock(side_effect=self._close)

    async def _close(self):
        self.closed = True


def _make_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    return WhatsAppAdapter(
        PlatformConfig(
            enabled=True,
            extra={"bridge_port": 19876, "session_path": str(tmp_path / "session")},
        )
    )


class TestWhatsAppExistingBridgeSessionCleanup:
    """The existing-bridge adoption path must close the session if poll-task
    creation fails after the ClientSession was constructed."""

    @pytest.mark.asyncio
    async def test_poll_task_failure_closes_session(self, tmp_path, monkeypatch):
        from plugins.platforms.whatsapp import adapter as wa

        adapter = _make_adapter(tmp_path, monkeypatch)
        adapter._bridge_token = "t" * 43
        bridge = Path(adapter._bridge_script)
        health = {
            "status": "connected",
            "scriptHash": wa._bridge_source_hash(bridge),
            "sendReadReceipts": adapter._send_read_receipts,
        }
        adapter._probe_bridge_health = AsyncMock(return_value=(True, health))
        adapter._adopted_config_matches = MagicMock(return_value=True)
        adapter._apply_session_health = MagicMock()
        adapter._mark_connected = MagicMock()
        adapter._wire_plugin_handlers = MagicMock()

        fake_session = _FakeSession()
        # _attach_to_bridge calls asyncio.create_task to start the poll loop;
        # make that raise after the session has been created. Stub out the
        # coroutine factory so the failure does not leave an unawaited coroutine.
        adapter._poll_messages = MagicMock(return_value=object())
        fake_asyncio = SimpleNamespace(
            create_task=MagicMock(side_effect=RuntimeError("poll task failed"))
        )
        monkeypatch.setattr(wa, "asyncio", fake_asyncio)

        with patch("aiohttp.ClientSession", return_value=fake_session):
            adopted = await adapter._reuse_running_bridge(bridge)

        assert adopted is False
        fake_session.close.assert_awaited_once()
        assert fake_session.closed is True
        assert adapter._http_session is None
        assert adapter._poll_task is None


class TestWhatsAppNewBridgeSessionCleanup:
    """connect() must close a session created during startup when a later
    startup step raises."""

    @pytest.mark.asyncio
    async def test_bridge_startup_failure_closes_session(self, tmp_path, monkeypatch):
        from plugins.platforms.whatsapp import adapter as wa

        adapter = _make_adapter(tmp_path, monkeypatch)
        fake_session = _FakeSession()

        def attach_then_fail(_process):
            adapter._http_session = fake_session
            raise RuntimeError("startup failed after attach")

        adapter._attach_to_bridge = attach_then_fail
        adapter._preflight = lambda: True
        adapter._acquire_platform_lock = MagicMock(return_value=True)
        adapter._release_platform_lock = MagicMock()
        adapter._register_lid_mapping_dir = MagicMock()
        adapter._ensure_bridge_deps = lambda *a, **k: True
        adapter._mint_bridge_token = AsyncMock(return_value="t" * 43)
        adapter._reuse_running_bridge = AsyncMock(return_value=False)
        adapter._wait_bridge_port_free = AsyncMock(return_value=True)
        adapter._wait_for_bridge = AsyncMock(return_value=True)
        adapter._bridge_env = MagicMock(return_value={})

        fake_proc = MagicMock(pid=12345)
        monkeypatch.setattr(wa, "find_node_executable", lambda _name: "/pm/node")
        monkeypatch.setattr(wa, "ensure_private_store", lambda *a, **k: 0)
        monkeypatch.setattr(wa, "_tighten_bridge_log", lambda *a, **k: None)
        monkeypatch.setattr(wa, "_kill_stale_bridge_by_pidfile", lambda *a, **k: None)
        monkeypatch.setattr(wa, "_kill_port_process", lambda *a, **k: None)
        monkeypatch.setattr(wa, "_open_bridge_log", lambda *a, **k: MagicMock())
        monkeypatch.setattr(wa, "_spawn_bridge_process", lambda *a, **k: fake_proc)
        monkeypatch.setattr(wa, "_write_bridge_pidfile", lambda *a, **k: None)
        monkeypatch.setattr(wa, "_write_bridge_fingerprint", lambda *a, **k: None)

        result = await adapter.connect()

        assert result is False
        fake_session.close.assert_awaited_once()
        assert fake_session.closed is True
        assert adapter._http_session is None
