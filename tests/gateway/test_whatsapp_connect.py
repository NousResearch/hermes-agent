"""Tests for WhatsApp connect() error handling.

Regression tests for two bugs in WhatsAppAdapter.connect():

1. Uninitialized ``data`` variable: when ``resp.json()`` raised after the
   health endpoint returned HTTP 200, ``http_ready`` was set to True but
   ``data`` was never assigned.  The subsequent ``data.get("status")``
   check raised ``NameError``.

2. Bridge log file handle leaked on error paths: the file was opened before
   the health-check loop but never closed when ``connect()`` returned False.
   Repeated connection failures accumulated open file descriptors.
"""

import asyncio
import signal
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform
from gateway.platforms.base import SendResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _pm_node(monkeypatch, tmp_path):
    """Stand-in for PM's Node/npm; the user's PATH copy is never picked up."""
    from plugins.platforms.whatsapp import adapter as whatsapp_adapter
    npm = tmp_path / ("npm.cmd" if sys.platform == "win32" else "npm")
    npm.write_text("", encoding="utf-8")
    npm.chmod(0o755)
    monkeypatch.setattr(whatsapp_adapter, "find_node_executable", lambda name: f"/pm/{name}")
    monkeypatch.setattr(whatsapp_adapter, "with_hermes_node_path", lambda env=None, **kwargs: dict(env or {}, PATH=str(tmp_path)))
    monkeypatch.setattr("pm.npm_command", lambda env=None, **kwargs: (str(npm), dict(env or {}, PATH=str(tmp_path))))


def _make_adapter():
    """Create a WhatsAppAdapter with test attributes (bypass __init__)."""
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    adapter = WhatsAppAdapter.__new__(WhatsAppAdapter)
    adapter.platform = Platform.WHATSAPP
    adapter.config = MagicMock()
    adapter._bridge_port = 19876
    adapter._bridge_script = "/tmp/test-bridge.js"
    adapter._session_path = Path("/tmp/test-wa-session")
    adapter._profile_home = adapter._session_path.parent  # mirror __init__
    adapter._bridge_log_fh = None
    adapter._bridge_log = None
    adapter._bridge_process = None
    adapter._reply_prefix = None
    adapter._web_version_pin = None
    adapter._send_read_receipts = False
    adapter._dm_policy = adapter._group_policy = "pairing"
    adapter._allow_from = adapter._group_allow_from = set()
    adapter._running = False
    adapter._message_handler = None
    adapter._fatal_error_code = None
    adapter._fatal_error_message = None
    adapter._fatal_error_retryable = True
    adapter._fatal_error_handler = None
    adapter._active_sessions = {}
    adapter._pending_messages = {}
    adapter._background_tasks = set()
    adapter._auto_tts_disabled_chats = set()
    adapter._message_queue = asyncio.Queue()
    adapter._http_session = None
    return adapter


def _connect_patches(mock_proc, mock_fh):
    """Return common patches needed to reach the health-check loop."""
    base = [
        patch("plugins.platforms.whatsapp.adapter.check_whatsapp_requirements", return_value=True),
        patch.object(Path, "exists", return_value=True),
        patch.object(Path, "mkdir", return_value=None),
        patch("plugins.platforms.whatsapp.adapter.WhatsAppAdapter._ensure_bridge_deps", return_value=True),
        patch("plugins.platforms.whatsapp.adapter.spawn_owned", return_value=mock_proc),
        patch("builtins.open", return_value=mock_fh),
        patch("plugins.platforms.whatsapp.adapter._load_or_create_bridge_token", return_value="t" * 43),
        patch("plugins.platforms.whatsapp.adapter.asyncio.sleep", new_callable=AsyncMock),
        patch("plugins.platforms.whatsapp.adapter.asyncio.create_task"),
    ]
    return base


# ---------------------------------------------------------------------------
# _close_bridge_log() unit tests
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# data variable initialization
# ---------------------------------------------------------------------------

class TestDataInitialized:
    """Verify an unparseable health response cannot leave polling state unbound."""

    @pytest.mark.asyncio
    async def test_no_name_error_when_json_always_fails(self):
        """HTTP 200 sets http_ready but json() always raises.

        Without the fix, ``data`` was never assigned and the Phase 2 check
        ``data.get("status")`` raised NameError.  With ``data = {}``, the
        check evaluates to ``None != "connected"`` and Phase 2 runs normally.
        """
        adapter = _make_adapter()

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None  # bridge stays alive

        adapter._bridge_process = mock_proc

        # _probe_bridge_health normalizes an unparseable HTTP 200 body to
        # (True, None). Exercise the polling contract without requiring the
        # optional messaging transport in the base test environment.
        with patch.object(
            adapter,
            "_probe_bridge_health",
            new_callable=AsyncMock,
            return_value=(True, None),
        ), patch(
            "plugins.platforms.whatsapp.adapter.asyncio.sleep",
            new_callable=AsyncMock,
        ):
            result = await adapter._wait_for_bridge()

        # The bridge HTTP server is up, so timeout uses the warn-and-proceed path.
        assert result is True


# ---------------------------------------------------------------------------
# File handle cleanup on error paths
# ---------------------------------------------------------------------------

class TestFileHandleClosedOnError:
    """Verify the bridge log file handle is closed on every failure path."""

    @pytest.mark.asyncio
    async def test_closed_when_bridge_dies_phase1(self):
        """Bridge process exits during Phase 1 health-check loop."""
        adapter = _make_adapter()

        mock_proc = MagicMock()
        mock_proc.poll.return_value = 1  # dead immediately
        mock_proc.returncode = 1

        mock_fh = MagicMock()
        patches = _connect_patches(mock_proc, mock_fh)

        with patches[0], patches[1], patches[2], patches[3], patches[4], \
             patches[5], patches[6], patches[7], patches[8]:
            result = await adapter.connect()

        assert result is False
        mock_fh.close.assert_called_once()
        assert adapter._bridge_log_fh is None


class TestBridgeTokenOffLoop:
    @pytest.mark.asyncio
    async def test_token_minting_never_blocks_the_event_loop(self):
        """Minting reads, writes and fsyncs the token file; on the loop thread that disk wait would stall
        every other platform on the gateway."""
        adapter = _make_adapter()
        mock_proc = MagicMock()
        mock_proc.poll.return_value = 1
        mock_proc.returncode = 1
        on_loop = []

        def mint(session_path, *, rotate=False):
            try:
                asyncio.get_running_loop()
                on_loop.append(True)
            except RuntimeError:
                on_loop.append(False)
            return "t" * 43

        patches = _connect_patches(mock_proc, MagicMock())
        patches[6] = patch("plugins.platforms.whatsapp.adapter._load_or_create_bridge_token", side_effect=mint)
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
             patches[5], patches[6], patches[7], patches[8]:
            await adapter.connect()

        assert len(on_loop) == 2 and not any(on_loop), on_loop  # first use, then the per-spawn rotation


    @pytest.mark.asyncio
    async def test_cancel_during_rotation_retains_session_lock_until_worker_finishes(self):
        """A cancelled rotation must not overwrite a successor bridge token after giving up ownership."""
        from threading import Event

        adapter = _make_adapter()
        mock_proc = MagicMock()
        mock_proc.poll.return_value = 1
        mock_proc.returncode = 1
        rotate_started = Event()
        finish_rotate = Event()
        rotate_finished = Event()

        def mint(session_path, *, rotate=False):
            if rotate:
                rotate_started.set()
                try:
                    assert finish_rotate.wait(timeout=5), "blocked token rotation was never released"
                finally:
                    rotate_finished.set()
            return "t" * 43

        patches = _connect_patches(mock_proc, MagicMock())
        patches[6] = patch("plugins.platforms.whatsapp.adapter._load_or_create_bridge_token", side_effect=mint)
        with patch.object(adapter, "_acquire_platform_lock", return_value=True), \
             patch.object(adapter, "_release_platform_lock") as release, \
             patches[0], patches[1], patches[2], patches[3], patches[4], \
             patches[5], patches[6], patches[7], patches[8]:
            task = asyncio.get_running_loop().create_task(adapter.connect())
            try:
                assert await asyncio.to_thread(rotate_started.wait, 3), "token rotation never started"
                task.cancel()
                await asyncio.wait({task}, timeout=0.1)
                assert not release.called, "cancelled connect released session lock during token write"
            finally:
                finish_rotate.set()
                if not task.done():
                    with pytest.raises(asyncio.CancelledError):
                        await task
                assert await asyncio.to_thread(rotate_finished.wait, 3)
            release.assert_called_once()


class TestConnectCleanup:
    """Verify failure paths release the scoped session lock."""

    @pytest.mark.asyncio
    async def test_releases_lock_when_npm_install_fails(self, tmp_path):
        adapter = _make_adapter()
        adapter._bridge_script = str(tmp_path / "bridge.js")

        def _path_exists(path_obj):
            return not str(path_obj).endswith("node_modules")

        install_result = MagicMock(returncode=1, stderr="install failed")

        with patch("plugins.platforms.whatsapp.adapter.check_whatsapp_requirements", return_value=True), \
             patch.object(Path, "exists", autospec=True, side_effect=_path_exists), \
             patch("subprocess.run", return_value=install_result), \
             patch("gateway.status.acquire_scoped_lock", return_value=(True, None)), \
             patch("gateway.status_scoped_locks.release_scoped_lock") as mock_release:
            result = await adapter.connect()

        assert result is False
        assert adapter.fatal_error_code == "whatsapp_npm_install_failed"
        assert adapter.fatal_error_retryable is False
        mock_release.assert_called_once_with("whatsapp-session", str(adapter._session_path))
        assert adapter._platform_lock_identity is None


class TestBridgeRuntimeFailure:
    """Verify runtime bridge death is surfaced as a fatal adapter error."""

    @pytest.mark.asyncio
    async def test_send_marks_retryable_fatal_when_managed_bridge_exits(self):
        adapter = _make_adapter()
        fatal_handler = AsyncMock()
        adapter.set_fatal_error_handler(fatal_handler)
        adapter._running = True
        adapter._http_session = MagicMock()  # Persistent session active
        mock_fh = MagicMock()
        adapter._bridge_log_fh = mock_fh

        mock_proc = MagicMock()
        mock_proc.poll.return_value = 7
        adapter._bridge_process = mock_proc

        result = await adapter.send("chat-123", "hello")

        assert result.success is False
        assert adapter.fatal_error_code == "whatsapp_bridge_exited"
        assert adapter.fatal_error_retryable is True
        fatal_handler.assert_awaited_once()
        mock_fh.close.assert_called_once()
        assert adapter._bridge_log_fh is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("returncode", [-15, -2], ids=["sigterm", "sigint"])
    async def test_signal_exit_during_gateway_signal_shutdown_is_not_fatal(self, returncode):
        """A -15/-2 bridge exit races the stop flow: the signal handler flags the runner
        long before disconnect() flips ``_shutting_down`` (#127047)."""
        from types import SimpleNamespace

        adapter = _make_adapter()
        fatal_handler = AsyncMock()
        adapter.set_fatal_error_handler(fatal_handler)
        adapter._running = True
        adapter._shutting_down = False  # disconnect() has NOT run yet — this is the race
        adapter.gateway_runner = SimpleNamespace(_stop_requested_by_signal=True)
        adapter._bridge_log_fh = MagicMock()

        mock_proc = MagicMock()
        mock_proc.poll.return_value = returncode
        adapter._bridge_process = mock_proc

        assert await adapter._check_managed_bridge_exit() is None
        assert adapter.fatal_error_code is None
        fatal_handler.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_sigterm_exit_without_gateway_shutdown_stays_fatal(self):
        """The runner flag must not mask a genuine crash: a bridge SIGTERMed while the
        gateway keeps running still queues the retryable reconnect."""
        from types import SimpleNamespace

        adapter = _make_adapter()
        fatal_handler = AsyncMock()
        adapter.set_fatal_error_handler(fatal_handler)
        adapter._running = True
        adapter._shutting_down = False
        adapter.gateway_runner = SimpleNamespace(_stop_requested_by_signal=False)
        adapter._bridge_log_fh = MagicMock()

        mock_proc = MagicMock()
        mock_proc.poll.return_value = -15
        adapter._bridge_process = mock_proc

        assert await adapter._check_managed_bridge_exit() is not None
        assert adapter.fatal_error_code == "whatsapp_bridge_exited"
        assert adapter.fatal_error_retryable is True
        fatal_handler.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_send_normalizes_bare_phone_numbers_to_jid(self):
        """A bare phone target (with or without +) becomes a full JID.

        Baileys' jidDecode crashes on a bare number (#8637); the adapter
        must rewrite it to ``<digits>@s.whatsapp.net`` before the bridge
        call. Regression guard for that crash.
        """
        adapter = _make_adapter()
        adapter._running = True
        adapter._bridge_process = None  # unmanaged bridge — skip exit check

        adapter._http_session = MagicMock()

        with patch.object(
            adapter,
            "_post_bridge_message",
            new_callable=AsyncMock,
            return_value=SendResult(success=True, message_id="msg-1"),
        ) as mock_post:
            result = await adapter.send("+15551234567", "hello")

        assert result.success is True
        mock_post.assert_awaited_once_with(
            "send",
            {"chatId": "15551234567@s.whatsapp.net", "message": "hello"},
            timeout=30,
        )


    @pytest.mark.asyncio
    async def test_closed_when_bridge_dies_phase2(self):
        """Bridge alive during Phase 1 but dies during Phase 2."""
        adapter = _make_adapter()

        # Phase 1 (15 iterations): alive.  Phase 2 (iteration 16): dead.
        call_count = [0]

        def poll_side_effect():
            call_count[0] += 1
            return None if call_count[0] <= 15 else 1

        mock_proc = MagicMock()
        mock_proc.poll.side_effect = poll_side_effect
        mock_proc.returncode = 1

        mock_fh = MagicMock()
        adapter._bridge_process = mock_proc
        adapter._bridge_log_fh = mock_fh

        # A healthy HTTP endpoint with status != connected exhausts Phase 1.
        # The managed bridge then dies on the first Phase 2 poll.
        with patch.object(
            adapter,
            "_probe_bridge_health",
            new_callable=AsyncMock,
            return_value=(True, {"status": "disconnected"}),
        ), patch(
            "plugins.platforms.whatsapp.adapter.asyncio.sleep",
            new_callable=AsyncMock,
        ):
            result = await adapter._wait_for_bridge()

        assert result is False
        mock_fh.close.assert_called_once()
        assert adapter._bridge_log_fh is None


# ---------------------------------------------------------------------------
# _kill_port_process() cross-platform tests
# ---------------------------------------------------------------------------

class TestKillPortProcess:
    """Verify _kill_port_process uses platform-appropriate commands."""

    @pytest.mark.platforms("windows")
    def test_uses_netstat_and_taskkill_on_windows(self):
        """``platforms("windows")``: netstat/taskkill are Windows binaries. The old
        ``_IS_WINDOWS`` patch selected this branch on Linux, where neither
        exists, so the mocked argv was the only thing under test."""
        from plugins.platforms.whatsapp.adapter import _kill_port_process

        netstat_output = (
            "  Proto  Local Address          Foreign Address        State           PID\n"
            "  TCP    0.0.0.0:3000           0.0.0.0:0              LISTENING       12345\n"
            "  TCP    0.0.0.0:3001           0.0.0.0:0              LISTENING       99999\n"
        )
        mock_netstat = MagicMock(stdout=netstat_output)
        mock_taskkill = MagicMock()

        def run_side_effect(cmd, **kwargs):
            if cmd[0] == "netstat":
                return mock_netstat
            if cmd[0] == "taskkill":
                return mock_taskkill
            return MagicMock()

        with patch("plugins.platforms.whatsapp.adapter.subprocess.run", side_effect=run_side_effect) as mock_run, \
             patch("plugins.platforms.whatsapp.adapter._pid_looks_like_node_bridge",
                   return_value=True):
            _kill_port_process(3000)

        # netstat called
        assert any(
            call.args[0][0] == "netstat" for call in mock_run.call_args_list
        )
        # taskkill called with correct PID
        assert any(
            call.args[0] == ["taskkill", "/PID", "12345", "/F"]
            for call in mock_run.call_args_list
        )

    @pytest.mark.platforms("windows")
    def test_windows_refuses_taskkill_on_non_bridge_pid(self):
        """#89614 class: the netstat-scanned PID is a bare number — if the
        live process is not a node bridge, taskkill must never fire."""
        from plugins.platforms.whatsapp.adapter import _kill_port_process

        netstat_output = (
            "  Proto  Local Address          Foreign Address        State           PID\n"
            "  TCP    0.0.0.0:3000           0.0.0.0:0              LISTENING       12345\n"
        )

        def run_side_effect(cmd, **kwargs):
            if cmd[0] == "netstat":
                return MagicMock(stdout=netstat_output)
            return MagicMock()

        with patch("plugins.platforms.whatsapp.adapter.subprocess.run", side_effect=run_side_effect) as mock_run, \
             patch("plugins.platforms.whatsapp.adapter._pid_looks_like_node_bridge",
                   return_value=False):
            _kill_port_process(3000)

        assert not any(
            call.args[0][0] == "taskkill" for call in mock_run.call_args_list
        )


    @pytest.mark.platforms("linux")
    def test_kills_only_listeners_on_linux(self):
        """POSIX path SIGTERMs only LISTENer PIDs (never clients) — the #43846 fix.

        Replaces the old fuser-based test: ``fuser``/bare ``lsof -i`` also
        matched client sockets sharing the port number, which closed unrelated
        processes (a browser tab on the same port). The implementation now
        resolves listeners via ``_listener_pids_on_port`` and signals only those.

        ``platforms("linux")``: asserts the POSIX ``os.kill``/SIGTERM path, which is
        genuinely selected here without patching ``_IS_WINDOWS``.
        """
        from plugins.platforms.whatsapp import adapter as wa

        kills = []
        with patch("plugins.platforms.whatsapp.adapter._listener_pids_on_port",
                   return_value=[55555]) as mock_listeners, \
             patch("plugins.platforms.whatsapp.adapter._pid_looks_like_node_bridge",
                   return_value=True), \
             patch("plugins.platforms.whatsapp.adapter.os.kill",
                   side_effect=lambda pid, sig: kills.append((pid, sig))):
            wa._kill_port_process(3000)

        mock_listeners.assert_called_once_with(3000)
        assert kills == [(55555, signal.SIGTERM)]

    @pytest.mark.platforms("linux")
    def test_non_bridge_listener_is_never_killed(self):
        """#89614 class: a listener that is not a node bridge is refused."""
        from plugins.platforms.whatsapp import adapter as wa

        kills = []
        with patch("plugins.platforms.whatsapp.adapter._listener_pids_on_port",
                   return_value=[55555]), \
             patch("plugins.platforms.whatsapp.adapter._pid_looks_like_node_bridge",
                   return_value=False), \
             patch("plugins.platforms.whatsapp.adapter.os.kill",
                   side_effect=lambda pid, sig: kills.append((pid, sig))):
            wa._kill_port_process(3000)

        assert kills == []


# ---------------------------------------------------------------------------
# Persistent HTTP session lifecycle
# ---------------------------------------------------------------------------

class TestHttpSessionLifecycle:
    """Verify persistent aiohttp.ClientSession is created and cleaned up."""

    @pytest.mark.asyncio
    @pytest.mark.platforms("windows")
    async def test_disconnect_uses_taskkill_tree_on_windows(self):
        """Windows disconnect should target the bridge process tree, not just the parent PID.

        ``platforms("windows")``: ``taskkill /T`` is the Windows tree-kill primitive;
        on Linux the branch was reachable only by faking ``_IS_WINDOWS``.
        """
        adapter = _make_adapter()
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_proc.poll.side_effect = [0]
        adapter._bridge_process = mock_proc
        adapter._poll_task = None
        adapter._http_session = None
        adapter._running = True
        adapter._session_lock_identity = None

        with patch("plugins.platforms.whatsapp.adapter.subprocess.run", return_value=MagicMock(returncode=0)) as mock_run, \
             patch("plugins.platforms.whatsapp.adapter.asyncio.sleep", new_callable=AsyncMock):
            await adapter.disconnect()

        mock_run.assert_called_once()
        assert mock_run.call_args.args[0] == ["taskkill", "/PID", "12345", "/T"]
        mock_proc.terminate.assert_not_called()
        mock_proc.kill.assert_not_called()

    @pytest.mark.asyncio
    async def test_session_closed_on_disconnect(self):
        """disconnect() should close self._http_session."""
        adapter = _make_adapter()
        mock_session = AsyncMock()
        mock_session.closed = False
        adapter._http_session = mock_session
        adapter._poll_task = None
        adapter._bridge_process = None
        adapter._running = True
        adapter._session_lock_identity = None

        await adapter.disconnect()

        mock_session.close.assert_called_once()
        assert adapter._http_session is None


# ---------------------------------------------------------------------------
# Pre-flight: refuse to start the bridge when creds.json is missing
# ---------------------------------------------------------------------------


class TestNoCredsPreflight:
    """Verify ``connect()`` fast-fails as non-retryable when WhatsApp is
    enabled but the user never finished pairing (no ``creds.json``).

    Without this guard, every gateway boot:
      • spawned the bridge subprocess (npm install if needed)
      • waited 30s for status:connected (never happens without creds)
      • queued WhatsApp for indefinite retries that would just repeat
    With the guard, ``connect()`` returns False immediately with a
    non-retryable fatal error so the reconnect watcher drops the platform
    and the gateway gets a single clear log line telling the user to run
    ``hermes whatsapp``.
    """


    @pytest.mark.asyncio
    async def test_connect_proceeds_when_creds_present(self, tmp_path):
        """When creds.json exists, the preflight check is bypassed and
        connect() proceeds to the bridge bootstrap path. We don't fully
        simulate the bridge here — we just verify no fast-fail occurs.
        """
        from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

        adapter = WhatsAppAdapter.__new__(WhatsAppAdapter)
        adapter.platform = Platform.WHATSAPP
        adapter.config = MagicMock()
        adapter._bridge_port = 19877
        adapter._web_version_pin = None
        bridge = tmp_path / "bridge.js"
        bridge.write_text("// stub", encoding="utf-8")
        adapter._bridge_script = str(bridge)
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        (session_dir / "creds.json").write_text("{}", encoding="utf-8")
        adapter._session_path = session_dir
        adapter._bridge_log_fh = None
        adapter._fatal_error_code = None
        adapter._fatal_error_message = None
        adapter._fatal_error_retryable = True
        # Stub _acquire_platform_lock to return False so connect() exits
        # cleanly *after* the preflight, without spawning subprocesses.
        adapter._acquire_platform_lock = MagicMock(return_value=False)

        with patch(
            "plugins.platforms.whatsapp.adapter.check_whatsapp_requirements",
            return_value=True,
        ):
            result = await adapter.connect()

        # Preflight passed — exits because we faked lock acquisition,
        # but the fatal-error code is NOT the "not paired" one.
        assert result is False
        assert adapter._fatal_error_code != "whatsapp_not_paired"


class TestNamedConnectFailures:
    """A failed connect names its cause; an unnamed False loops forever as an unclassified failure (#126358)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("aiohttp_module, lazy_allowed, cause, retryable", [
        (None, False, "lazy installs are disabled", False),
        # Installed but this process could not adopt it: final would exit the gateway 78 instead of restarting.
        (None, True, "sms installed; restart Hermes to activate it", True),
        (types.ModuleType("aiohttp"), True, "incomplete install", False),  # a shadowing aiohttp.py has no __path__
    ])
    async def test_missing_aiohttp_is_named_and_final_only_when_pm_cannot_install(
            self, aiohttp_module, lazy_allowed, cause, retryable):
        from pm.package import InstallError

        adapter = _make_adapter()
        adapter._acquire_platform_lock = MagicMock(return_value=False)
        ensure_import = MagicMock(side_effect=InstallError("venv", cause))
        with patch("plugins.platforms.whatsapp.adapter.check_whatsapp_requirements", return_value=True), \
             patch.object(Path, "exists", return_value=True), patch.dict(sys.modules, {"aiohttp": aiohttp_module}), \
             patch("pm.extras.ensure_import", ensure_import), \
             patch("pm.install.lazy_installs_allowed", return_value=lazy_allowed), \
             patch("pm.environments.running_from_selected_environment", return_value=True):
            assert await adapter.connect() is False

        assert ensure_import.call_count == (aiohttp_module is None)
        adapter._acquire_platform_lock.assert_not_called()  # bridge never started
        assert adapter.fatal_error_code == "whatsapp_aiohttp_missing"
        assert adapter.fatal_error_retryable is retryable
        assert cause in adapter.fatal_error_message

    @pytest.mark.asyncio
    async def test_bridge_http_timeout_is_a_named_retryable_failure(self):
        adapter = _make_adapter()
        adapter._bridge_process = MagicMock(**{"poll.return_value": None})
        with patch.object(adapter, "_probe_bridge_health", new_callable=AsyncMock, side_effect=OSError("refused")), \
             patch("plugins.platforms.whatsapp.adapter.asyncio.sleep", new_callable=AsyncMock):
            assert await adapter._wait_for_bridge() is False

        assert adapter.fatal_error_code == "whatsapp_bridge_timeout"
        assert adapter.fatal_error_retryable is True


@pytest.mark.asyncio
@pytest.mark.parametrize("passkey", [True, False])
@pytest.mark.parametrize("startup", [True, False])
async def test_passkey_required_stops_retries_at_startup_and_during_polling(passkey, startup):
    from plugins.platforms.whatsapp.adapter import PASSKEY_REQUIRED_EXIT

    # bridge.passkey.test.mjs asserts the bridge really exits 78 on a gateway-mode passkey challenge.
    assert PASSKEY_REQUIRED_EXIT == 78
    returncode, retryable = (PASSKEY_REQUIRED_EXIT, False) if passkey else (1, True)
    adapter = _make_adapter()
    adapter._bridge_process = MagicMock(returncode=returncode, **{"poll.return_value": returncode})
    adapter._notify_fatal_error = AsyncMock()
    if startup:
        with patch("plugins.platforms.whatsapp.adapter.asyncio.sleep", new_callable=AsyncMock):
            assert await adapter._wait_for_bridge() is False
    else:
        assert await adapter._check_managed_bridge_exit()
        adapter._notify_fatal_error.assert_awaited_once()
    assert adapter.fatal_error_retryable is retryable
    assert adapter.fatal_error_code == ("whatsapp_bridge_exited" if retryable else "whatsapp_passkey_required")
    if not retryable:
        assert "hermes whatsapp --passkey-browser" in adapter.fatal_error_message


# ---------------------------------------------------------------------------
# Reconnect fast path: reuse a live bridge instead of full cold start (#80094)
# ---------------------------------------------------------------------------

class TestReconnectFastPath:
    """Exercise session ownership and the real HTTP health handshake."""

    @pytest.fixture
    def live_bridge(self, tmp_path, monkeypatch):
        from aiohttp import web
        from gateway.config import PlatformConfig
        from plugins.platforms.whatsapp import adapter as whatsapp

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
        bridge = tmp_path / "bridge.js"
        bridge.write_text("// bridge identity v1\n", encoding="utf-8")
        (tmp_path / "bridge_auth.js").write_text("// auth v1\n", encoding="utf-8")
        (tmp_path / "package.json").write_text('{"name":"test-bridge"}\n', encoding="utf-8")
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        (session_dir / "creds.json").write_text("{}", encoding="utf-8")
        token = whatsapp._load_or_create_bridge_token(session_dir)
        adapter = whatsapp.WhatsAppAdapter(PlatformConfig(extra={
            "bridge_script": str(bridge), "session_path": str(session_dir),
        }))
        adapter._bridge_token = token
        whatsapp._write_bridge_fingerprint(
            session_dir,
            whatsapp._bridge_config_fingerprint(adapter._bridge_env(), adapter._bridge_package_hash()),
        )
        adapter._bridge_token = ""  # verify reconnect loads the persisted token before probing
        events = []
        monkeypatch.setattr(whatsapp, "check_whatsapp_requirements", lambda: True)
        # Isolate machine-global lock files and the external npm boundary only.
        def acquire(scope, identity, *, metadata=None):
            events.append("lock")
            return True, None
        monkeypatch.setattr("gateway.status.acquire_scoped_lock", acquire)
        monkeypatch.setattr("gateway.status_scoped_locks.release_scoped_lock", lambda scope, identity: events.append("unlock"))
        monkeypatch.setattr(adapter, "_ensure_bridge_deps", lambda directory: events.append("npm") or False)
        app = web.Application()
        async def auth_proof(request):
            assert events[0] == "lock"
            challenge = request.headers.get("X-Hermes-Bridge-Challenge", "")
            return web.json_response({"authProof": whatsapp._bridge_auth_proof(token, challenge)})
        async def health(request):
            assert events[0] == "lock"
            assert request.headers.get("Authorization") == f"Bearer {token}"
            events.append("health")
            return web.json_response({
                "status": "connected", "scriptHash": whatsapp._bridge_source_hash(bridge),
                "sendReadReceipts": False, "session": str(session_dir),
            })
        async def messages(request):
            return web.json_response([])
        app.router.add_get("/auth-proof", auth_proof)
        app.router.add_get("/health", health)
        app.router.add_get("/messages", messages)
        app["auth_proof_handler"] = auth_proof
        return adapter, app, events

    @pytest.mark.asyncio
    @pytest.mark.parametrize("install_fails", [False, True], ids=["installed", "refused"])
    async def test_preflight_prepares_missing_node_off_event_loop(self, live_bridge, monkeypatch, install_fails):
        import threading
        import pm
        from plugins.platforms.whatsapp import adapter as whatsapp

        adapter, _, _ = live_bridge
        prepared = []
        monkeypatch.setattr(whatsapp, "find_node_executable", lambda name: None)
        def ensure(name):
            assert threading.current_thread() is not threading.main_thread()
            prepared.append(name)
            if install_fails:
                raise pm.InstallError(name, "installation refused")
        monkeypatch.setattr(pm, "ensure", ensure)

        assert await asyncio.to_thread(adapter._preflight) is not install_fails
        assert prepared == ["node"]
        if install_fails:
            assert adapter.fatal_error_code == "whatsapp_node_missing"
            assert adapter.fatal_error_retryable is False
            assert "installation refused" in adapter.fatal_error_message
        else:
            assert adapter.fatal_error_code is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("port_was_free", [False, True])
    async def test_secondary_reconnect_never_probes_unowned_bridge(self, live_bridge, monkeypatch, port_was_free):
        from aiohttp import web
        from plugins.platforms.whatsapp import bridge_ownership

        adapter, app, events = live_bridge
        adapter._runtime_status_platform_key = "whatsapp:secondary"
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            adapter.config.extra["bridge_port"] = runner.addresses[0][1]
            if port_was_free:
                # Another listener can bind after allocation checks an unbound port.
                monkeypatch.setattr(bridge_ownership, "port_is_free", lambda port: True)
            assert await adapter.connect(is_reconnect=True) is False
            assert events == (["lock", "npm", "unlock"] if port_was_free else [])
            assert adapter._running is False
            assert adapter._http_session is None
        finally:
            await adapter.disconnect()
            await runner.cleanup()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("lock_allowed", [True, False])
    async def test_is_reconnect_reuses_live_bridge(self, live_bridge, monkeypatch, lock_allowed):
        from aiohttp import web

        adapter, app, events = live_bridge
        if not lock_allowed:
            def refuse(scope, identity, *, metadata=None):
                events.append("lock")
                return False, {}
            monkeypatch.setattr("gateway.status.acquire_scoped_lock", refuse)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            adapter._bridge_port = runner.addresses[0][1]
            assert await adapter.connect(is_reconnect=True) is lock_allowed
            assert events == (["lock", "health"] if lock_allowed else ["lock"])
            assert adapter._running is lock_allowed
            if lock_allowed:
                assert adapter._bridge_process is None
                assert adapter._bridge_token != ""
                assert adapter._http_session is not None
                assert adapter._poll_task is not None
        finally:
            await adapter.disconnect()
            await runner.cleanup()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("change", ["script", "receipts", "disconnected", "http", "json", "dead", "cold"])
    async def test_is_reconnect_falls_through_when_bridge_not_running(self, live_bridge, change):
        from aiohttp import web

        adapter, app, events = live_bridge
        auth_proof = app["auth_proof_handler"]
        if change == "script":
            # The server keeps the old identity while the local file changes.
            async def health(request):
                events.append("health")
                return web.json_response({"status": "connected", "scriptHash": "stale", "sendReadReceipts": False})
            app = web.Application()
            app.router.add_get("/auth-proof", auth_proof)
            app.router.add_get("/health", health)
        elif change == "receipts":
            adapter._send_read_receipts = True
        elif change in {"disconnected", "http", "json"}:
            async def health(request):
                events.append("health")
                return (web.Response(text="not json") if change == "json" else
                        web.json_response({"status": "connecting"}, status=503 if change == "http" else 200))
            app = web.Application()
            app.router.add_get("/auth-proof", auth_proof)
            app.router.add_get("/health", health)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            adapter._bridge_port = runner.addresses[0][1]
            if change == "dead":
                await runner.cleanup()
            assert await adapter.connect(is_reconnect=change != "cold") is False
            assert events == (["lock", "npm", "unlock"] if change in {"cold", "dead"} else
                              ["lock", "health", "npm", "unlock"])
            assert adapter._running is False
            assert adapter._http_session is None
        finally:
            await adapter.disconnect()
            await runner.cleanup()
