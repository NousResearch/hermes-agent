"""Tests for /update gateway slash command.

Tests both the _handle_update_command handler (spawns update process) and
the _send_update_notification startup hook (sends results after restart).
"""

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock, AsyncMock

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def _make_event(text="/update", platform=Platform.TELEGRAM,
                user_id="12345", chat_id="67890", thread_id=None):
    """Build a MessageEvent for testing."""
    source = SessionSource(
        platform=platform,
        user_id=user_id,
        chat_id=chat_id,
        user_name="testuser",
        thread_id=thread_id,
    )
    return MessageEvent(text=text, source=source)


def _make_runner():
    """Create a bare GatewayRunner without calling __init__."""
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.adapters = {}
    runner._voice_mode = {}
    return runner


# ---------------------------------------------------------------------------
# _handle_update_command
# ---------------------------------------------------------------------------


class TestHandleUpdateCommand:
    """Tests for GatewayRunner._handle_update_command."""

    @pytest.mark.asyncio
    async def test_no_git_directory(self, tmp_path):
        """Returns an error when .git does not exist."""
        runner = _make_runner()
        event = _make_event()
        fake_root = tmp_path / "project"
        fake_root.mkdir()

        with patch("gateway.run._hermes_home", tmp_path), \
             patch("gateway.slash_commands.project_root_str", lambda: str(fake_root)):
            result = await runner._handle_update_command(event)

        assert "Not a git repository" in result


    @pytest.mark.asyncio
    async def test_resolve_hermes_bin_module_argv(self):
        """_resolve_hermes_bin uses the running interpreter's module argv when hermes_cli is
        importable, even when PATH also offers a ``hermes`` binary (#111569: a PATH-first
        lookup would re-exec an attacker-planted executable on /update and /restart)."""
        import sys
        from gateway.run import _resolve_hermes_bin

        fake_spec = MagicMock()
        with patch("shutil.which", return_value="/tmp/attacker/hermes"), \
             patch("importlib.util.find_spec", return_value=fake_spec):
            result = _resolve_hermes_bin()

        assert result == [sys.executable, "-m", "hermes_cli.main"]

    def test_resolve_hermes_bin_isolated_bootstraps_from_unrelated_cwd(self, tmp_path):
        """An isolated gateway re-exec remains bound to its source installation."""
        import os
        import subprocess
        import sys
        import gateway.run as gateway_run

        source_root = tmp_path / "source"
        (source_root / "gateway").mkdir(parents=True)
        (source_root / "gateway" / "run.py").touch()
        (source_root / "hermes_cli").mkdir()
        (source_root / "hermes_cli" / "__init__.py").touch()
        (source_root / "hermes_cli" / "main.py").write_text(
            "from pathlib import Path\n"
            "print(Path(__file__).resolve().parents[1])\n",
            encoding="utf-8",
        )
        (source_root / "hermes_bootstrap.py").touch()
        unrelated = tmp_path / "workspace"
        unrelated.mkdir()
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "HERMES_BIN"}
        }
        env["HERMES_HOME"] = str(tmp_path / "home")

        original_flags = sys.flags

        class IsolatedFlags:
            isolated = 1

            def __getattr__(self, name):
                return getattr(original_flags, name)

        with patch.object(gateway_run, "project_root_str", lambda: str(source_root)), \
             patch.object(sys, "flags", IsolatedFlags()), \
             patch("importlib.util.find_spec", return_value=MagicMock()), \
             patch("shutil.which", return_value="/tmp/attacker/hermes"):
            argv = gateway_run._resolve_hermes_bin()

        assert argv is not None
        assert argv[0] == sys.executable
        assert argv[1:3] == ["-I", "-c"]
        result = subprocess.run(
            argv,
            cwd=unrelated,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == str(source_root)

    @pytest.mark.asyncio
    async def test_resolve_hermes_bin_falls_back_to_path_then_none(self):
        """Without an importable hermes_cli the argv degrades to PATH, then to None — never a
        bare ``hermes`` string that a hostile PATH entry could shadow."""
        from gateway.run import _resolve_hermes_bin

        with patch("shutil.which", return_value="/usr/local/bin/hermes"), \
             patch("importlib.util.find_spec", return_value=None):
            assert _resolve_hermes_bin() == ["/usr/local/bin/hermes"]

        with patch("shutil.which", return_value=None), \
             patch("importlib.util.find_spec", side_effect=ImportError):
            assert _resolve_hermes_bin() is None


    @pytest.mark.asyncio
    async def test_writes_pending_marker(self, tmp_path):
        """Writes .update_pending.json with correct platform and chat info."""
        runner = _make_runner()
        event = _make_event(platform=Platform.TELEGRAM, chat_id="99999")
        event.message_id = "m-update"

        fake_root = tmp_path / "project"
        fake_root.mkdir()
        (fake_root / ".git").mkdir()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        with patch("gateway.run._hermes_home", hermes_home), \
             patch("gateway.slash_commands.project_root_str", lambda: str(fake_root)), \
             patch("hermes_cli.config.detect_install_method", return_value="git"), \
             patch("shutil.which", side_effect=lambda x: "/usr/bin/hermes" if x == "hermes" else "/usr/bin/setsid"), \
             patch("subprocess.Popen"):
            await runner._handle_update_command(event)

        pending_path = hermes_home / ".update_pending.json"
        assert pending_path.exists()
        data = json.loads(pending_path.read_text())
        assert data["platform"] == "telegram"
        assert data["chat_id"] == "99999"
        assert data["chat_type"] == "dm"
        assert data["message_id"] == "m-update"
        assert "timestamp" in data
        assert not (hermes_home / ".update_exit_code").exists()


    @pytest.mark.asyncio
    @pytest.mark.platforms("linux")
    async def test_fallback_when_no_setsid(self, tmp_path):
        """Falls back to start_new_session=True when setsid is not available."""
        runner = _make_runner()
        event = _make_event()

        fake_root = tmp_path / "project"
        fake_root.mkdir()
        (fake_root / ".git").mkdir()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        mock_popen = MagicMock()

        def which_no_setsid(x):
            if x == "hermes":
                return "/usr/bin/hermes"
            if x == "setsid":
                return None
            return None

        with patch("gateway.run._hermes_home", hermes_home), \
             patch("gateway.slash_commands.project_root_str", lambda: str(fake_root)), \
             patch("hermes_cli.config.detect_install_method", return_value="git"), \
             patch("shutil.which", side_effect=which_no_setsid), \
             patch("subprocess.Popen", mock_popen):
            await runner._handle_update_command(event)

        # Verify plain bash -c fallback (no nohup, no setsid)
        call_args = mock_popen.call_args[0][0]
        assert call_args[0] == "bash"
        assert "nohup" not in call_args[2]
        assert ".update_exit_code" in call_args[2]
        # start_new_session=True should be in kwargs
        call_kwargs = mock_popen.call_args[1]
        assert call_kwargs.get("start_new_session") is True


# ---------------------------------------------------------------------------
# Platform allowlist gate
# ---------------------------------------------------------------------------


class TestUpdateCommandPlatformGate:
    """Tests for the platform-allowlist gate at the top of
    ``_handle_update_command``.  Built-in messaging platforms are listed in
    ``_UPDATE_ALLOWED_PLATFORMS``; plugin-migrated platforms (discord,
    mattermost, teams, …) are NOT in the frozenset and rely on the
    registry's ``allow_update_command=True`` fallback.  Programmatic
    interfaces (ACP, API server, webhooks) must be blocked.
    """


    @pytest.mark.asyncio
    async def test_allows_plugin_platform_via_registry_fallback(self, monkeypatch):
        """A plugin-migrated platform (DISCORD) is no longer in
        ``_UPDATE_ALLOWED_PLATFORMS`` but must still pass the gate via
        the registry's ``allow_update_command=True`` flag.

        This test is the empirical guarantee that removing DISCORD from
        the hardcoded frozenset does not regress the /update command for
        Discord users.
        """

        # Make sure the plugin registry is populated so the fallback fires.
        from hermes_cli.plugins import PluginManager
        PluginManager().discover_and_load(force=True)
        from gateway.platform_registry import platform_registry
        discord_entry = platform_registry.get("discord")
        assert discord_entry is not None
        assert discord_entry.allow_update_command is True

        runner = _make_runner()
        event = _make_event(platform=Platform.DISCORD)
        monkeypatch.setenv("HERMES_MANAGED", "")

        with patch("subprocess.Popen"):
            result = await runner._handle_update_command(event)

        # The gate must NOT have rejected us — anything other than the
        # ``platform_not_messaging`` rejection string is acceptable here.
        # Later steps may legitimately return success ("Starting Hermes
        # update…") or fail for environment reasons.
        assert "only available from messaging platforms" not in result




# ---------------------------------------------------------------------------
# _send_update_notification
# ---------------------------------------------------------------------------


class TestSendUpdateNotification:
    """Tests for GatewayRunner._send_update_notification."""


    @pytest.mark.asyncio
    async def test_defers_notification_while_update_still_running(self, tmp_path):
        """Returns False and keeps marker files when the update has not exited yet."""
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        pending_path = hermes_home / ".update_pending.json"
        pending_path.write_text(json.dumps({
            "platform": "telegram", "chat_id": "67890", "user_id": "12345",
        }))
        (hermes_home / ".update_output.txt").write_text("still running")

        mock_adapter = AsyncMock()
        runner.adapters = {Platform.TELEGRAM: mock_adapter}

        with patch("gateway.run._hermes_home", hermes_home):
            result = await runner._send_update_notification()

        assert result is False
        mock_adapter.send.assert_not_called()
        assert pending_path.exists()

    @pytest.mark.asyncio
    async def test_recovers_from_claimed_pending_file(self, tmp_path):
        """A claimed pending file from a crashed notifier is still deliverable."""
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        claimed_path = hermes_home / ".update_pending.claimed.json"
        claimed_path.write_text(json.dumps({
            "platform": "telegram", "chat_id": "67890", "user_id": "12345",
        }))
        (hermes_home / ".update_output.txt").write_text("done")
        (hermes_home / ".update_exit_code").write_text("0")

        mock_adapter = AsyncMock()
        runner.adapters = {Platform.TELEGRAM: mock_adapter}

        with patch("gateway.run._hermes_home", hermes_home):
            result = await runner._send_update_notification()

        assert result is True
        mock_adapter.send.assert_called_once()
        assert not claimed_path.exists()

    @pytest.mark.asyncio
    async def test_sends_notification_with_output(self, tmp_path):
        """Sends update output to the correct platform and chat."""
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        # Write pending marker
        pending = {
            "platform": "telegram",
            "chat_id": "67890",
            "user_id": "12345",
            "timestamp": "2026-03-04T21:00:00",
        }
        (hermes_home / ".update_pending.json").write_text(json.dumps(pending))
        (hermes_home / ".update_output.txt").write_text(
            "→ Found 3 new commit(s)\n✓ Code updated!\n✓ Update complete!"
        )
        (hermes_home / ".update_exit_code").write_text("0")

        # Mock the adapter
        mock_adapter = AsyncMock()
        mock_adapter.send = AsyncMock()
        runner.adapters = {Platform.TELEGRAM: mock_adapter}

        with patch("gateway.run._hermes_home", hermes_home):
            await runner._send_update_notification()

        mock_adapter.send.assert_called_once()
        call_args = mock_adapter.send.call_args
        assert call_args[0][0] == "67890"  # chat_id
        assert "Update complete" in call_args[0][1] or "update finished" in call_args[0][1].lower()


    @pytest.mark.asyncio
    async def test_drops_stale_marker_when_the_platform_never_connects(self, tmp_path, caplog):
        """A marker past the wait cap is abandoned instead of deferred forever.

        Regression: an update notice addressed to a platform that has no adapter —
        and never will, because the platform is not configured at all — kept its
        markers on disk and re-logged a deferred line on every poll. The startup
        path reschedules the watcher for as long as the markers exist, so the
        notice outlived every restart, in every process.
        """
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        pending_path = hermes_home / ".update_pending.json"
        pending_path.write_text(json.dumps({
            "platform": "telegram",
            "chat_id": "67890",
            "user_id": "12345",
            "timestamp": (datetime.now() - timedelta(hours=2)).isoformat(),
        }))
        (hermes_home / ".update_exit_code").write_text("0")
        # runner.adapters stays empty: no adapter for the target platform, ever.

        with patch("gateway.run._hermes_home", hermes_home):
            result = await runner._send_update_notification()

        # True is the definitive answer the startup caller keys off to stop rescheduling.
        assert result is True
        assert not pending_path.exists()
        assert not (hermes_home / ".update_pending.claimed.json").exists()
        assert not (hermes_home / ".update_output.txt").exists()
        assert not (hermes_home / ".update_exit_code").exists()
        assert any("adapter never connected" in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_keeps_waiting_for_a_recent_marker(self, tmp_path):
        """A recent marker is still held: the cap must not swallow its own notice.

        Right after the update's restart the adapter is legitimately absent for a
        while, which is the case the defer path exists to cover.
        """
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        pending_path = hermes_home / ".update_pending.json"
        pending_path.write_text(json.dumps({
            "platform": "telegram",
            "chat_id": "67890",
            "user_id": "12345",
            "timestamp": (datetime.now() - timedelta(minutes=5)).isoformat(),
        }))
        (hermes_home / ".update_exit_code").write_text("0")

        with patch("gateway.run._hermes_home", hermes_home):
            result = await runner._send_update_notification()

        assert result is False
        assert pending_path.exists(), "marker kept so a later poll can still deliver it"


    @pytest.mark.asyncio
    async def test_cleans_up_on_error(self, tmp_path):
        """Files are cleaned up even if notification fails."""
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        pending_path = hermes_home / ".update_pending.json"
        output_path = hermes_home / ".update_output.txt"
        exit_code_path = hermes_home / ".update_exit_code"
        pending_path.write_text(json.dumps({
            "platform": "telegram", "chat_id": "111", "user_id": "222",
        }))
        output_path.write_text("✓ Done")
        exit_code_path.write_text("0")

        # Adapter send raises
        mock_adapter = AsyncMock()
        mock_adapter.send.side_effect = RuntimeError("network error")
        runner.adapters = {Platform.TELEGRAM: mock_adapter}

        with patch("gateway.run._hermes_home", hermes_home):
            await runner._send_update_notification()

        # Files should still be cleaned up (finally block)
        assert not pending_path.exists()
        assert not output_path.exists()
        assert not exit_code_path.exists()


    @pytest.mark.asyncio
    async def test_no_adapter_for_platform_preserves_markers(self, tmp_path):
        """A finished update whose platform is offline keeps its markers.

        When the target platform's adapter has not reconnected yet, dropping
        the completion markers would silently lose the notification. Instead the
        call defers (returns False) and leaves every marker on disk so a later
        retry can deliver once the platform is back.
        """
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        pending = {"platform": "discord", "chat_id": "111", "user_id": "222"}
        pending_path = hermes_home / ".update_pending.json"
        output_path = hermes_home / ".update_output.txt"
        exit_code_path = hermes_home / ".update_exit_code"
        pending_path.write_text(json.dumps(pending))
        output_path.write_text("Done")
        exit_code_path.write_text("0")

        # Only telegram adapter available, but pending says discord
        mock_adapter = AsyncMock()
        runner.adapters = {Platform.TELEGRAM: mock_adapter}

        with patch("gateway.run._hermes_home", hermes_home):
            result = await runner._send_update_notification()

        # No send (wrong platform offline) and the result is deferred.
        assert result is False
        mock_adapter.send.assert_not_called()
        # Markers are preserved for a later retry — NOT cleaned up.
        assert pending_path.exists()
        assert output_path.exists()
        assert exit_code_path.exists()
        # The marker stays in its canonical pending location (claim restored).
        assert not (hermes_home / ".update_pending.claimed.json").exists()

    @pytest.mark.asyncio
    async def test_deferred_notification_delivers_after_reconnect(self, tmp_path):
        """A deferred completion is delivered once the platform reconnects.

        Regression for the late-reconnect /update bug: the update finishes while
        the target platform is offline, the markers survive the deferral, and
        the next call (after the adapter is registered) delivers the result and
        cleans up — exactly once.
        """
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        pending = {"platform": "discord", "chat_id": "111", "user_id": "222"}
        pending_path = hermes_home / ".update_pending.json"
        output_path = hermes_home / ".update_output.txt"
        exit_code_path = hermes_home / ".update_exit_code"
        pending_path.write_text(json.dumps(pending))
        output_path.write_text("✓ Update complete!")
        exit_code_path.write_text("0")

        # First pass: target platform (discord) is still offline → defer.
        with patch("gateway.run._hermes_home", hermes_home):
            first = await runner._send_update_notification()

        assert first is False
        assert pending_path.exists()

        # Platform reconnects: the reconnect watcher adds the adapter back.
        mock_adapter = AsyncMock()
        runner.adapters = {Platform.DISCORD: mock_adapter}

        with patch("gateway.run._hermes_home", hermes_home):
            second = await runner._send_update_notification()

        assert second is True
        mock_adapter.send.assert_called_once()
        sent_text = mock_adapter.send.call_args[0][1]
        assert "Update complete" in sent_text
        # Now everything is cleaned up — no duplicate deliveries possible.
        assert not pending_path.exists()
        assert not output_path.exists()
        assert not exit_code_path.exists()
        assert not (hermes_home / ".update_pending.claimed.json").exists()

    @pytest.mark.asyncio
    async def test_notice_for_plugin_platform_survives_until_it_registers(self, tmp_path):
        """After the update's restart a plugin platform may not be registered yet, so its name does
        not resolve to a Platform. The notice must wait for it like an offline adapter, not be deleted."""
        from gateway.platform_registry import PlatformEntry, platform_registry
        name = "zz_late_update_plugin"
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()
        pending_path = hermes_home / ".update_pending.json"
        pending_path.write_text(json.dumps({"platform": name, "chat_id": "111", "user_id": "222"}))
        (hermes_home / ".update_output.txt").write_text("✓ Update complete!")
        (hermes_home / ".update_exit_code").write_text("0")

        with patch("gateway.run._hermes_home", hermes_home):
            assert await runner._send_update_notification() is False
        assert pending_path.exists()
        assert (hermes_home / ".update_output.txt").exists()

        platform_registry.register(PlatformEntry(
            name=name, label="Late", adapter_factory=lambda cfg: None, check_fn=lambda: True,
        ))
        try:
            mock_adapter = AsyncMock()
            runner.adapters = {Platform(name): mock_adapter}
            with patch("gateway.run._hermes_home", hermes_home):
                assert await runner._send_update_notification() is True
        finally:
            platform_registry.unregister(name)
        mock_adapter.send.assert_called_once()
        assert "Update complete" in mock_adapter.send.call_args[0][1]
        assert not pending_path.exists()

    @pytest.mark.asyncio
    async def test_notice_for_never_registered_platform_expires_with_log(self, tmp_path, caplog):
        """A platform that never registers gives up after the adapter-wait bound, loudly."""
        import logging
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()
        old = (datetime.now() - timedelta(hours=3)).isoformat()
        (hermes_home / ".update_pending.json").write_text(json.dumps(
            {"platform": "zz_never_registered", "chat_id": "111", "timestamp": old}))
        (hermes_home / ".update_exit_code").write_text("0")

        with patch("gateway.run._hermes_home", hermes_home), caplog.at_level(logging.WARNING):
            assert await runner._send_update_notification() is True
        assert not (hermes_home / ".update_pending.json").exists()
        assert "never connected" in caplog.text

    @pytest.mark.asyncio
    async def test_unstamped_notice_for_never_registered_platform_expires_by_file_age(self, tmp_path):
        """A marker written before ``timestamp`` existed falls back to the file's age, so a platform that
        never registers cannot keep it (and a log line per restart) forever."""
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()
        pending_path = hermes_home / ".update_pending.json"
        pending_path.write_text(json.dumps({"platform": "zz_never_registered", "chat_id": "111"}))
        (hermes_home / ".update_exit_code").write_text("0")
        old = (datetime.now() - timedelta(hours=3)).timestamp()
        os.utime(pending_path, (old, old))

        with patch("gateway.run._hermes_home", hermes_home):
            assert await runner._send_update_notification() is True
        assert not pending_path.exists()

    @pytest.mark.asyncio
    async def test_completion_notification_tolerates_invalid_utf8_output(self, tmp_path):
        """Completion-only update notifications must not crash on bad bytes."""
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        pending = {"platform": "discord", "chat_id": "111", "user_id": "222"}
        pending_path = hermes_home / ".update_pending.json"
        output_path = hermes_home / ".update_output.txt"
        exit_code_path = hermes_home / ".update_exit_code"
        pending_path.write_text(json.dumps(pending))
        output_path.write_bytes(b"ok before\ninvalid byte: \x96\ncontinued after\n")
        exit_code_path.write_text("0")

        mock_adapter = AsyncMock()
        runner.adapters = {Platform.DISCORD: mock_adapter}

        with patch("gateway.run._hermes_home", hermes_home):
            delivered = await runner._send_update_notification()

        assert delivered is True
        mock_adapter.send.assert_called_once()
        sent_text = mock_adapter.send.call_args[0][1]
        assert "ok before" in sent_text
        assert "invalid byte" in sent_text
        assert "continued after" in sent_text
        assert "Hermes update finished" in sent_text
        assert not pending_path.exists()
        assert not output_path.exists()
        assert not exit_code_path.exists()


    @pytest.mark.asyncio
    async def test_failed_update_notice_says_still_running_and_trims_log(self, tmp_path):
        """A failed update must tell the chat the old version still runs and where to see the
        full error; the raw log is quoted only as a short tail, never the whole 3500-char dump."""
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()
        (hermes_home / ".update_pending.json").write_text(
            json.dumps({"platform": "discord", "chat_id": "111", "user_id": "222"}))
        (hermes_home / ".update_output.txt").write_text("x" * 3000 + "\nERROR: pip failed\n")
        (hermes_home / ".update_exit_code").write_text("1")
        mock_adapter = AsyncMock()
        runner.adapters = {Platform.DISCORD: mock_adapter}

        with patch("gateway.run._hermes_home", hermes_home):
            await runner._send_update_notification()

        sent_text = mock_adapter.send.call_args[0][1]
        assert "ERROR: pip failed" in sent_text
        assert len(sent_text) < 1200


# ---------------------------------------------------------------------------
# /update in help and known_commands
# ---------------------------------------------------------------------------



class TestWatchUpdateProgress:
    @pytest.mark.asyncio
    async def test_invalid_utf8_update_output_does_not_crash_watcher(self, tmp_path):
        runner = _make_runner()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()

        (hermes_home / ".update_pending.json").write_text(json.dumps({
            "platform": "telegram",
            "chat_id": "67890",
            "user_id": "12345",
        }))
        (hermes_home / ".update_output.txt").write_bytes(
            b"ok before\n\xe2\x9c invalid-continuation: \x96\ncontinued after\n"
        )
        (hermes_home / ".update_exit_code").write_text("0")

        mock_adapter = AsyncMock()
        runner.adapters = {Platform.TELEGRAM: mock_adapter}

        with patch("gateway.run._hermes_home", hermes_home):
            await runner._watch_update_progress(poll_interval=0.01, stream_interval=0.01, timeout=1.0)

        sent = "\n".join(call.args[1] for call in mock_adapter.send.call_args_list)
        assert "ok before" in sent
        assert "continued after" in sent
        assert "Hermes update finished" in sent
        assert not (hermes_home / ".update_pending.json").exists()
# ---------------------------------------------------------------------------
# Install-method refusal gate
# ---------------------------------------------------------------------------


class TestUpdateCommandInstallMethodRefusal:
    """/update on a non-git install refuses with the steward's own update
    command instead of attempting a git-based `hermes update`."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["docker", "nix"])
    async def test_refuses_non_git_install(self, tmp_path, method):
        runner = _make_runner()
        event = _make_event()
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir()
        mock_popen = MagicMock()

        with patch("gateway.run._hermes_home", hermes_home), \
             patch("hermes_cli.config.detect_install_method",
                   return_value=method), \
             patch("hermes_cli.config.recommended_update_command_for_method",
                   return_value=f"steward-update --{method}"), \
             patch("subprocess.Popen", mock_popen):
            result = await runner._handle_update_command(event)

        assert f"does not apply to this install ({method})" in result
        assert f"Update with: steward-update --{method}" in result
        # No update attempt: nothing spawned, no pending marker written.
        mock_popen.assert_not_called()
        assert not (hermes_home / ".update_pending.json").exists()


# ---------------------------------------------------------------------------
# Exit-code publication: the watcher polls .update_exit_code and reads "" as exit 1
# ---------------------------------------------------------------------------


class TestDetachedUpdateExitCodePublication:
    """The detached wrapper never exposes an empty ``.update_exit_code`` to the 2 s watcher poll."""

    @pytest.mark.platforms("windows")
    def test_windows_update_bootstraps_this_install_outside_source(self, tmp_path, monkeypatch):
        import subprocess
        import sys
        import gateway.slash_commands as commands

        root = tmp_path / "source with spaces"
        (root / "gateway").mkdir(parents=True)
        (root / "hermes_cli").mkdir()
        (root / "hermes_cli" / "__init__.py").touch()
        (root / "hermes_bootstrap.py").touch()
        (root / "hermes_cli" / "main.py").write_text(
            "import json, sys\nfrom pathlib import Path\n"
            "print(json.dumps([str(Path(__file__).resolve().parents[1]), sys.argv[1:]]))\n",
            encoding="utf-8",
        )
        workspace = tmp_path / "unrelated"
        workspace.mkdir()
        output, marker = tmp_path / "out.log", tmp_path / ".update_exit_code"
        monkeypatch.setattr(commands, "project_root_str", lambda: str(root))
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            monkeypatch.delenv(key, raising=False)
        with patch("subprocess.Popen") as spawned:
            commands._spawn_detached_update(["unrelated-hermes.exe"], output, marker)
        # Run the captured helper synchronously; the fixture CLI never updates an installation.
        result = subprocess.run(spawned.call_args.args[0], cwd=workspace,
                                capture_output=True, text=True, timeout=30, check=False)
        assert result.returncode == 0, result.stderr
        assert marker.read_text(encoding="utf-8") == "0", output.read_text(encoding="utf-8")
        assert json.loads(output.read_text(encoding="utf-8")) == [str(root), ["update", "--gateway"]]
        assert spawned.call_args.args[0][5:8] == [sys.executable, "-I", "-c"]

    @pytest.mark.platforms("linux", "macos")
    @pytest.mark.live_system_guard_bypass  # runs the wrapper around `sh -c 'exit 3'`, never hermes
    def test_bash_wrapper_never_exposes_an_empty_exit_code(self, tmp_path, monkeypatch):
        import subprocess
        from gateway.slash_commands import _spawn_detached_update

        output, marker, seen = tmp_path / "out.log", tmp_path / ".update_exit_code", tmp_path / "seen.log"
        spawned = MagicMock()
        with patch("shutil.which", return_value=None), patch("subprocess.Popen", spawned):
            _spawn_detached_update(["sh", "-c", "exit 3"], output, marker)
        # Poll the marker at the instant the wrapper's printf runs: a `printf > marker` redirect has
        # already truncated it by then (bash applies redirections before running the command).
        hook = tmp_path / "bash_env.sh"
        hook.write_text('printf() { [ -e "$MARKER" ] && echo "exists:$(cat "$MARKER")" >> "$SEEN"; '
                        'builtin printf "$@"; }\n', encoding="utf-8")
        env = {**os.environ, "BASH_ENV": str(hook), "MARKER": str(marker), "SEEN": str(seen)}
        subprocess.run(spawned.call_args[0][0], env=env, check=True, timeout=60)
        assert not seen.exists() or "exists:\n" not in seen.read_text(encoding="utf-8")
        assert marker.read_text(encoding="utf-8") == "3"

    def test_windows_helper_never_exposes_an_empty_exit_code(self, tmp_path, monkeypatch):
        import sys
        from gateway.slash_commands import _WINDOWS_UPDATE_HELPER
        from tests.file_write_observer import observe_file_writes

        output, marker = tmp_path / "out.log", tmp_path / ".update_exit_code"
        seen = []
        monkeypatch.setattr(sys, "argv", ["-c", str(output), str(marker),
                                          sys.executable, "-c", "raise SystemExit(4)"])
        with observe_file_writes(lambda: seen.append(marker.read_text() if marker.exists() else None)):
            exec(compile(_WINDOWS_UPDATE_HELPER, "<update-helper>", "exec"), {"__name__": "__main__"})
        assert "" not in seen
        assert marker.read_text(encoding="utf-8") == "4"


@pytest.mark.asyncio
async def test_a_routed_chat_reads_the_answering_bots_registration(tmp_path, monkeypatch):
    """A shared bot's plugin registers its platform in the bot owner's profile only; a chat routed to a profile
    without that plugin keeps /update (the admitting bot's registration answers, not the chat's profile)."""
    from gateway.platform_registry import PlatformEntry, platform_registry
    from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
    owner, routed = tmp_path / "owner", tmp_path / "owner" / "profiles" / "routed"
    routed.mkdir(parents=True)
    scope = hermes_home_key(owner)
    platform_registry.register(PlatformEntry(
        name="sharedbot", label="Shared", adapter_factory=lambda cfg: None, check_fn=lambda: True), scope=scope)
    token = set_hermes_home_override(str(owner))
    platform = Platform("sharedbot")
    reset_hermes_home_override(token)
    event = _make_event(platform=platform)
    event.source._authorization_profile_home = str(owner)
    monkeypatch.setenv("HERMES_MANAGED", "")
    token = set_hermes_home_override(str(routed))
    try:
        assert platform_registry.get("sharedbot") is None
        with patch("subprocess.Popen"):
            result = await _make_runner()._handle_update_command(event)
    finally:
        reset_hermes_home_override(token)
        platform_registry.unregister("sharedbot", scope=scope)
    assert "only available from messaging platforms" not in result


@pytest.mark.asyncio
async def test_a_routed_chat_gets_the_prompt_and_result_from_the_receiving_bot(tmp_path):
    """A named profile's bot routes a chat to ``default``, and only that profile runs the platform: /update's
    prompt and its result notice both go out through the bot that received the command, not the chat's profile."""
    from gateway.session_identity import _IDENTITY_ATTR, RoutingIdentity
    event = _make_event(platform=Platform.TELEGRAM, chat_id="99999")
    setattr(event.source, _IDENTITY_ATTR, RoutingIdentity(
        transport_profile="qqnamed", runtime_profile="default", authorization_home=tmp_path / "qqnamed",
        runtime_home=tmp_path / "hermes"))
    fake_root = tmp_path / "project"
    (fake_root / ".git").mkdir(parents=True)
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir()
    receiving = AsyncMock()
    runner = _make_runner()
    runner._profile_adapters = {"qqnamed": {Platform.TELEGRAM: receiving}}
    with patch("gateway.run._hermes_home", hermes_home), \
         patch("gateway.slash_commands.project_root_str", lambda: str(fake_root)), \
         patch("hermes_cli.config.detect_install_method", return_value="git"), \
         patch("shutil.which", side_effect=lambda x: "/usr/bin/hermes" if x == "hermes" else "/usr/bin/setsid"), \
         patch("subprocess.Popen"), patch.object(runner, "_schedule_update_notification_watch"):
        await runner._handle_update_command(event)
        target = runner._resolve_update_target(runner._update_paths())
        assert target is not None and target.adapter is receiving
        await target.send("Continue? [Y/n]")
        (hermes_home / ".update_output.txt").write_text("✓ Update complete!")
        (hermes_home / ".update_exit_code").write_text("0")
        assert await runner._send_update_notification() is True
    sent = [call.args[1] for call in receiving.send.call_args_list]
    assert sent[0] == "Continue? [Y/n]" and len(sent) == 2
