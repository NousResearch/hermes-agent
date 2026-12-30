"""Tests for browser/lightpanda.py — the ``lightpanda serve`` launcher
Browser Use mode uses when ``browser.engine`` is ``lightpanda``."""

import json
import os
import stat
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

import browser.lightpanda as lp

# The autouse _isolate fixture swaps _binary_supports_http_cache for a lambda;
# the probe test needs the real (lru_cache-wrapped) function back.
_real_probe = lp._binary_supports_http_cache


class FakeProc:
    def __init__(self, pid=4242, exit_code=None):
        self.pid = pid
        self._rc = exit_code
        self.terminated = False
        self.killed = False

    def poll(self):
        return self._rc

    def terminate(self):
        self.terminated = True
        self._rc = -15

    def kill(self):
        self.killed = True
        self._rc = -9

    def wait(self, timeout=None):
        return self._rc


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setattr(lp, "_state_dir", lambda: state)
    # Never touch the developer's real ~/.local/bin/lightpanda.
    monkeypatch.setattr(lp, "_home_candidates", list)
    monkeypatch.setattr(lp, "_safe_start_time", lambda pid: 111)
    lp._binary_supports_http_cache.cache_clear()
    monkeypatch.setattr(lp, "_binary_supports_http_cache", lambda binary: True)
    with lp._servers_lock:
        lp._servers.clear()
    yield state
    with lp._servers_lock:
        lp._servers.clear()


def _exe(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class TestFindBinary:
    @pytest.mark.platforms("posix")
    def test_prefers_path(self, tmp_path, monkeypatch):
        exe = _exe(tmp_path / "bin" / "lightpanda")
        monkeypatch.setenv("PATH", str(tmp_path / "bin"))
        monkeypatch.setattr(lp, "merge_sane_path", lambda p: p)
        assert lp.find_lightpanda_binary() == str(exe)

    @pytest.mark.platforms("posix")
    def test_falls_back_to_home_candidates(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        monkeypatch.setattr(lp, "merge_sane_path", lambda p: p)
        exe = _exe(tmp_path / ".lightpanda" / "lightpanda")
        monkeypatch.setattr(lp, "_home_candidates", lambda: [exe])
        assert lp.find_lightpanda_binary() == str(exe)

    def test_none_when_absent(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        monkeypatch.setattr(lp, "merge_sane_path", lambda p: p)
        assert lp.find_lightpanda_binary() is None

    @pytest.mark.platforms("windows")
    def test_none_on_windows(self):
        assert lp.find_lightpanda_binary() is None



class TestLaunch:
    def _launch(self, monkeypatch, *, proc=None, ready=True, stderr=b"", **kw):
        calls = {}

        def fake_popen(argv, **kwargs):
            calls["argv"] = argv
            calls["kwargs"] = kwargs
            if stderr:
                kwargs["stderr"].write(stderr)
                kwargs["stderr"].flush()
            return proc or FakeProc()

        monkeypatch.setattr(lp, "find_lightpanda_binary", lambda: "/opt/lightpanda")
        monkeypatch.setattr(lp, "_pick_free_loopback_port", lambda: 43111)
        monkeypatch.setattr(lp, "_cdp_ready", lambda url: ready)
        monkeypatch.setattr(lp, "_browser_env", lambda: {"PATH": "/usr/bin"})
        monkeypatch.setattr(lp.subprocess, "Popen", fake_popen)
        server, err = lp.launch_lightpanda("lp_test", **kw)
        return server, err, calls

    @pytest.mark.platforms("posix")
    def test_missing_binary_returns_install_hint(self, monkeypatch):
        monkeypatch.setattr(lp, "find_lightpanda_binary", lambda: None)
        server, err = lp.launch_lightpanda("lp_test")
        assert server is None
        assert "browser.engine" in err
        assert lp.LIGHTPANDA_INSTALL_URL in err

    def test_spawns_serve_on_loopback_without_timeout_flag(self, monkeypatch, _isolate):
        server, err, calls = self._launch(monkeypatch)
        assert err is None
        assert calls["argv"] == [
            "/opt/lightpanda", "serve", "--host", "127.0.0.1", "--port", "43111",
            "--http-cache-dir", str(_isolate / "http-cache"),
        ]
        kw = calls["kwargs"]
        assert kw["stdin"] is subprocess.DEVNULL
        assert kw["stdout"] is subprocess.DEVNULL
        assert hasattr(kw["stderr"], "write")  # a log file, never a pipe
        assert kw["env"] == {"PATH": "/usr/bin"}
        if os.name != "nt":
            assert kw["start_new_session"] is True
        assert server.cdp_url == "http://127.0.0.1:43111"
        assert server.start_time == 111
        assert lp.get_server("lp_test") is server
        record = json.loads((_isolate / "lp_test.json").read_text(encoding="utf-8"))
        assert record["pid"] == 4242
        assert record["port"] == 43111
        assert record["owner_pid"] == os.getpid()
        assert record["start_time"] == 111

    def test_http_cache_dir_is_shared_across_sessions(self, monkeypatch, _isolate):
        _, _, first = self._launch(monkeypatch)
        with lp._servers_lock:
            lp._servers.clear()
        _, _, second = self._launch(monkeypatch)
        cache = str(_isolate / "http-cache")
        assert first["argv"][first["argv"].index("--http-cache-dir") + 1] == cache
        assert second["argv"][second["argv"].index("--http-cache-dir") + 1] == cache
        assert Path(cache).is_dir()
        assert not list(Path(cache).glob("*.json"))  # never confused with a session record

    def test_no_http_cache_flag_on_old_binary(self, monkeypatch, _isolate):
        monkeypatch.setattr(lp, "_binary_supports_http_cache", lambda binary: False)
        _, err, calls = self._launch(monkeypatch)
        assert err is None
        assert "--http-cache-dir" not in calls["argv"]
        assert calls["argv"][-1] == "43111"

    def test_http_cache_probe_caches_and_detects_flag(self, monkeypatch, tmp_path):
        monkeypatch.setattr(lp, "_binary_supports_http_cache", _real_probe)
        _real_probe.cache_clear()
        exe = _exe(tmp_path / "lightpanda")
        runs = []

        def fake_run(argv, **kwargs):
            runs.append(argv)
            return subprocess.CompletedProcess(
                argv, returncode=0,
                stdout="--http-cache-dir <PATH>" if len(runs) == 1 else "",
            )

        monkeypatch.setattr(lp.subprocess, "run", fake_run)
        assert lp._binary_supports_http_cache(str(exe)) is True
        assert lp._binary_supports_http_cache(str(exe)) is True  # cached, single probe
        assert len(runs) == 1

        lp._binary_supports_http_cache.cache_clear()

        def fake_run_old(argv, **kwargs):
            return subprocess.CompletedProcess(argv, returncode=0, stdout="no such flag")

        monkeypatch.setattr(lp.subprocess, "run", fake_run_old)
        assert lp._binary_supports_http_cache(str(exe)) is False

        def fake_run_hangs(argv, **kwargs):
            raise subprocess.TimeoutExpired(cmd=argv, timeout=3.0)

        lp._binary_supports_http_cache.cache_clear()
        monkeypatch.setattr(lp.subprocess, "run", fake_run_hangs)
        assert lp._binary_supports_http_cache(str(exe)) is False

    def test_block_private_networks_flag(self, monkeypatch):
        _, err, calls = self._launch(monkeypatch, block_private_networks=True)
        assert err is None
        assert calls["argv"][-1] == "--block-private-networks"

    def test_early_exit_reports_stderr_tail(self, monkeypatch):
        server, err, _ = self._launch(
            monkeypatch, proc=FakeProc(exit_code=1), ready=False,
            stderr=b"info: starting\nFATAL app : unknown argument --bogus\n",
        )
        assert server is None
        assert "exited with code 1" in err
        assert "unknown argument --bogus" in err
        assert lp.get_server("lp_test") is None

    def test_ready_timeout_terminates_child(self, monkeypatch, _isolate):
        monkeypatch.setattr(lp, "_READY_TIMEOUT_S", 0.05)
        monkeypatch.setattr(lp, "_POLL_INTERVAL_S", 0.01)
        proc = FakeProc()
        server, err, _ = self._launch(monkeypatch, proc=proc, ready=False)
        assert server is None
        assert "did not expose" in err
        assert proc.terminated is True
        assert not (_isolate / "lp_test.json").exists()
        assert lp.get_server("lp_test") is None

    def test_spawn_failure_is_reported(self, monkeypatch):
        monkeypatch.setattr(lp, "find_lightpanda_binary", lambda: "/opt/lightpanda")
        monkeypatch.setattr(lp, "_pick_free_loopback_port", lambda: 1)
        monkeypatch.setattr(lp, "_browser_env", dict)

        def boom(*a, **k):
            raise OSError("exec format error")

        monkeypatch.setattr(lp.subprocess, "Popen", boom)
        server, err = lp.launch_lightpanda("lp_test")
        assert server is None
        assert "exec format error" in err


class TestStop:
    def _seed(self, _isolate, name="lp_test", alive=True):
        proc = FakeProc(pid=777, exit_code=None if alive else 0)
        server = lp.LightpandaServer(name, 43111, proc, str(_isolate / f"{name}.log"), 111)
        lp._write_record(server)
        with lp._servers_lock:
            lp._servers[name] = server
        return server

    def test_stop_uses_tree_kill_with_expected_start_and_removes_record(self, _isolate):
        server = self._seed(_isolate)
        killed = []
        with patch(
            "terminal_backends.process_registry.ProcessRegistry._terminate_host_pid",
            side_effect=lambda pid, expected_start=None: killed.append((pid, expected_start)),
        ):
            lp.stop_lightpanda("lp_test")
        assert killed == [(777, 111)]
        assert lp.get_server("lp_test") is None
        assert not (_isolate / "lp_test.json").exists()
        assert server.proc.terminated is False  # tree-kill handled it

    def test_stop_falls_back_to_terminate_when_tree_kill_fails(self, _isolate):
        server = self._seed(_isolate)
        with patch(
            "terminal_backends.process_registry.ProcessRegistry._terminate_host_pid",
            side_effect=RuntimeError("psutil missing"),
        ):
            lp.stop_lightpanda("lp_test")
        assert server.proc.terminated is True

    def test_stop_dead_server_just_drops_record(self, _isolate):
        self._seed(_isolate, alive=False)
        with patch("terminal_backends.process_registry.ProcessRegistry._terminate_host_pid") as kill:
            lp.stop_lightpanda("lp_test")
        kill.assert_not_called()
        assert not (_isolate / "lp_test.json").exists()

    def test_stop_unknown_session_is_noop(self):
        lp.stop_lightpanda("lp_nope")  # must not raise

    def test_stop_all(self, _isolate):
        self._seed(_isolate, "lp_a")
        self._seed(_isolate, "lp_b")
        with patch("terminal_backends.process_registry.ProcessRegistry._terminate_host_pid") as kill:
            lp.stop_all_lightpanda()
        assert kill.call_count == 2
        assert lp.get_server("lp_a") is None and lp.get_server("lp_b") is None


class TestReapOrphans:
    def _record(self, _isolate, name, *, pid=999, owner_pid=1, port=43111, start_time=111, owner_start_time=None):
        (_isolate / f"{name}.json").write_text(
            json.dumps({"pid": pid, "port": port, "owner_pid": owner_pid, "owner_start_time": owner_start_time,
                        "start_time": start_time, "started_at": 0}),
            encoding="utf-8",
        )
        return _isolate / f"{name}.json"

    def test_live_other_owner_is_skipped(self, _isolate):
        rec = self._record(_isolate, "lp_x", owner_pid=12345)
        with patch("gateway.status._pid_exists", return_value=True), \
             patch("terminal_backends.process_registry.ProcessRegistry._terminate_host_pid") as kill:
            assert lp.reap_orphaned_lightpanda() == 0
        kill.assert_not_called()
        assert rec.exists()

    def test_own_tracked_session_is_skipped(self, _isolate):
        rec = self._record(_isolate, "lp_x", owner_pid=os.getpid())
        with lp._servers_lock:
            lp._servers["lp_x"] = lp.LightpandaServer("lp_x", 43111, FakeProc(), "", 111)
        with patch("terminal_backends.process_registry.ProcessRegistry._terminate_host_pid") as kill:
            assert lp.reap_orphaned_lightpanda() == 0
        kill.assert_not_called()
        assert rec.exists()

    def test_dead_owner_verified_process_is_killed(self, _isolate):
        rec = self._record(_isolate, "lp_x", owner_pid=12345, pid=999)
        with patch("gateway.status._pid_exists", return_value=False), \
             patch.object(lp, "_is_lightpanda_process", side_effect=[True, False]), \
             patch("terminal_backends.process_registry.ProcessRegistry._terminate_host_pid") as kill:
            assert lp.reap_orphaned_lightpanda() == 1
        kill.assert_called_once_with(999, expected_start=111)
        assert not rec.exists()

    def test_server_that_survives_the_kill_keeps_its_record(self, _isolate, monkeypatch):
        """The record is the only handle on the server: it goes once the server is gone, not once a kill was tried."""
        from terminal_backends.process_registry import ProcessRegistry
        monkeypatch.setattr(ProcessRegistry, "_KILL_SETTLE_SECONDS", 0)
        rec = self._record(_isolate, "lp_x", owner_pid=12345, pid=999)
        with patch("gateway.status._pid_exists", return_value=False), \
             patch.object(lp, "_is_lightpanda_process", return_value=True), \
             patch("terminal_backends.process_registry.ProcessRegistry._terminate_host_pid") as kill:
            assert lp.reap_orphaned_lightpanda() == 0
        kill.assert_called_once()
        assert rec.exists()

    def test_recycled_owner_pid_does_not_protect_an_orphan(self, _isolate):
        """A stranger now holds the dead owner's pid (alive, another start time): the server is still an orphan."""
        rec = self._record(_isolate, "lp_x", owner_pid=12345, owner_start_time=555, pid=999)
        with patch("gateway.status._pid_exists", return_value=True), \
             patch.object(lp, "_safe_start_time", return_value=666), \
             patch.object(lp, "_is_lightpanda_process", side_effect=[True, False]), \
             patch("terminal_backends.process_registry.ProcessRegistry._terminate_host_pid") as kill:
            assert lp.reap_orphaned_lightpanda() == 1
        kill.assert_called_once()
        assert not rec.exists()

    def test_owner_with_its_recorded_start_time_keeps_its_server(self, _isolate):
        rec = self._record(_isolate, "lp_x", owner_pid=12345, owner_start_time=555, pid=999)
        with patch("gateway.status._pid_exists", return_value=True), \
             patch.object(lp, "_safe_start_time", return_value=555), \
             patch("terminal_backends.process_registry.ProcessRegistry._terminate_host_pid") as kill:
            assert lp.reap_orphaned_lightpanda() == 0
        kill.assert_not_called()
        assert rec.exists()

    def test_malformed_pid_field_is_swept_and_never_stops_the_chromium_reap(self, _isolate):
        """A record that parses but names no pid is corrupt: an exception here would skip the Chromium reap on
        every pass for as long as the file exists."""
        from browser import session_lifecycle as lifecycle
        rec = _isolate / "lp_bad.json"
        rec.write_text(json.dumps({"owner_pid": "not-a-pid", "pid": 999}), encoding="utf-8")
        with patch("browser.launcher.reap_orphaned_browsers", return_value=0) as chromium:
            assert lifecycle.reap_orphaned_browser_sessions() == 0
        chromium.assert_called_once()
        assert not rec.exists()

    def test_live_owner_with_unreadable_start_time_keeps_server(self, _isolate):
        rec = self._record(_isolate, "lp_x", owner_pid=12345)
        value = json.loads(rec.read_text(encoding="utf-8"))
        value["owner_start_time"] = 123
        rec.write_text(json.dumps(value), encoding="utf-8")
        with patch("gateway.status._pid_exists", return_value=True), \
             patch.object(lp, "_safe_start_time", return_value=None), \
             patch.object(lp, "_is_lightpanda_process", side_effect=[True, False]), \
             patch.object(lp, "_tree_kill") as kill:
            assert lp.reap_orphaned_lightpanda() == 0
        kill.assert_not_called()
        assert rec.exists()

    def test_infinite_pid_is_swept(self, _isolate):
        rec = self._record(_isolate, "lp_bad", pid=float("inf"))
        with patch.object(lp, "_tree_kill") as kill:
            assert lp.reap_orphaned_lightpanda() == 0
        kill.assert_not_called()
        assert not rec.exists()

    def test_record_written_by_recycled_owner_is_reaped(self, _isolate):
        server = lp.LightpandaServer("lp_written", 43111, FakeProc(), "", 111)
        with patch.object(lp.os, "getpid", return_value=12345), patch.object(lp, "_safe_start_time", return_value=111):
            lp._write_record(server)
        rec = _isolate / "lp_written.json"
        with patch("gateway.status._pid_exists", return_value=True), \
             patch.object(lp, "_safe_start_time", return_value=222), \
             patch.object(lp, "_is_lightpanda_process", side_effect=[True, False]), \
             patch.object(lp, "_tree_kill") as kill:
            assert lp.reap_orphaned_lightpanda() == 1
        kill.assert_called_once()
        assert not rec.exists()

    def test_probe_settles_after_failed_signal_attempt(self, _isolate, monkeypatch):
        rec = self._record(_isolate, "lp_x", owner_pid=os.getpid())
        import terminal_backends.process_registry_termination as termination
        settled = False

        def settle(_seconds):
            nonlocal settled
            settled = True

        monkeypatch.setattr(termination.time, "sleep", settle)
        with patch.object(lp, "_tree_kill", side_effect=OSError("fixture kill failure")), \
             patch.object(lp, "_is_lightpanda_process", side_effect=lambda *_: not settled):
            assert lp.reap_orphaned_lightpanda() == 1
        assert settled and not rec.exists()

    def test_non_scalar_pid_is_swept(self, _isolate):
        rec = self._record(_isolate, "lp_bad", pid=[1])
        with patch.object(lp, "_tree_kill") as kill:
            assert lp.reap_orphaned_lightpanda() == 0
        kill.assert_not_called()
        assert not rec.exists()

    def test_own_untracked_session_is_reaped(self, _isolate):
        """Owner alive but lost its in-memory tracking: reap, don't leak."""
        self._record(_isolate, "lp_x", owner_pid=os.getpid(), pid=999)
        with patch.object(lp, "_is_lightpanda_process", side_effect=[True, False]), \
             patch("terminal_backends.process_registry.ProcessRegistry._terminate_host_pid") as kill:
            assert lp.reap_orphaned_lightpanda() == 1
        kill.assert_called_once()

    def test_matching_argv_without_start_time_preserves_existing_reap_behavior(self, _isolate):
        rec = self._record(_isolate, "lp_x", owner_pid=os.getpid(), start_time=None)
        with patch.object(lp, "_is_lightpanda_process", side_effect=[True, False]), \
             patch("terminal_backends.process_registry.ProcessRegistry._terminate_host_pid") as kill:
            assert lp.reap_orphaned_lightpanda() == 1
        kill.assert_called_once_with(999, expected_start=None)
        assert not rec.exists()

    def test_unverified_pid_is_never_signalled(self, _isolate):
        rec = self._record(_isolate, "lp_x", owner_pid=12345, pid=999)
        with patch("gateway.status._pid_exists", return_value=False), \
             patch.object(lp, "_is_lightpanda_process", return_value=False), \
             patch("terminal_backends.process_registry.ProcessRegistry._terminate_host_pid") as kill:
            assert lp.reap_orphaned_lightpanda() == 0
        kill.assert_not_called()
        assert not rec.exists()

    def test_corrupt_record_is_removed(self, _isolate):
        rec = _isolate / "lp_bad.json"
        rec.write_text("{not json", encoding="utf-8")
        assert lp.reap_orphaned_lightpanda() == 0
        assert not rec.exists()


class TestProcessIdentity:
    class _P:
        def __init__(self, name, cmdline):
            self._name, self._cmdline = name, cmdline

        def name(self):
            return self._name

        def cmdline(self):
            return self._cmdline

    def test_matches_name_port_and_start_time(self):
        proc = self._P("lightpanda", ["/opt/lightpanda", "serve", "--host", "127.0.0.1", "--port", "43111"])
        with patch("psutil.Process", return_value=proc), \
             patch("gateway.status.get_process_start_time", return_value=111):
            assert lp._is_lightpanda_process(999, 43111, 111) is True
        with patch("psutil.Process", return_value=proc), \
             patch("gateway.status.get_process_start_time", return_value=222):
            assert lp._is_lightpanda_process(999, 43111, 111) is False

    def test_rejects_other_process_on_recycled_pid(self):
        proc = self._P("chrome", ["chrome", "--remote-debugging-port=43111"])
        with patch("psutil.Process", return_value=proc):
            assert lp._is_lightpanda_process(999, 43111, None) is False

    def test_rejects_lightpanda_on_other_port(self):
        proc = self._P("lightpanda", ["lightpanda", "serve", "--port", "1"])
        with patch("psutil.Process", return_value=proc):
            assert lp._is_lightpanda_process(999, 43111, None) is False
