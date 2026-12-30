"""``hermes update`` restarts a manually started dashboard or serve only when it runs as the updater's account."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import pytest

from hermes_cli import dashboard_procs, main_dashboard, process_identity


@pytest.fixture(autouse=True)
def _no_real_launchd_jobs(monkeypatch):
    """A developer's own LaunchAgents must never leak into these tests."""
    monkeypatch.setattr(main_dashboard, "_loaded_launchd_backend_jobs", lambda *_a, **_kw: [])


@pytest.mark.platforms("posix")
class TestManualBackendOfAnotherAccount:
    """Each account restarts the manual backends it started; the update names the others still running."""

    OTHER, OWN = 6101, 6102

    def _update(self, accounts, *, service=None, reused=()):
        """Run the update's dashboard step over the PIDs in *accounts* (``pid -> account``; a list holds
        one answer per lookup). The PIDs in *reused* belong to a new process once a backend was stopped."""
        started = dict.fromkeys(accounts, 100)

        def lookup(pid):
            return accounts[pid].pop(0) if isinstance(accounts[pid], list) else accounts[pid]

        def fake_kill(pid, sig):
            if sig == 0:
                raise ProcessLookupError
            started.pop(pid, None)
            started.update(dict.fromkeys(reused, 200))

        with patch.object(main_dashboard, "_restart_managed_dashboard_service", return_value=False), \
             patch.object(main_dashboard, "_find_stale_dashboard_pids", return_value=list(accounts)), \
             patch.object(main_dashboard, "_get_pid_cgroup_path", return_value=None), \
             patch.object(main_dashboard, "_get_systemd_service_for_pid", return_value=service), \
             patch("gateway.status._pid_exists", side_effect=lambda pid: pid in started), \
             patch("gateway.status.get_process_start_time", side_effect=started.get), \
             patch.object(main_dashboard, "_dashboard_cmdline_for_pid", side_effect=self._argv), \
             patch.object(main_dashboard, "_try_restart_systemd_service", return_value=True) as unit_restart, \
             patch.object(main_dashboard, "_respawn_dashboard_processes", return_value=[]) as respawn, \
             patch.object(dashboard_procs, "_hermes_home_for_pid", return_value=None), \
             patch.object(dashboard_procs, "_process_ancestors", return_value=[]), \
             patch.object(process_identity, "process_account", side_effect=lookup), \
             patch("os.kill", side_effect=fake_kill) as kill, \
             patch("time.sleep"):
            result = dashboard_procs._kill_stale_dashboard_processes(restart_managed=True)
        signalled = {call.args[0] for call in kill.call_args_list if call.args[1] != 0}
        return result, signalled, respawn, unit_restart

    @staticmethod
    def _argv(pid):
        return ["hermes", "serve", "--port", str(pid)]

    @pytest.mark.parametrize("account, reason", [
        ("other", "another account. Restart it from that account"), ("unknown", "could not be read"),
        ("set_id", "set-user-ID")])
    def test_backend_that_is_not_this_accounts_stays_up_and_is_named(self, account, reason, capsys):
        """This account's backend is still restarted with its exact argv."""
        result, signalled, respawn, _ = self._update({self.OTHER: account, self.OWN: "own"})

        assert signalled == {self.OWN}
        respawn.assert_called_once_with([self._argv(self.OWN)])
        assert result["matched"] == result["killed"] == [self.OWN] and result["unrecovered"] == []
        out = capsys.readouterr().out
        assert "Stopping 1 dashboard" in out
        [line] = [line for line in out.splitlines() if str(self.OTHER) in line]
        assert reason in line and out.index("stopped PID") < out.index(line)

    def test_pid_reused_during_the_stop_is_not_named(self, capsys):
        self._update({self.OTHER: "other", self.OWN: "own"}, reused=[self.OTHER])

        assert str(self.OTHER) not in capsys.readouterr().out

    @pytest.mark.parametrize("account, named", [("unknown", True), ("gone", False)])
    def test_nothing_is_stopped_without_a_known_account(self, account, named, capsys):
        result, signalled, respawn, _ = self._update({self.OTHER: account})

        assert result == {"matched": [], "killed": [], "failed": []} and signalled == set()
        respawn.assert_not_called()
        out = capsys.readouterr().out
        assert "Stopping" not in out and (str(self.OTHER) in out) is named

    def test_account_that_changes_while_the_argv_is_read_is_left_running(self, capsys):
        _, signalled, respawn, _ = self._update({self.OTHER: ["own", "other"]})

        assert signalled == set() and "another account" in capsys.readouterr().out
        respawn.assert_not_called()

    def test_unit_managed_backend_of_another_account_restarts_through_its_unit(self, capsys):
        result, signalled, respawn, unit_restart = self._update({self.OTHER: "other"}, service="hermes-serve.service")

        assert signalled == {self.OTHER}
        unit_restart.assert_called_once_with("hermes-serve.service", None)
        respawn.assert_not_called()
        assert result["unrecovered"] == [] and "another account" not in capsys.readouterr().out


@pytest.mark.platforms("linux")
class TestRunningBackendsOfSeveralAccounts:
    """Real processes through the real scan, home check, account check and stop. Another account's user
    ids are simulated, and the restart is recorded instead of run."""

    WRAPPER = 'shift 3; "$@" >/dev/null & child=$!; trap "kill $child; wait $child; exit 0" TERM; echo $child; wait'

    @pytest.fixture
    def backends(self, tmp_path, monkeypatch):
        """``run(script, *argv, set_user_id=...)`` starts a shell on a Hermes home of its own; one with
        *set_user_id* counts as started with set-user-ID permissions. ``update()`` runs the update's
        dashboard step for that home and returns the restarted argvs."""
        monkeypatch.setattr(main_dashboard, "_restart_managed_dashboard_service", lambda *_a, **_kw: False)
        monkeypatch.setattr(main_dashboard, "_get_systemd_service_for_pid", lambda pid: None)
        home, started, restarted = tmp_path / ".hermes", [], []
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(main_dashboard, "_respawn_dashboard_processes", lambda argvs, *_a, **_kw: restarted.extend(argvs) or [])

        def run(script, *argv, set_user_id=False):
            path = tmp_path / argv[0]
            path.write_text(script, encoding="utf-8")
            env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "HERMES_HOME": str(home)}
            proc = subprocess.Popen([shutil.which("sh"), str(path), *argv[1:]], env=env, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, text=True)
            line = proc.stdout.readline().strip()
            if set_user_id:  # a test runner cannot give a program such permissions
                real = process_identity._program_start
                monkeypatch.setattr(process_identity, "_program_start", lambda pid: (b"", True) if pid == proc.pid else real(pid))
            started.extend([*psutil.Process(proc.pid).children(recursive=True), proc])
            return proc, line

        def wrap(set_user_id):
            hermes = tmp_path / "hermes"
            hermes.write_text("import time; time.sleep(120)", encoding="utf-8")
            wrapper, child = run(self.WRAPPER, "wrapper", "-u", "svc", "--", sys.executable, str(hermes), "serve",
                                 set_user_id=set_user_id)
            return wrapper, psutil.Process(int(child))

        def update():
            result = dashboard_procs._kill_stale_dashboard_processes(restart_managed=True, scope_home=str(home))
            return result, restarted

        yield SimpleNamespace(run=run, wrap=wrap, update=update)
        for proc in started:
            with contextlib.suppress(psutil.NoSuchProcess):
                proc.kill()
            if isinstance(proc, subprocess.Popen):
                proc.communicate()

    @staticmethod
    def _belongs_to_another_account(monkeypatch, pid):
        real, other = psutil.Process.uids, os.geteuid() + 1
        monkeypatch.setattr(psutil.Process, "uids", lambda self: SimpleNamespace(
            real=other, effective=other, saved=other) if self.pid == pid else real(self))

    def test_ordinary_program_restarts_and_one_with_set_user_id_permissions_does_not(self, backends, capsys):
        own, _ = backends.run("echo up; read line", "hermes", "serve", "--port", "1")
        argv = psutil.Process(own.pid).cmdline()
        special, _ = backends.run("echo up; read line", "hermes", "serve", "--port", "2", set_user_id=True)
        result, restarted = backends.update()
        assert result["killed"] == [own.pid] and restarted == [argv]
        assert special.poll() is None
        assert capsys.readouterr().out.count(f"PID {special.pid} running: its program was started with set-user-ID") == 1

    def test_ordinary_wrapper_restarts_once_without_naming_its_exited_child(self, backends, monkeypatch, capsys):
        wrapper, child = backends.wrap(set_user_id=False)
        argv = psutil.Process(wrapper.pid).cmdline()
        self._belongs_to_another_account(monkeypatch, child.pid)
        result, restarted = backends.update()
        assert result["killed"] == [wrapper.pid] and restarted == [argv]
        assert f"PID {child.pid} running" not in capsys.readouterr().out

    def test_set_user_id_wrapper_of_another_accounts_backend_stays_up_and_the_backend_is_named(
            self, backends, monkeypatch, capsys):
        wrapper, child = backends.wrap(set_user_id=True)
        self._belongs_to_another_account(monkeypatch, child.pid)
        result, restarted = backends.update()
        assert result["matched"] == [] and restarted == []
        assert wrapper.poll() is None and child.is_running()
        out = capsys.readouterr().out
        assert out.count(f"PID {child.pid} running: it runs as another account") == 1
        assert f"PID {wrapper.pid}" not in out

    def test_own_backend_behind_a_set_user_id_wrapper_restarts_from_its_own_command_line(self, backends, capsys):
        wrapper, child = backends.wrap(set_user_id=True)
        argv = child.cmdline()
        result, restarted = backends.update()
        assert result["killed"] == [child.pid] and restarted == [argv]
        assert f"PID {wrapper.pid}" not in capsys.readouterr().out
