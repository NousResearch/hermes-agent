"""Windows relaunch of the backends ``hermes update`` stops.

Windows has no systemd or launchd owner to restart a stopped backend, so the update brings each one
back from its own argv and reports the ones it does not. Every test here needs the interpreter to be
on Windows (``sys.platform`` picks the kill and snapshot path; ``windows_detach_flags()`` reads the
real host), so each is ``platforms("windows")`` and runs in the Windows lane instead of faking the host.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from hermes_cli import _subprocess_compat, dashboard_procs, gateway_migrate_backends_windows, main_dashboard


def _argv(port: int) -> list[str]:
    return [r"C:\h\tools\python\python.exe", "-I", r"C:\h\bin\hermes.exe", "dashboard", "--no-open",
            "--port", str(port)]


def _fake_kill(pids, killed, failed):
    killed.extend(pids)


def _stop(argvs: dict[int, list[str] | None], *, restart_managed: bool = True, environ: dict | None = None,
          parents: dict[int, int] | None = None):
    """Run the stop path over *argvs* (PID -> argv read from the process, None when unreadable). With
    *environ* (every process's exec-time environment) each home is resolved for real instead of unknown.
    *parents* maps a PID to its parent PID (none by default)."""
    homes = (patch.object(dashboard_procs, "_pid_environ", return_value=environ) if environ is not None
             else patch.object(dashboard_procs, "_hermes_home_for_pid", return_value=None))
    with patch.object(main_dashboard, "_restart_managed_dashboard_service", return_value=False), \
         patch.object(main_dashboard, "_find_stale_dashboard_pids", return_value=list(argvs)) as find, \
         patch.object(dashboard_procs, "_lock_owned_serve_pids", return_value=set()), \
         patch.object(dashboard_procs, "_kill_pids_windows", side_effect=_fake_kill), \
         patch.object(dashboard_procs, "_windows_cmdline_for_pid", side_effect=lambda pid: argvs[pid]), \
         homes, \
         patch.object(gateway_migrate_backends_windows, "_ppid", side_effect=(parents or {}).get), \
         patch.object(main_dashboard, "_respawn_dashboard_processes", return_value=[]) as respawn:
        result = dashboard_procs._kill_stale_dashboard_processes(restart_managed=restart_managed)
    return result, respawn, find


def _respawn_with_popen(tmp_path, monkeypatch, popen_cls) -> list[list[str]]:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    with patch.object(main_dashboard.subprocess, "Popen", popen_cls), \
         patch.object(main_dashboard.time, "sleep"):
        return main_dashboard._respawn_dashboard_processes([_argv(9230)])


@pytest.mark.platforms("windows")
class TestWindowsRelaunchAfterUpdate:
    """A stopped, never-relaunched backend leaves its address dark."""

    def test_a_stopped_windows_backend_is_respawned_from_its_argv(self, capsys):
        result, respawn, _ = _stop({4242: _argv(9230)})

        respawn.assert_called_once_with([_argv(9230)])
        assert result["killed"] == [4242] and result["unrecovered"] == []
        assert "when you're ready" not in capsys.readouterr().out

    def test_an_unreadable_windows_backend_is_still_reported_unrecovered(self):
        result, respawn, _ = _stop({4242: None})

        respawn.assert_not_called()
        assert result["unrecovered"] == [4242]

    def test_without_restart_managed_nothing_is_respawned(self):
        """``hermes dashboard --stop`` stops and never relaunches."""
        _result, respawn, _ = _stop({4242: _argv(9230)}, restart_managed=False)

        respawn.assert_not_called()

    def test_the_respawn_is_detached_the_windows_way(self, tmp_path, monkeypatch):
        """``start_new_session`` does nothing on Windows: the child stayed on the update's console and job
        and died with them. The respawn uses the Windows detach flags instead."""
        seen: list[dict] = []

        class _FakePopen:
            def __init__(self, cmd, **kwargs):
                seen.append(kwargs)

            def poll(self):
                return None

        assert _respawn_with_popen(tmp_path, monkeypatch, _FakePopen) == []
        assert seen and seen[0].get("creationflags") == _subprocess_compat.windows_detach_flags()
        assert "start_new_session" not in seen[0]


@pytest.mark.platforms("windows")
class TestWindowsRelaunchReview:
    """Every stopped Windows backend is relaunched or reported; Desktop's own backends are left to Desktop."""

    def test_a_second_endpoint_of_one_home_is_reported_not_silently_dropped(self):
        result, respawn, _ = _stop({1001: _argv(9230), 1002: _argv(9231)})
        respawn.assert_called_once_with([_argv(9230)])
        assert result["unrecovered"] == [1002]

    def test_desktops_port_zero_backend_is_stopped_but_neither_relaunched_nor_reported(self):
        result, respawn, _ = _stop({1001: _argv(0)})
        respawn.assert_not_called()
        assert result["killed"] == [1001] and result["unrecovered"] == []

    def test_a_backend_desktop_names_as_its_own_is_not_touched(self, monkeypatch):
        """Desktop's updater passes HERMES_DESKTOP_CHILD_PID: those PIDs are excluded from the scan, as on
        POSIX, so they are never stopped or relaunched here."""
        monkeypatch.setenv("HERMES_DESKTOP_CHILD_PID", "1001")
        _result, _respawn, find = _stop({})
        assert 1001 in (find.call_args.kwargs.get("exclude_pids") or set())

    def test_a_job_that_refuses_breakaway_is_said_out_loud(self, tmp_path, monkeypatch, capsys):
        flags: list = []

        class _FakePopen:
            def __init__(self, cmd, **kwargs):
                flags.append(kwargs.get("creationflags"))
                if len(flags) == 1:
                    exc = PermissionError("job policy")
                    exc.winerror = 5
                    raise exc

            def poll(self):
                return None

        assert _respawn_with_popen(tmp_path, monkeypatch, _FakePopen) == []
        assert flags == [_subprocess_compat.windows_detach_flags(),
                         _subprocess_compat.windows_detach_flags_without_breakaway()]
        out = capsys.readouterr().out
        assert "may stop when this window closes" in out and "start it again with:" in out

    @pytest.mark.parametrize("work_first", [True, False])
    def test_an_explicit_profile_backend_never_takes_this_homes_slot(self, tmp_path, monkeypatch, work_first):
        """``-p work`` in the argv decides that backend's home, as on POSIX: whatever the scan order, the
        update brings back this home's dashboard rather than another profile's."""
        root = tmp_path / "Local" / "hermes"
        monkeypatch.setenv("HERMES_HOME", str(root))
        own, work = _argv(9230), [*_argv(9231)[:3], "-p", "work", *_argv(9231)[3:]]
        argvs = {1001: work, 1002: own} if work_first else {1001: own, 1002: work}
        result, respawn, _ = _stop(argvs, environ={"LOCALAPPDATA": str(tmp_path / "Local")})
        respawn.assert_called_once_with([own])
        assert result["unrecovered"] == [1001 if work_first else 1002]

    def test_the_hermes_exe_launcher_and_its_child_are_one_backend(self):
        """A hand-started ``hermes dashboard`` is the ``hermes.exe`` launcher plus its Python child with the
        same hermes argv. Only the child is stopped and relaunched; the pair is never reported as one
        backend brought back and one left down."""
        launcher, child = [r"C:\h\bin\hermes.exe", *_argv(9230)[3:]], _argv(9230)
        result, respawn, _ = _stop({1001: launcher, 1002: child}, parents={1002: 1001})
        respawn.assert_called_once_with([child])
        assert result["killed"] == [1002] and result["unrecovered"] == []
