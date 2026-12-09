"""``gateway.supervisor_unit``: the systemd service whose main process a gateway is."""
import subprocess

import pytest

from gateway import supervisor_unit


def _completed(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


def _install(monkeypatch, cgroup_paths, main_pids) -> list[list[str]]:
    """Fake a process in *cgroup_paths* whose managers answer ``MainPID`` per *main_pids*
    (keyed by unit); returns the argv of every ``systemctl`` call made."""
    asked: list[list[str]] = []

    def fake_run(argv: list[str]) -> subprocess.CompletedProcess:
        asked.append(argv)
        pid = main_pids.get(argv[argv.index("show") + 1])
        return _completed() if pid is None else _completed(f"{pid}\n")

    monkeypatch.setattr(supervisor_unit, "unified_cgroup_paths", lambda pid: iter(cgroup_paths))
    monkeypatch.setattr(supervisor_unit, "_run_systemctl", fake_run)
    return asked


def _lookup():
    return supervisor_unit.lookup_owning_service_unit(4242)


def test_system_unit_whose_main_pid_matches_is_owned(monkeypatch):
    asked = _install(monkeypatch, ["/system.slice/hermes-agent.service"], {"hermes-agent.service": 4242})

    assert _lookup() == supervisor_unit.ServiceUnitLookup(
        supervisor_unit.ServiceUnit("hermes-agent.service", "system"), False)
    assert asked == [["systemctl", "show", "hermes-agent.service", "--property=MainPID", "--value"]]


def test_user_unit_is_asked_through_the_user_manager_only(monkeypatch):
    asked = _install(
        monkeypatch, ["/user.slice/user-1000.slice/user@1000.service/app.slice/hermes.service"],
        {"hermes.service": 4242})

    assert _lookup().unit == supervisor_unit.ServiceUnit("hermes.service", "user")
    assert asked == [["systemctl", "--user", "show", "hermes.service", "--property=MainPID", "--value"]]


def test_another_main_pid_means_the_process_is_no_services_main_process(monkeypatch):
    _install(monkeypatch, ["/system.slice/cron.service"], {"cron.service": 1})

    assert _lookup() == supervisor_unit.ServiceUnitLookup(None, True)


def test_scope_slice_or_path_without_a_service_leaf_is_outside_every_service(monkeypatch):
    asked = _install(
        monkeypatch,
        ["/user.slice/user-1000.slice/user@1000.service/app.slice/hermes-worker-1.scope",
         "/system.slice/system-foo.slice"],
        {})

    assert _lookup() == supervisor_unit.ServiceUnitLookup(None, True)
    assert asked == []


def test_unstated_scope_asks_both_managers_user_first(monkeypatch):
    asked = _install(monkeypatch, ["/init.scope/custom.service"], {"custom.service": 4242})

    assert _lookup().unit == supervisor_unit.ServiceUnit("custom.service", None)
    assert asked == [["systemctl", "--user", "show", "custom.service", "--property=MainPID", "--value"]]


def test_unreachable_user_manager_falls_through_to_the_system_manager(monkeypatch):
    asked: list[list[str]] = []

    def fake_run(argv: list[str]) -> subprocess.CompletedProcess:
        asked.append(argv)
        return _completed(returncode=1) if "--user" in argv else _completed("4242\n")

    monkeypatch.setattr(supervisor_unit, "unified_cgroup_paths", lambda pid: iter(["/init.scope/custom.service"]))
    monkeypatch.setattr(supervisor_unit, "_run_systemctl", fake_run)

    assert _lookup().unit == supervisor_unit.ServiceUnit("custom.service", None)
    assert [argv[:2] for argv in asked] == [["systemctl", "--user"], ["systemctl", "show"]]


def test_manager_that_did_not_answer_proves_nothing(monkeypatch):
    """Neither that the unit is ours nor that no unit is: the other verdict would drop or keep
    the home's recorded unit on a manager that merely failed to answer."""
    _install(monkeypatch, ["/system.slice/hermes-agent.service"], {})

    assert _lookup() == supervisor_unit.ServiceUnitLookup(None, False)


@pytest.mark.parametrize("failure", [FileNotFoundError("systemctl"), subprocess.TimeoutExpired("systemctl", 5)])
def test_unrunnable_systemctl_proves_nothing(monkeypatch, failure):
    def failing_run(argv, **kwargs):
        raise failure

    monkeypatch.setattr(supervisor_unit, "unified_cgroup_paths", lambda pid: iter(["/system.slice/hermes.service"]))
    monkeypatch.setattr(supervisor_unit.subprocess, "run", failing_run)

    assert _lookup() == supervisor_unit.ServiceUnitLookup(None, False)


def test_only_unified_cgroup_lines_are_paths(tmp_path, monkeypatch):
    cgroup = tmp_path / "cgroup"
    cgroup.write_text("12:pids:/user.slice/legacy.service\n0::/system.slice/hermes.service\n", encoding="utf-8")
    monkeypatch.setattr(supervisor_unit, "_cgroup_file", lambda pid: cgroup)

    assert list(supervisor_unit.unified_cgroup_paths(4242)) == ["/system.slice/hermes.service"]


def test_host_without_a_unified_cgroup_hierarchy_proves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor_unit, "_cgroup_file", lambda pid: tmp_path / "missing")

    assert list(supervisor_unit.unified_cgroup_paths(4242)) == []
    assert _lookup() == supervisor_unit.ServiceUnitLookup(None, False)


@pytest.mark.parametrize("path, expected", [
    ("/system.slice/system-foo.slice/foo@1.service", "system"),
    ("/user.slice/user-1000.slice/user@1000.service/app.slice/x.service", "user"),
    ("/init.scope", None),
])
def test_scope_of_cgroup_path(path, expected):
    assert supervisor_unit.scope_of_cgroup_path(path) == expected
