"""A home whose gateway runs under a unit Hermes did not name.

Between two of that unit's runs a client must wait for it (or start it, or refuse with the unit's
name) rather than fall through to an unmanaged gateway that holds the host lock. Regression for
the 2026-12-08 exit-75 restart storm, in which 705 restarts of ``hermes-agent.service`` met such
a gateway.
"""
import json
import subprocess
import time
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_runtime_service_supervisor as supervisor

RECORDED = {"supervisor": "systemd", "supervisor_unit": "hermes-agent.service", "supervisor_scope": "system"}
SHOW = ("systemctl", "show", "hermes-agent.service", "--no-pager", f"--property={supervisor._PROPERTIES}")


def _properties(state, load="loaded", unit_file="enabled"):
    return f"LoadState={load}\nActiveState={state}\nSubState=auto-restart\nUnitFileState={unit_file}\nMainPID=0\n"


def _started_by(*scope):
    return ("systemctl", *scope, "--no-ask-password", "start", "hermes-agent.service")


@pytest.fixture
def managed(tmp_path):
    """A home whose status file names ``hermes-agent.service``; ``calls`` collects every systemctl
    argv the lookup makes, ``answer`` is what the manager returns for ``show``."""
    answer = {"returncode": 0, "stdout": _properties("activating")}
    calls: list[tuple[str, ...]] = []

    def run(argv, deadline):
        calls.append(tuple(argv))
        return subprocess.CompletedProcess(args=argv, returncode=answer["returncode"],
                                           stdout=answer["stdout"], stderr="")

    def systemctl_cmd(system):
        return ("systemctl", "--user") if not system else ("systemctl",)

    home = tmp_path / "default"
    home.mkdir()
    (home / "gateway_state.json").write_text(json.dumps(RECORDED), encoding="utf-8")
    return SimpleNamespace(home=home, calls=calls, answer=answer, run=run, systemctl_cmd=systemctl_cmd)


def _lookup(managed, run=None):
    return supervisor.recorded_systemd(managed.home, time.monotonic() + 30,
                                       run=run or managed.run, systemctl_cmd=managed.systemctl_cmd)


@pytest.mark.parametrize("state, running", [
    # auto-restart: the unit is between two runs
    ("activating", True),
    # booting: the gateway has not claimed the host lock yet
    ("active", True),
    ("reloading", True),
    # stopped: a client may start it, exactly as a unit Hermes installed
    ("inactive", False),
])
def test_unit_state_decides_whether_the_client_waits_or_starts(managed, state, running):
    managed.answer["stdout"] = _properties(state)

    assert _lookup(managed) == supervisor.ExistingService("systemd", _started_by(), running)
    assert managed.calls == [SHOW]


def test_failed_unit_is_refused_by_name(managed):
    managed.answer["stdout"] = _properties("failed")

    with pytest.raises(supervisor.RuntimeStartError) as refusal:
        _lookup(managed)

    assert refusal.value.reason == "service_failed"
    assert "hermes-agent.service" in refusal.value.detail


def test_draining_unit_is_refused_by_name(managed):
    managed.answer["stdout"] = _properties("deactivating")

    with pytest.raises(supervisor.RuntimeStartError) as refusal:
        _lookup(managed)

    assert refusal.value.reason == "service_draining"
    assert "hermes-agent.service" in refusal.value.detail


def test_unknown_unit_state_is_refused_by_name(managed):
    managed.answer["stdout"] = _properties("maintenance")

    with pytest.raises(supervisor.RuntimeStartError) as refusal:
        _lookup(managed)

    assert refusal.value.reason == "service_state_unknown"
    assert "hermes-agent.service" in refusal.value.detail


def test_masked_unit_is_refused_by_name(managed):
    # As the manager reports a masked unit: LoadState is ``masked``, never ``loaded``.
    managed.answer["stdout"] = _properties("inactive", load="masked")

    with pytest.raises(supervisor.RuntimeStartError) as refusal:
        _lookup(managed)

    assert refusal.value.reason == "service_masked"
    assert "hermes-agent.service" in refusal.value.detail


def test_unit_the_manager_cannot_load_is_refused_by_name(managed):
    managed.answer["stdout"] = _properties("inactive", load="bad-setting")

    with pytest.raises(supervisor.RuntimeStartError) as refusal:
        _lookup(managed)

    assert refusal.value.reason == "service_failed"
    assert "hermes-agent.service" in refusal.value.detail


def test_removed_unit_leaves_the_home_unmanaged(managed):
    managed.answer["stdout"] = _properties("inactive", load="not-found")

    assert _lookup(managed) is None


def test_manager_that_cannot_answer_leaves_the_home_unmanaged(managed):
    def no_systemctl(argv, deadline):
        raise FileNotFoundError("systemctl")

    assert _lookup(managed, run=no_systemctl) is None


def test_manager_no_bus_reaches_leaves_the_home_unmanaged(managed):
    managed.answer.update(returncode=1, stdout="")

    assert _lookup(managed) is None
    assert managed.calls == [SHOW]


def test_manager_that_never_answers_is_no_verdict(managed):
    """A hanging manager is the client's deadline, not a home without a unit (which an unmanaged
    gateway would then take over)."""
    def hangs(argv, deadline):
        raise subprocess.TimeoutExpired(argv, 30)

    with pytest.raises(subprocess.TimeoutExpired):
        _lookup(managed, run=hangs)


def test_spent_client_deadline_is_never_a_home_without_a_unit(managed):
    """The lookup runs under the client's budget (``gateway_runtime_service._run``), whose expiry
    is a ``TimeoutError``: an OSError, which a handler for a missing manager would swallow."""
    from hermes_cli import gateway_runtime_service as svc

    with pytest.raises(TimeoutError):
        supervisor.recorded_systemd(managed.home, time.monotonic() - 1, run=svc._run,
                                    systemctl_cmd=managed.systemctl_cmd)
    assert managed.calls == []


def test_user_unit_is_asked_through_the_user_manager_only(managed):
    (managed.home / "gateway_state.json").write_text(json.dumps({**RECORDED, "supervisor_scope": "user"}),
                                                     encoding="utf-8")

    assert _lookup(managed) == supervisor.ExistingService("systemd", _started_by("--user"), True)
    assert managed.calls == [("systemctl", "--user",) + SHOW[1:]]


def test_unstated_scope_asks_the_user_manager_then_the_system_manager(managed):
    (managed.home / "gateway_state.json").write_text(json.dumps({**RECORDED, "supervisor_scope": None}),
                                                     encoding="utf-8")
    original = managed.run

    def answer_per_manager(argv, deadline):
        if "--user" in argv:
            # e.g. a client started by a system unit has no user bus
            managed.calls.append(tuple(argv))
            return subprocess.CompletedProcess(args=argv, returncode=1, stdout="", stderr="Failed to connect to bus")
        return original(argv, deadline)

    assert _lookup(managed, run=answer_per_manager) == supervisor.ExistingService("systemd", _started_by(), True)
    assert managed.calls == [("systemctl", "--user",) + SHOW[1:], SHOW]


@pytest.mark.parametrize("fields", [
    {"supervisor": "manual"},
    {"supervisor": "launchd"},
    {"supervisor": None},
    {"supervisor_unit": None},
    {"supervisor_unit": "hermes-agent"},
    {"supervisor_unit": "-restart.service"},
    {"supervisor_unit": "a b.service"},
    {"supervisor_unit": "../hermes-agent.service"},
    {"supervisor_unit": "a;id.service"},
    {"supervisor_unit": ""},
    {"supervisor_unit": ".service"},
])
def test_record_that_does_not_name_a_plain_service_unit_is_ignored(managed, fields):
    (managed.home / "gateway_state.json").write_text(json.dumps({**RECORDED, **fields}), encoding="utf-8")

    assert _lookup(managed) is None
    assert managed.calls == []


def test_unreadable_status_file_is_no_record(managed):
    (managed.home / "gateway_state.json").write_text("{not json", encoding="utf-8")

    assert _lookup(managed) is None
    assert managed.calls == []


def test_home_without_a_record_never_asks_the_manager(tmp_path):
    home = tmp_path / "default"
    home.mkdir()

    def unexpected(argv, deadline):
        pytest.fail("the service manager was asked about a home that never recorded a unit")

    assert supervisor.recorded_systemd(home, time.monotonic() + 30, run=unexpected,
                                       systemctl_cmd=lambda system: ("systemctl",)) is None
