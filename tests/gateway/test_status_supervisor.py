"""``gateway_state.json`` names the supervisor (and, under systemd, the unit) that runs the gateway.

It is the only thing letting a client wait for that unit between two of its runs instead of
starting an unmanaged gateway that holds the host lock."""
import json
import os
import threading

import pytest

from gateway import control_socket, status, supervisor_unit

RECORDED = {"supervisor": "systemd", "supervisor_unit": "hermes-agent.service", "supervisor_scope": "system"}


def _stated():
    """What the gateway states once the unit lookup it started has answered."""
    stated = supervisor_unit.own_supervisor_fields()
    probe = supervisor_unit._supervisor_probe
    if probe is not None:
        probe.join(timeout=10)
        assert not probe.is_alive()
        stated = supervisor_unit.own_supervisor_fields()
    return stated


@pytest.fixture
def gateway_process(monkeypatch):
    """This process is the gateway: it owns the PID file of the isolated ``HERMES_HOME`` and runs
    under the supervisor the test picks through ``state``."""
    monkeypatch.setenv("_HERMES_GATEWAY", "1")
    monkeypatch.setattr(supervisor_unit, "_supervisor_fields", None)
    monkeypatch.setattr(supervisor_unit, "_supervisor_lookup_ended", False)
    monkeypatch.setattr(supervisor_unit, "_supervisor_probe", None)
    monkeypatch.setattr(supervisor_unit, "_supervisor_probed_at", float("-inf"))
    monkeypatch.setattr(status, "get_running_pid", lambda cleanup_stale=False: os.getpid())
    state = {"supervisor": "systemd", "unit": ("hermes-agent.service", "system"), "outside": False}
    monkeypatch.setattr(control_socket, "_detect_supervisor", lambda: state["supervisor"])
    monkeypatch.setattr(supervisor_unit, "lookup_owning_service_unit", lambda pid: supervisor_unit.ServiceUnitLookup(
        None if state["unit"] is None else supervisor_unit.ServiceUnit(*state["unit"]), state["outside"]))
    return state


@pytest.fixture
def status_file(monkeypatch):
    """A status file another gateway wrote, and no snapshot read yet in this process."""
    monkeypatch.setattr(status, "_runtime_status_state", None)
    monkeypatch.setattr(status, "_runtime_status_state_path", None)
    monkeypatch.setattr(supervisor_unit, "_supervisor_fields", None)
    path = status._get_runtime_status_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def cli_process(status_file, monkeypatch):
    """This process is no gateway of this home, so it states no supervisor of its own."""
    monkeypatch.delenv("_HERMES_GATEWAY", raising=False)


def test_the_unit_this_gateway_is_the_main_process_of_is_recorded(gateway_process):
    assert _stated() == RECORDED


def test_the_unit_is_looked_up_off_the_calling_thread(gateway_process, monkeypatch):
    """Status is published from the gateway's event loop, which must not wait on the service
    manager."""
    asked_on = []
    lookup = supervisor_unit.lookup_owning_service_unit

    def asked_elsewhere(pid):
        asked_on.append(threading.current_thread())
        return lookup(pid)

    monkeypatch.setattr(supervisor_unit, "lookup_owning_service_unit", asked_elsewhere)

    assert _stated() == RECORDED
    assert [thread.name for thread in asked_on] == ["hermes-supervisor-unit"]


def test_nothing_is_stated_until_the_lookup_has_named_the_unit(gateway_process, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def blocked(pid):
        entered.set()
        release.wait(10)
        return supervisor_unit.ServiceUnitLookup(
            supervisor_unit.ServiceUnit("hermes-agent.service", "system"), False)

    monkeypatch.setattr(supervisor_unit, "lookup_owning_service_unit", blocked)
    try:
        assert supervisor_unit.own_supervisor_fields() == {}
        assert entered.wait(10)
    finally:
        release.set()

    assert _stated() == RECORDED


def test_gateway_outside_every_service_states_no_unit_and_is_not_asked_again(gateway_process, monkeypatch):
    """Only a lookup that could not answer is worth repeating: one that proved the gateway is no
    service's main process never names a unit later."""
    gateway_process.update(unit=None, outside=True)
    asked = []
    monkeypatch.setattr(supervisor_unit, "lookup_owning_service_unit",
                        lambda pid: asked.append(pid) or supervisor_unit.ServiceUnitLookup(None, True))

    assert _stated() == {"supervisor": "systemd"}
    supervisor_unit._supervisor_probed_at -= supervisor_unit._SUPERVISOR_REPROBE_S
    assert supervisor_unit.own_supervisor_fields() == {"supervisor": "systemd"} and asked == [os.getpid()]


def test_gateway_outside_every_service_replaces_the_recorded_unit_on_disk(gateway_process, status_file):
    """A gateway started by hand from a shell that runs under a unit keeps that launch's
    ``INVOCATION_ID``, so it reads as systemd-run although no unit brings it back: the unit the
    gateway before recorded must not be followed once this one owns the home."""
    status_file.write_text(json.dumps({"pid": 1, **RECORDED}), encoding="utf-8")
    gateway_process.update(unit=None, outside=True)
    assert _stated() == {"supervisor": "systemd"}

    assert status.write_runtime_status(gateway_state="running", load_existing=False, wait_timeout=5)
    assert {key: status.read_runtime_status()[key] for key in supervisor_unit.SUPERVISOR_KEYS} == {
        "supervisor": "systemd", "supervisor_unit": None, "supervisor_scope": None}


def test_lookup_that_names_no_unit_is_repeated_later(gateway_process, monkeypatch):
    """A slow manager answering once with nothing must not leave the home without its unit for
    the rest of the gateway's run."""
    gateway_process["unit"] = None
    asked = []
    monkeypatch.setattr(supervisor_unit, "lookup_owning_service_unit",
                        lambda pid: asked.append(pid) or supervisor_unit.ServiceUnitLookup(None, False))

    assert _stated() == {}
    assert supervisor_unit.own_supervisor_fields() == {} and asked == [os.getpid()]

    supervisor_unit._supervisor_probed_at -= supervisor_unit._SUPERVISOR_REPROBE_S

    assert _stated() == {} and asked == [os.getpid()] * 2


@pytest.mark.parametrize("supervisor", ["manual", "launchd", "desktop", "external"])
def test_other_supervisors_are_recorded_without_a_unit(gateway_process, supervisor):
    gateway_process["supervisor"] = supervisor

    assert supervisor_unit.own_supervisor_fields() == {"supervisor": supervisor}
    assert supervisor_unit._supervisor_probe is None


def test_process_that_does_not_own_the_pid_file_records_nothing(monkeypatch):
    monkeypatch.setenv("_HERMES_GATEWAY", "1")
    monkeypatch.setattr(supervisor_unit, "_supervisor_fields", None)
    monkeypatch.setattr(status, "get_running_pid", lambda cleanup_stale=False: 1)
    monkeypatch.setattr(control_socket, "_detect_supervisor",
                        lambda: pytest.fail("a process that is not the gateway stated a supervisor"))

    assert supervisor_unit.own_supervisor_fields() == {}
    assert supervisor_unit._supervisor_fields is None


def test_cli_process_records_nothing_even_when_it_is_a_unit_of_its_own(monkeypatch):
    monkeypatch.delenv("_HERMES_GATEWAY", raising=False)
    monkeypatch.setattr(supervisor_unit, "_supervisor_fields", None)
    monkeypatch.setattr(status, "get_running_pid", lambda cleanup_stale=False: pytest.fail("PID file consulted"))
    monkeypatch.setattr(control_socket, "_detect_supervisor", lambda: pytest.fail("launch context consulted"))

    assert supervisor_unit.own_supervisor_fields() == {}


def test_supervisor_is_read_once_per_gateway(gateway_process, monkeypatch):
    first = _stated()
    monkeypatch.setattr(control_socket, "_detect_supervisor", lambda: pytest.fail("supervisor read twice"))

    assert supervisor_unit.own_supervisor_fields() == first


def test_unreadable_launch_context_records_nothing(gateway_process, monkeypatch):
    def broken():
        raise OSError("launch context unreadable")

    monkeypatch.setattr(control_socket, "_detect_supervisor", broken)

    assert supervisor_unit.own_supervisor_fields() == {}
    assert supervisor_unit._supervisor_fields is None


def test_fresh_record_keeps_the_unit_the_previous_gateway_wrote(status_file, cli_process):
    status_file.write_text(json.dumps({"pid": 1, "gateway_state": "stopped", "exit_reason": "restart", **RECORDED}),
                           encoding="utf-8")

    _, payload, _ = status._prepare_runtime_status_update(load_existing=False)

    assert {key: payload[key] for key in RECORDED} == RECORDED
    assert payload["gateway_state"] == "starting" and payload["exit_reason"] is None


def test_switch_to_an_unmanaged_gateway_drops_the_recorded_unit(status_file, cli_process, monkeypatch):
    """On disk, not only in the snapshot: later updates are laid over the file, so a key merely
    left out of the snapshot would stay in it beside the new ``supervisor``."""
    status_file.write_text(json.dumps({"pid": 1, **RECORDED}), encoding="utf-8")
    monkeypatch.setattr(supervisor_unit, "_supervisor_fields", {"supervisor": "manual"})

    assert status.write_runtime_status(gateway_state="stopped", load_existing=False, wait_timeout=5)
    assert {key: status.read_runtime_status()[key] for key in supervisor_unit.SUPERVISOR_KEYS} == {
        "supervisor": "manual", "supervisor_unit": None, "supervisor_scope": None}


def test_supervised_gateway_states_its_own_unit_over_an_older_record(gateway_process, status_file):
    status_file.write_text(json.dumps({"pid": 1, "supervisor": "launchd"}), encoding="utf-8")

    _, payload, _ = status._prepare_runtime_status_update(load_existing=False)
    assert payload["supervisor"] == "launchd"

    assert _stated() == RECORDED
    _, payload, _ = status._prepare_runtime_status_update(load_existing=False)
    assert {key: payload[key] for key in RECORDED} == RECORDED


def test_gateway_that_has_not_named_its_unit_leaves_the_recorded_one(gateway_process, status_file):
    status_file.write_text(json.dumps({"pid": 1, **RECORDED}), encoding="utf-8")
    gateway_process["unit"] = None

    _, payload, _ = status._prepare_runtime_status_update(load_existing=False)
    assert {key: payload[key] for key in RECORDED} == RECORDED

    assert _stated() == {}
    _, payload, _ = status._prepare_runtime_status_update(load_existing=False)
    assert {key: payload[key] for key in RECORDED} == RECORDED


def test_written_status_carries_the_supervisor(gateway_process):
    assert _stated() == RECORDED

    assert status.write_runtime_status(gateway_state="running", load_existing=False, wait_timeout=5)
    assert {key: status.read_runtime_status()[key] for key in RECORDED} == RECORDED
