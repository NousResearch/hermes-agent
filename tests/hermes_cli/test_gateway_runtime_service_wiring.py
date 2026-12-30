"""``_systemd`` falls through to the unit the home's supervised gateway recorded.

With no unit file under the name Hermes installs, a home whose ``gateway_state.json`` names a unit
is answered from that record instead of by an unmanaged gateway."""
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import gateway, gateway_runtime_service as svc, service_manager
from hermes_cli import gateway_runtime_service_supervisor as supervisor

SHOW = ("systemctl", "show", "hermes-agent.service", "--no-pager", f"--property={supervisor._PROPERTIES}")


@pytest.fixture
def managed(tmp_path, monkeypatch):
    answer = {"returncode": 0, "stdout": "LoadState=loaded\nActiveState=activating\nSubState=auto-restart\n"
                                         "UnitFileState=enabled\nMainPID=0\n"}
    calls: list[tuple[str, ...]] = []

    def run(argv, deadline, **kwargs):
        calls.append(tuple(argv))
        return subprocess.CompletedProcess(args=argv, returncode=answer["returncode"],
                                           stdout=answer["stdout"], stderr="")

    monkeypatch.setattr(svc, "_run", run)
    monkeypatch.setattr(gateway, "_systemctl_cmd", lambda system: ("systemctl", "--user") if not system else ("systemctl",))
    monkeypatch.setattr(service_manager, "_s6_running", lambda: False)
    monkeypatch.setattr(svc, "_exists", lambda unit_file: False)
    home = tmp_path / "default"
    home.mkdir()
    (home / "gateway_state.json").write_text(json.dumps({
        "supervisor": "systemd", "supervisor_unit": "hermes-agent.service", "supervisor_scope": "system"}),
        encoding="utf-8")
    return SimpleNamespace(home=home, calls=calls, answer=answer)


def test_home_with_only_a_recorded_unit_waits_for_it(managed):
    service = svc._systemd(managed.home, time.monotonic() + 30)

    assert service == svc.ExistingService("systemd", ("systemctl", "--no-ask-password", "start", "hermes-agent.service"), True)
    assert managed.calls == [SHOW]


def test_masked_recorded_unit_is_refused_through_the_lookup(managed):
    managed.answer["stdout"] = "LoadState=masked\nActiveState=inactive\n"

    with pytest.raises(svc.RuntimeStartError) as refusal:
        svc._systemd(managed.home, time.monotonic() + 30)

    assert refusal.value.reason == "service_masked"
    assert "hermes-agent.service" in refusal.value.detail


@pytest.mark.parametrize("state, running", [("inactive", False), ("failed", None)])
def test_stopped_recorded_unit_is_started_and_a_failed_one_refused_through_the_lookup(managed, state, running):
    managed.answer["stdout"] = f"LoadState=loaded\nActiveState={state}\n"

    if running is None:
        with pytest.raises(svc.RuntimeStartError) as refusal:
            svc._systemd(managed.home, time.monotonic() + 30)
        assert (refusal.value.reason, refusal.value.detail) == (
            "service_failed", "the gateway of this home runs as hermes-agent.service, which failed; "
            "see: systemctl status hermes-agent.service")
        return

    service = svc._systemd(managed.home, time.monotonic() + 30)

    assert service == svc.ExistingService(
        "systemd", ("systemctl", "--no-ask-password", "start", "hermes-agent.service"), running)
    assert managed.calls == [SHOW]


def test_home_without_a_recorded_unit_still_starts_an_unmanaged_gateway(managed, monkeypatch):
    from hermes_cli import gateway_runtime as runtime, gateway_runtime_start as start
    from hermes_cli import gateway_runtime_multiplex

    (managed.home / "gateway_state.json").unlink()
    monkeypatch.setattr(runtime, "discover_gateway_endpoint", lambda *a, **k: runtime.GatewayDiscovery("absent"))
    monkeypatch.setattr(gateway_runtime_multiplex, "multiplexer_serves_home", lambda home: None)
    monkeypatch.setattr(gateway_runtime_multiplex, "implied_host_root", lambda home: None)
    spawned = []
    monkeypatch.setattr(start, "spawn_unmanaged_gateway", lambda target, **k: spawned.append(Path(target)))

    runtime.ensure_gateway_runtime(managed.home, timeout=0.3)

    assert spawned == [managed.home.resolve()]
    assert managed.calls == []


def test_client_connecting_between_two_unit_runs_never_starts_an_unmanaged_gateway(managed, monkeypatch):
    """The 2026-12-08 storm: the unit sits in its restart delay, a client connects, and no rival
    gateway takes the host lock from it."""
    from hermes_cli import gateway_runtime as runtime, gateway_runtime_start as start

    monkeypatch.setattr(runtime, "discover_gateway_endpoint", lambda *a, **k: runtime.GatewayDiscovery("absent"))
    monkeypatch.setattr(start, "spawn_unmanaged_gateway",
                        lambda target, **k: pytest.fail("an unmanaged gateway took the host lock"))

    result = runtime.ensure_gateway_runtime(managed.home, timeout=0.3)

    assert (result.state, result.reason_code) == ("starting", "deadline")
    assert managed.calls == [SHOW]


def test_unit_file_hermes_installed_itself_still_comes_first(managed, monkeypatch):
    monkeypatch.setattr(svc, "_exists", lambda unit_file: True)
    managed.answer["returncode"] = 1

    with pytest.raises(svc.RuntimeStartError) as refusal:
        svc._systemd(managed.home, time.monotonic() + 30)

    assert refusal.value.reason == "service_manager_unavailable"
    assert all("hermes-agent.service" not in call for call in managed.calls)
    assert any(call[3] == f"hermes-gateway-{svc.service_suffix(managed.home)}.service" for call in managed.calls)
