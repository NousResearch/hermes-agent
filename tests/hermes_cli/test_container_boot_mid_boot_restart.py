"""A restart while the gateway is still booting must not turn its run intent into a permanent stop
(#159527): the reconciler records a legacy ``gateway_state: running`` as ``desired_state`` before
the gateway's own ``starting`` write can replace it."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli.container_boot import reconcile_profile_gateways

pytestmark = pytest.mark.platforms("linux")


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("hermes_cli.container_boot._read_container_argv", lambda: ())
    monkeypatch.setattr("hermes_cli.service_manager._chown_hermes", lambda path: None)


@pytest.mark.parametrize("seeded, expected", [("running", "started"), ("stopped", "registered")])
def test_a_restart_mid_boot_keeps_the_legacy_run_intent(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seeded: str, expected: str) -> None:
    from gateway.status import write_runtime_status

    home, scandir = tmp_path / "data", tmp_path / "svc"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Legacy shape (HERMES_GATEWAY_BOOTSTRAP_STATE=running seeds it): no desired_state.
    (home / "gateway_state.json").write_text(json.dumps({"gateway_state": seeded}) + "\n", encoding="utf-8")

    def boot():
        (action,) = [a for a in reconcile_profile_gateways(
            hermes_home=home, scandir=scandir, container_argv=()) if a.profile == "default"]
        return action.action

    assert boot() == expected
    write_runtime_status(gateway_state="starting")  # the gateway's first write; then the machine dies
    assert boot() == expected
    assert boot() == expected
    assert (scandir / "gateway-default" / "down").exists() is (expected == "registered")


def _boot(home: Path, scandir: Path) -> dict[str, str]:
    return {a.profile: a.action for a in reconcile_profile_gateways(
        hermes_home=home, scandir=scandir, container_argv=())}


def test_an_operator_stop_survives_the_next_boot_after_the_intent_was_recorded(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gateway.status import write_runtime_status
    from hermes_cli.service_manager import _write_gateway_desired_state

    home, scandir = tmp_path / "data", tmp_path / "svc"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "gateway_state.json").write_text(json.dumps({"gateway_state": "running"}), encoding="utf-8")

    assert _boot(home, scandir)["default"] == "started"
    write_runtime_status(gateway_state="running")  # the gateway loads the file with desired_state=running
    _write_gateway_desired_state("gateway-default", "stopped")  # what the s6 stop command persists
    write_runtime_status(gateway_state="stopped")  # the gateway's own shutdown write
    assert json.loads((home / "gateway_state.json").read_text(encoding="utf-8"))["desired_state"] == "stopped"
    assert _boot(home, scandir)["default"] == "registered"


def test_a_multiplexed_named_profile_keeps_its_legacy_state(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, scandir = tmp_path / "data", tmp_path / "svc"
    coder = home / "profiles" / "coder"
    coder.mkdir(parents=True)
    (coder / "SOUL.md").write_text("", encoding="utf-8")
    (coder / "gateway_state.json").write_text(json.dumps({"gateway_state": "running"}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))

    assert _boot(home, scandir) == {"default": "started", "coder": "registered"}
    assert "desired_state" not in json.loads((coder / "gateway_state.json").read_text(encoding="utf-8"))
