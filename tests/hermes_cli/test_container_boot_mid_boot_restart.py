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
    # What HERMES_GATEWAY_BOOTSTRAP_STATE seeds on a fresh volume: no desired_state.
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
