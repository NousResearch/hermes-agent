"""The PM completion child honors --no-gateway-restart without skipping preparation (#93649)."""
import argparse
import json
import shutil
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_windows, main, profiles, update_cmd, update_cmd_windows, update_completion
from hermes_cli.subcommands.update import build_update_parser
from tests.hermes_cli.test_update_completion_process import transition


def test_restart_deferral_crosses_real_completion_process(transition):
    root, _git, _old, _new, request = transition
    parser = argparse.ArgumentParser()
    build_update_parser(parser.add_subparsers(), cmd_update=lambda args: None)
    request["no_gateway_restart"] = parser.parse_args(["update", "--no-gateway-restart"]).no_gateway_restart
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    receipt = root / "hermes_cli/update_receipt.py"
    with receipt.open("a", encoding="utf-8") as stream:
        stream.write("\nfrom hermes_cli.probe import event\ndef record_skip(*args): event('deferred')\n")
    marker = root / "fleet_restart_pending"
    marker.write_text("pending", encoding="utf-8")

    result = update_completion.run_completion(request)

    assert result["exit_code"] == 0
    assert result["receipt"]["outcome"] == "success"
    assert result["windows_resume"]["resume_needed"] is False
    events = [json.loads(line)["name"] for line in (root / "events.jsonl").read_text().splitlines()]
    assert {"prepare", "build", "maintenance", "deferred", "emergency_resume"} <= set(events)
    assert "restart" not in events and "verify" not in events
    assert marker.read_text() == "pending"


@pytest.mark.parametrize("desktop", [False, True])
@pytest.mark.parametrize("deferred", [True, False])
def test_deferral_does_not_start_a_stopped_windows_gateway(monkeypatch, tmp_path, deferred, desktop):
    """An installed but stopped gateway stays stopped with --no-gateway-restart."""
    started = []
    monkeypatch.setattr(main, "_is_windows", lambda: True)
    monkeypatch.setattr(update_cmd_windows, "_discover_windows_gateways", lambda: ({}, [], set(), []))
    monkeypatch.setattr(gateway_windows, "is_installed", lambda: True)
    monkeypatch.setattr(update_cmd, "_desktop_owns_gateway_lifecycle", lambda: desktop)
    # Desktop ownership: the active and one other profile attest a gateway that died.
    monkeypatch.setattr(gateway_windows, "attested_death_generation", lambda *a, **k: "gen")
    monkeypatch.setattr(profiles, "profiles_to_serve", lambda **k: [("beta", tmp_path)])
    monkeypatch.setattr(update_cmd_windows, "_cold_start_attested_profiles",
                        lambda token: started.extend(token.get("cold_start_profiles", {})))
    monkeypatch.setattr(main, "_refresh_windows_gateway_launchers", lambda: None)
    monkeypatch.setattr(main, "_cold_start_windows_gateway_after_update",
                        lambda token=None: started.append(True) or True)

    token = update_cmd._pause_gateways_for_update(SimpleNamespace(no_gateway_restart=deferred, force=False))
    update_cmd._resume_windows_gateways_after_update(token)

    assert started == ([] if deferred else [True, "beta"] if desktop else [True])
