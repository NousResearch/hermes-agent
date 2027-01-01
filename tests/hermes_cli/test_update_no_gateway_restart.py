"""The PM completion child honors --no-gateway-restart without skipping preparation (#93649)."""
import argparse
import json
import shutil

import pytest

from hermes_cli import update_completion
from hermes_cli.subcommands.update import build_update_parser
from tests.hermes_cli.test_update_completion_process import transition


@pytest.mark.parametrize(("resume", "parked", "notice"), [
    pytest.param({"resume_needed": True, "profiles": {"work": 123}}, False, "paused", id="paused"),
    pytest.param({"resume_needed": True, "profiles": {"work": 123}}, True, "paused", id="parked"),
    pytest.param({"resume_needed": True, "services": ["worker"]}, False, "paused", id="service"),
    pytest.param({"resume_needed": True, "unmapped": [{"pid": 123, "argv": ["gateway"]}]},
                 False, "paused", id="unmapped"),
    pytest.param({"resume_needed": True, "cold_start_if_installed": True, "profiles": {"work": 123}},
                 False, "paused", id="adopted"),
    pytest.param({"resume_needed": True, "cold_start_if_installed": True}, False, "cold", id="installed"),
    pytest.param({"resume_needed": True, "cold_start_profiles": {"work": "v1"}}, False, "cold", id="attested"),
    pytest.param({"resume_needed": True, "profiles": {"work": 123}, "cold_start_profiles": {"other": "v1"}},
                 False, "both", id="paused-and-attested"),
    pytest.param({"resume_needed": False, "cold_start_if_installed": True}, False, None, id="settled"),
    pytest.param(None, False, None, id="none"),
])
def test_restart_deferral_crosses_real_completion_process(transition, capsys, resume, parked, notice):  # health: allow F811 -- pytest injects the imported transition fixture by name
    root, _git, _old, _new, request = transition
    request["windows_resume"] = resume
    recovery = bool(resume and resume["resume_needed"])
    if parked:
        request["completion_message"] = "Local changes left in the stash."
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

    assert result["exit_code"] == (1 if parked else 0)
    if not parked:
        assert result["receipt"]["outcome"] == "success"
    output = capsys.readouterr().out
    assert "Fleet restart deferred" in output
    assert ("Windows gateway recovery" in output) is recovery
    assert ("paused gateways" in output) is (notice in ("paused", "both"))
    assert ("already stopped" in output) is (notice in ("cold", "both"))
    if recovery:
        assert result["windows_resume"]["resume_needed"] is False
    records = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    events = [row["name"] for row in records]
    assert {"prepare", "build", "maintenance", "deferred"} <= set(events)
    assert events.count("emergency_resume") == int(recovery)
    assert {row["ok"] for row in records if row["name"] == "exit_marker"} == {not parked}
    assert "restart" not in events and "verify" not in events
    assert marker.read_text() == "pending"
