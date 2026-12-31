"""A lifecycle match does not establish which host or service will be affected."""

import json

import pytest

from tools.terminal_tool_guards import gateway_lifecycle_block


@pytest.mark.parametrize("target", ["worker.example", "localhost", "$TARGET"])
def test_ssh_script_rejection_does_not_prescribe_restarting_local_gateway(tmp_path, monkeypatch, target):
    from gateway import systemd_scope

    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    script = tmp_path / "deploy.sh"
    script.write_text(
        f'#!/bin/sh\nssh "{target}" bash -s <<REMOTE\n'
        "systemctl restart hermes-gateway@worker\nREMOTE\n"
    )
    blocked = gateway_lifecycle_block(
        command="bash deploy.sh", env=None, env_type="local", cwd=str(tmp_path),
        workdir=None, session_key="target-diagnostic-test",
    )
    assert blocked is not None
    result = json.loads(blocked)
    assert result["exit_code"] == 1
    assert "hermes gateway restart" not in result["error"]
    assert "target host" in result["error"]
    assert "separate shell" in result["error"]
