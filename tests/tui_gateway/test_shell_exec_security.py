"""Security-boundary regressions for the TUI ``shell.exec`` RPC."""

from __future__ import annotations

import os
import subprocess

import pytest

from agent import redact, secret_scope
from terminal_backends import env_passthrough as ep
from tui_gateway import launch_profile_policy as lpp
from tui_gateway import server


def test_shell_exec_scrubs_child_env_and_force_redacts_rpc_output(monkeypatch):
    secret = "sk-shell-exec-secret-1234567890"
    captured = {}

    def fake_run(command, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=f"visible\n{secret}\n",
            stderr=f"diagnostic {secret}",
        )

    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    monkeypatch.setattr(redact, "_REDACT_ENABLED", False)
    monkeypatch.setattr(server.subprocess, "run", fake_run)

    response = server.handle_request(
        {"id": "security", "method": "shell.exec", "params": {"command": "echo safe"}}
    )

    assert "OPENROUTER_API_KEY" not in captured["env"]
    assert secret not in response["result"]["stdout"]
    assert secret not in response["result"]["stderr"]
    assert "visible" in response["result"]["stdout"]


@pytest.fixture
def shell_run(tmp_path, monkeypatch):
    """Launch home + secondary ``profiles/b`` on disk, clean multiplex/passthrough state, fake run."""
    root = tmp_path / "hermes_home"
    b = root / "profiles" / "b"
    b.mkdir(parents=True)
    (root / ".env").write_text("SHARED_TOKEN=launch-val\nLAUNCH_TOKEN=launch-only\nLAUNCH_SETTING=residue\n")
    (b / ".env").write_text("SHARED_TOKEN=b-val\n")
    for name, value in (("SHARED_TOKEN", "launch-val"), ("LAUNCH_TOKEN", "launch-only"), ("LAUNCH_SETTING", "residue")):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(server, "_hermes_home", root)
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr(lpp, "_snapshot", None)
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(ep, "_allowed_env_vars", set())
    calls = []
    monkeypatch.setattr(server.subprocess, "run", lambda command, **kw: calls.append(kw)
                        or subprocess.CompletedProcess(command, 0, stdout="", stderr=""))

    def run(**params):
        return server.handle_request({"id": "x", "method": "shell.exec", "params": {"command": "true", **params}})
    return root, b, calls, run


def test_shell_exec_multiplexed_launch_profile_resolves_passthrough(shell_run, monkeypatch):
    """#134343: once multiplexed, a skill-registered passthrough made every unscoped ``shell.exec``
    raise ``UnscopedSecretError``; the launch profile now binds its own frozen scope."""
    _root, _b, calls, run = shell_run
    monkeypatch.setenv("SKILL_SERVICE_TOKEN", "skill-launch-value")
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    ep.register_env_passthrough(["SKILL_SERVICE_TOKEN"])
    response = run()
    assert response["result"]["code"] == 0, response
    assert calls[0]["env"]["SKILL_SERVICE_TOKEN"] == "skill-launch-value"


def test_shell_exec_routes_profile_param_and_rejects_unknown(shell_run):
    _root, b, calls, run = shell_run
    ep.register_env_passthrough(["SHARED_TOKEN", "LAUNCH_TOKEN"])
    before = dict(os.environ)
    response = run(profile="b")
    assert response["result"]["code"] == 0, response
    env = calls[0]["env"]
    assert env["HERMES_HOME"] == str(b)
    assert env["SHARED_TOKEN"] == "b-val"  # the secondary's own value, never the launch one
    assert "LAUNCH_TOKEN" not in env and "LAUNCH_SETTING" not in env  # no launch residue
    assert dict(os.environ) == before

    response = run(profile="nope")
    assert response["error"]["code"] == 4064
    assert len(calls) == 1


def test_shell_exec_single_profile_keeps_process_env_passthrough(shell_run, monkeypatch):
    _root, _b, calls, run = shell_run
    monkeypatch.setenv("HERMES_SHELL_EXEC_PASSTHRU", "single-profile-value")
    ep.register_env_passthrough(["HERMES_SHELL_EXEC_PASSTHRU"])
    response = run()
    assert response["result"]["code"] == 0, response
    assert not secret_scope.is_multiplex_active()
    assert calls[0]["env"]["HERMES_SHELL_EXEC_PASSTHRU"] == "single-profile-value"
