"""A sandbox backend is provisioned only after the command's approval: a refused command starts nothing."""
import json

import pytest

from tools import terminal_tool as tt


@pytest.fixture
def docker_plan(monkeypatch, tmp_path):
    created = []

    def fake_create(config, env_type, **kw):
        created.append(env_type)

        class Env:
            cwd, host_cwd = "/workspace", None

            def execute(self, command, **_):
                return {"output": "control ok", "returncode": 0}

        return Env()

    config = dict(tt._get_env_config(), env_type="docker", docker_volumes=[f"{tmp_path}:/data:ro"])
    monkeypatch.setattr(tt, "_get_env_config", lambda: config)
    monkeypatch.setattr(tt, "_create_configured_env", fake_create)
    yield created
    tt._active_environments.clear()


def test_refused_command_creates_no_sandbox_and_approved_control_runs(docker_plan, monkeypatch):
    def guards(command, env_type, has_host_access=False):
        assert docker_plan == [], "the sandbox was provisioned before the approval answer"
        if "rm -rf" in command:
            return {"approved": False, "message": "BLOCKED: Command denied by user."}
        return {"approved": True, "message": None}

    monkeypatch.setattr(tt, "_check_all_guards", guards)
    refused = json.loads(tt.terminal_tool("rm -rf ./rig-scratch", task_id="consent-docker"))
    assert refused["exit_code"] == -1 and "denied" in refused["error"]
    assert docker_plan == []

    control = json.loads(tt.terminal_tool("echo control", task_id="consent-docker"))
    assert docker_plan == ["docker"]
    assert "control ok" in control["output"]
