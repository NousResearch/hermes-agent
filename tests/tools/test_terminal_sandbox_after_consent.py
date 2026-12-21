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


def test_cold_sandbox_scans_named_scripts_on_the_real_backend_before_running(docker_plan, monkeypatch):
    """Before consent the lifecycle guard sees a stand-in that cannot read a remote script; once the
    sandbox exists it runs again on the real env, and its refusal stops the command."""
    seen = []

    def lifecycle(*, command, env, **_):
        seen.append(hasattr(env, "execute"))
        return json.dumps({"exit_code": -1, "error": "Blocked: lifecycle"}) if hasattr(env, "execute") else None

    monkeypatch.setattr(tt, "gateway_lifecycle_block", lifecycle)
    monkeypatch.setattr(tt, "_check_all_guards", lambda *a, **k: {"approved": True, "message": None})
    blocked = json.loads(tt.terminal_tool("bash ./restart.sh", task_id="consent-lifecycle"))
    assert seen == [False, True]
    assert docker_plan == ["docker"]
    assert "Blocked: lifecycle" in blocked["error"] and "control ok" not in json.dumps(blocked)


def test_sandbox_evicted_after_the_live_check_is_not_created_before_consent(docker_plan, monkeypatch):
    """One cache lookup decides: an env seen live is the env used, never a re-provision ahead of the guards."""
    cached = type("Live", (), {"cwd": "/workspace", "host_cwd": None,
                               "execute": lambda self, command, **_: {"output": "live ok", "returncode": 0}})()
    lookups = iter([cached])
    monkeypatch.setattr(tt, "_lookup_active_env", lambda *a: next(lookups, None))

    def guards(command, env_type, has_host_access=False):
        assert docker_plan == [], "an evicted sandbox was re-provisioned before the approval answer"
        return {"approved": False, "message": "BLOCKED: Command denied by user."}

    monkeypatch.setattr(tt, "_check_all_guards", guards)
    refused = json.loads(tt.terminal_tool("rm -rf ./x", task_id="consent-evicted"))
    assert refused["exit_code"] == -1 and docker_plan == []


def test_guards_see_the_host_dir_the_plan_binds(docker_plan, monkeypatch):
    """The approval card lists the cwd bind for the host dir this task's container will bind."""
    from approval import boundary
    monkeypatch.setattr(tt, "_resolve_task_host_cwd", lambda config, task_id: f"/p/{task_id}")
    seen = []

    def guards(command, env_type, has_host_access=False):
        seen.append(boundary._host_cwd_override.get())
        return {"approved": False, "message": "BLOCKED: Command denied by user."}

    monkeypatch.setattr(tt, "_check_all_guards", guards)
    tt.terminal_tool("rm -rf ./x", task_id="consent-pin")
    assert seen == ["/p/consent-pin"] and boundary._host_cwd_override.get() is boundary._UNPINNED
