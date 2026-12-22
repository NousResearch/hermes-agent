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


def _live_docker_env(volumes, project):
    """A live DockerEnvironment as ``_mount_args`` leaves it (its captured plan), with no daemon."""
    from terminal_backends.docker import DockerEnvironment
    env = object.__new__(DockerEnvironment)
    env._persistent, env.cwd, env.env_type = False, "/workspace", "docker"
    DockerEnvironment._mount_args(env, volumes, None if project is None else str(project), True, "t")
    return env


@pytest.mark.parametrize("live", [True, False])
def test_card_lists_the_live_sandboxs_cwd_bind_after_the_folder_is_renamed(live, tmp_path, monkeypatch):
    """An explicit /workspace volume puts the task's folder at /host-cwd. Renamed mid-turn, the folder
    resolves to no bind, yet the live container still binds it writable: the card must list the
    captured live plan. Cold control: with no live sandbox the cold plan holds (a new container
    binds the folder while it exists and nothing once it is gone)."""
    from approval import gate
    from terminal_backends import docker as docker_backend
    monkeypatch.setattr(docker_backend, "host_cwd_mount_refusal", lambda d: None)
    project = tmp_path / "project"
    project.mkdir()
    volumes = ["/srv:/workspace"]
    config = dict(tt._get_env_config(), env_type="docker", docker_volumes=volumes,
                  docker_mount_cwd_to_workspace=True, container_persistent=False, docker_extra_args=[])
    monkeypatch.setattr(tt, "_get_env_config", lambda: config)
    # As _session_workspace_mount_source does: the folder binds only while it is a directory.
    monkeypatch.setattr(tt, "_resolve_task_host_cwd", lambda c, t: str(project) if project.is_dir() else None)
    env = _live_docker_env(volumes, project)
    assert env.host_cwd_mount == "/host-cwd"
    monkeypatch.setattr(tt, "_lookup_active_env", lambda *a: env if live else None)
    monkeypatch.setattr(tt, "_create_configured_env", lambda *a, **k: pytest.fail("created before consent"))
    seen = []

    def guards(command, env_type, has_host_access=False):
        seen.append([p for p in gate._boundary_for(env_type, has_host_access)["mounts"]["paths"]
                     if not p.startswith("/root/.hermes/")])
        return {"approved": False, "message": "BLOCKED: Command denied by user."}

    monkeypatch.setattr(tt, "_check_all_guards", guards)
    tt.terminal_tool("rm -rf ./x", task_id="renamed")
    project.rename(tmp_path / "renamed")
    tt.terminal_tool("rm -rf ./x", task_id="renamed")
    bound = ["/host-cwd", "/workspace"]
    assert seen == ([bound, bound] if live else [bound, ["/workspace"]])


@pytest.mark.parametrize("acquired_binds_cwd", [True, False])
def test_cold_consent_is_asked_again_for_an_acquired_sandbox_with_other_mounts(acquired_binds_cwd, tmp_path, monkeypatch):
    """The person approved while the task was cold, from a card listing the cold plan (the folder is
    not this session's, so unbound). Meanwhile another caller started the task's sandbox with the
    folder writable at /host-cwd, and acquisition returns it: the command is asked again with that
    card, and the refusal there stops it. Control: an acquired sandbox with the approved mounts runs
    on the first consent, with no second card."""
    from approval import gate
    from terminal_backends import docker as docker_backend
    monkeypatch.setattr(docker_backend, "host_cwd_mount_refusal", lambda d: None)
    project = tmp_path / "project"
    project.mkdir()
    volumes = ["/srv:/workspace"]
    config = dict(tt._get_env_config(), env_type="docker", docker_volumes=volumes,
                  docker_mount_cwd_to_workspace=True, container_persistent=False, docker_extra_args=[])
    monkeypatch.setattr(tt, "_get_env_config", lambda: config)
    monkeypatch.setattr(tt, "_resolve_task_host_cwd", lambda c, t: None)
    acquired = _live_docker_env(volumes, project if acquired_binds_cwd else None)
    monkeypatch.setattr(tt, "_lookup_active_env", lambda *a: None)  # cold when the guard runs
    monkeypatch.setattr(tt, "_acquire_env", lambda plan, task_id: acquired)
    monkeypatch.setattr(tt, "_run_foreground", lambda *a, **k: json.dumps({"output": "ran", "exit_code": 0}))
    cards, answers = [], [{"approved": True, "user_approved": True, "message": None},
                          {"approved": False, "message": "BLOCKED: Command denied by user."}]

    def guards(command, env_type, has_host_access=False):
        cards.append([p for p in gate._boundary_for(env_type, has_host_access)["mounts"]["paths"]
                      if not p.startswith("/root/.hermes/")])
        return answers.pop(0)

    monkeypatch.setattr(tt, "_check_all_guards", guards)
    result = json.loads(tt.terminal_tool("rm -rf ./x", task_id="acquired"))
    if acquired_binds_cwd:
        assert cards == [["/workspace"], ["/host-cwd", "/workspace"]]
        assert result.get("output") != "ran" and "denied" in result["error"]
    else:
        assert cards == [["/workspace"]] and result["output"] == "ran"


@pytest.mark.parametrize("acquired_binds_cwd", [True, False])
@pytest.mark.parametrize("choice", ["session", "always"])
def test_a_grant_given_on_the_cold_card_does_not_cover_an_acquired_sandbox_with_other_mounts(
        choice, acquired_binds_cwd, tmp_path, monkeypatch):
    """Through the real gate: the person answers the cold card (folder unbound) with a session or
    Always grant, then acquisition returns a sandbox with the folder writable at /host-cwd. The grant
    just written for the cold boundary must not approve the recheck silently: a second card is shown
    and its refusal stops the command. Control: an acquired sandbox with the approved mounts runs on
    the one answer."""
    from approval import context as approval_context
    from approval import gate
    from terminal_backends import docker as docker_backend
    monkeypatch.setattr(docker_backend, "host_cwd_mount_refusal", lambda d: None)
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", "grant-recheck")
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 60})
    monkeypatch.setitem(gate._gateway_notify_cbs, "grant-recheck", lambda data: None)
    monkeypatch.setattr(gate, "_session_approved", {})
    permanent: set = set()
    monkeypatch.setattr(gate, "_permanent_set", lambda: permanent)
    monkeypatch.setattr(gate, "save_permanent_allowlist", lambda grants: None)
    project = tmp_path / "project"
    project.mkdir()
    volumes = ["/srv:/workspace"]
    config = dict(tt._get_env_config(), env_type="docker", docker_volumes=volumes,
                  docker_mount_cwd_to_workspace=True, container_persistent=False, docker_extra_args=[])
    monkeypatch.setattr(tt, "_get_env_config", lambda: config)
    monkeypatch.setattr(tt, "_resolve_task_host_cwd", lambda c, t: None)
    acquired = _live_docker_env(volumes, project if acquired_binds_cwd else None)
    monkeypatch.setattr(tt, "_lookup_active_env", lambda *a: None)
    monkeypatch.setattr(tt, "_acquire_env", lambda plan, task_id: acquired)
    monkeypatch.setattr(tt, "_run_foreground", lambda *a, **k: json.dumps({"output": "ran", "exit_code": 0}))
    cards, answers = [], [choice, "deny"]

    def answer(session_key, notify_cb, data, **kw):
        cards.append([p for p in data["boundary"]["mounts"]["paths"] if not p.startswith("/root/.hermes/")])
        return {"choice": answers.pop(0), "resolved": True}

    monkeypatch.setattr(gate, "_await_gateway_decision", answer)
    result = json.loads(tt.terminal_tool("rm -rf ./x", task_id="grant-recheck"))
    assert gate._session_approved or permanent  # the grant was written
    if acquired_binds_cwd:
        assert cards == [["/workspace"], ["/host-cwd", "/workspace"]]
        assert result.get("output") != "ran" and "denied" in result["error"]
    else:
        assert cards == [["/workspace"]] and result["output"] == "ran"


def test_a_policy_approval_reads_no_mounts_for_the_acquired_sandbox(tmp_path, monkeypatch):
    """No card, no consent to check: a cold call approved by policy runs without the acquired
    sandbox's mounts being computed."""
    from approval import boundary
    config = dict(tt._get_env_config(), env_type="docker", docker_volumes=["/srv:/workspace"],
                  docker_mount_cwd_to_workspace=True, container_persistent=False, docker_extra_args=[])
    monkeypatch.setattr(tt, "_get_env_config", lambda: config)
    monkeypatch.setattr(tt, "_lookup_active_env", lambda *a: None)
    monkeypatch.setattr(tt, "_acquire_env", lambda plan, task_id: _live_docker_env(["/srv:/workspace"], tmp_path))
    monkeypatch.setattr(tt, "_run_foreground", lambda *a, **k: json.dumps({"output": "ran", "exit_code": 0}))
    monkeypatch.setattr(tt, "_check_all_guards", lambda *a, **k: {"approved": True, "message": None})
    monkeypatch.setattr(boundary, "mounts_key", lambda *a: pytest.fail("mounts computed for a policy approval"))
    assert json.loads(tt.terminal_tool("ls", task_id="policy"))["output"] == "ran"
