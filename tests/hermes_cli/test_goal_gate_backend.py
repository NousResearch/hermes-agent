"""Quality gates run in the session's own terminal backend, not on the Hermes host beside it (#138868)."""

import subprocess
from unittest.mock import patch

import pytest

from hermes_cli.goal_command import dispatch_goal_command
from hermes_cli.goals.manager import GoalManager

pytestmark = pytest.mark.platforms("posix")


class SandboxStub:
    """A container stand-in: runs commands with its own environment and records where they were sent."""
    env_type = "docker"

    def __init__(self, host_cwd, scratch):
        self.host_cwd, self.host_cwd_mount = (str(host_cwd), "/workspace") if host_cwd else (None, None)
        self.scratch, self.cwd, self.calls = scratch, "/workspace", []

    def execute(self, command, cwd="", *, timeout=None, **_):
        self.calls.append((command, cwd))
        try:
            proc = subprocess.run(["bash", "-c", command], cwd=self.host_cwd or self.scratch, timeout=timeout,
                                  env={"PATH": "/usr/bin:/bin", "IN_SANDBOX": "1"}, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, check=False)
        except subprocess.TimeoutExpired:
            return {"output": "[Command timed out]", "returncode": 124, "hermes_timed_out": True}
        return {"output": proc.stdout, "returncode": proc.returncode}

    def cleanup(self):
        pass


@pytest.fixture
def docker_session(tmp_path, monkeypatch):
    """``start(mount=...)`` -> the stub sandbox of a CLI session launched in ``project``."""
    from agent.runtime_cwd import clear_session_cwd
    from tools import terminal_tool

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(terminal_tool, "_active_environments", {})
    monkeypatch.setattr(terminal_tool, "_terminal_config_bridge_attempted", True)
    monkeypatch.setattr(terminal_tool, "_start_cleanup_thread", lambda: None)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    monkeypatch.setenv("GATE_HOST_ONLY", "tok-TEST")
    clear_session_cwd()

    def start(*, mount=True):
        monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true" if mount else "false")
        box = SandboxStub(project if mount else None, tmp_path)
        monkeypatch.setattr(terminal_tool, "_create_configured_env", lambda *a, **k: box)
        return project, box
    return start


def _goal(session_id, *gates):
    mgr = GoalManager(session_id=session_id)
    mgr.set("ship it")
    for gate in gates:
        added = dispatch_goal_command(mgr, f"gate add {gate}", authorize_gate=lambda: None)
        assert not added.error, added.output
    return mgr


def _check(mgr):
    with patch("hermes_cli.goals.manager.judge_goal", return_value=("done", "ok", False, None, False)):
        return mgr.evaluate_after_turn("finished")


def test_gate_runs_in_the_sandbox_without_the_host_environment(docker_session):
    project, box = docker_session()
    (project / "check.sh").write_text('echo "host=$GATE_HOST_ONLY sandbox=$IN_SANDBOX" > seen.txt\n', encoding="utf-8")
    assert _check(_goal("gate-box", "sh check.sh"))["verdict"] == "done"
    assert (project / "seen.txt").read_text(encoding="utf-8") == "host= sandbox=1\n"
    assert [cwd for _, cwd in box.calls] == ["/workspace"]


def test_gate_starts_in_the_project_wherever_the_agent_went(docker_session):
    from tools.terminal_tool import record_session_cwd
    _, box = docker_session()
    mgr = _goal("gate-cd", "true")
    record_session_cwd("gate-cd", "/elsewhere")
    assert _check(mgr)["verdict"] == "done"
    assert [cwd for _, cwd in box.calls] == ["/workspace"]


def test_failing_gate_says_which_backend_it_ran_in(docker_session):
    docker_session()
    decision = _check(_goal("gate-tool", "host-only-tool --check"))
    assert decision["verdict"] == "gate_failed" and decision["should_continue"] is True
    assert "exit 127" in decision["reason"]
    assert "docker terminal backend, in /workspace, not on the Hermes host" in decision["continuation_prompt"]


def test_gate_timeout_in_the_sandbox_is_a_failed_gate(docker_session):
    _, box = docker_session()
    mgr = _goal("gate-slow", "sleep 30")
    mgr.state.gates[0].timeout_seconds = 1
    assert _check(mgr)["verdict"] == "gate_failed"
    assert mgr.state.gates[0].last_exit_code == -1
    assert len(box.calls) == 1


def test_unavailable_backend_pauses_and_runs_nothing_on_the_host(docker_session, monkeypatch):
    from tools import terminal_tool
    project, _ = docker_session()

    def down(*a, **k):
        raise RuntimeError("docker daemon is not running")
    monkeypatch.setattr(terminal_tool, "_create_configured_env", down)
    mgr = _goal("gate-down", "touch ran.txt")
    decision = _check(mgr)
    assert decision["status"] == "paused" and "docker daemon is not running" in decision["message"]
    assert not (project / "ran.txt").exists()
    assert mgr.state.gates[0].attempts == 0


def test_frozen_gate_is_hashed_on_the_host_and_run_in_the_sandbox(docker_session):
    project, box = docker_session()
    (project / "check.sh").write_text('test -d "$PYTHONPYCACHEPREFIX" && echo "$PYTHONPYCACHEPREFIX" > prefix.txt\n',
                                      encoding="utf-8")
    mgr = _goal("gate-frozen", "--freeze check.sh sh check.sh")
    assert box.calls == []  # adding a gate starts no sandbox
    assert _check(mgr)["verdict"] == "done"
    assert len(box.calls) == 1
    from pathlib import Path
    assert not Path((project / "prefix.txt").read_text(encoding="utf-8").strip()).exists()

    mgr = _goal("gate-frozen-edit", "--freeze check.sh sh check.sh")
    ran = len(box.calls)
    (project / "check.sh").write_text("exit 0\n", encoding="utf-8")
    assert "frozen path(s) changed" in _check(mgr)["reason"]
    assert len(box.calls) == ran


def test_freeze_is_refused_when_the_host_cannot_see_the_sandbox(docker_session):
    project, box = docker_session(mount=False)
    (project / "check.sh").write_text("true\n", encoding="utf-8")
    mgr = _goal("gate-unseen")
    refused = dispatch_goal_command(mgr, "gate add --freeze check.sh sh check.sh", authorize_gate=lambda: None)
    assert refused.error and "without --freeze" in refused.output and mgr.state.gates == []

    # A gate frozen while the session still ran locally pauses; it never passes on the host's copy.
    mgr.add_gate("true")
    mgr.state.gates[0].frozen = {"check.sh": "ab" * 32}
    assert _check(mgr)["status"] == "paused"
    assert box.calls == []


def test_frozen_path_must_be_the_same_file_in_the_sandbox(docker_session):
    """Outside the mount, or through a link, each side would read a file of its own."""
    project, box = docker_session()
    for script in (project / "check.sh", project.parent / "outside.sh"):
        script.write_text("true\n", encoding="utf-8")
    (project / "link.sh").symlink_to(project / "check.sh")
    (project / "child").mkdir()
    (project / "sub").symlink_to("../project/child")  # leaves the project and comes back
    mgr = _goal("gate-shared")
    for path in ("../outside.sh", str(project.parent / "outside.sh"), "link.sh", "sub/../check.sh"):
        refused = dispatch_goal_command(mgr, f"gate add --freeze {path} sh check.sh", authorize_gate=lambda: None)
        assert refused.error and "without --freeze" in refused.output, path
    assert mgr.state.gates == []

    # The same rule holds for a file swapped for a link after it was frozen.
    mgr = _goal("gate-relinked", f"--freeze {project / 'check.sh'} sh check.sh")
    (project / "check.sh").rename(project / "moved.sh")
    (project / "check.sh").symlink_to(project / "moved.sh")
    assert _check(mgr)["status"] == "paused"
    assert box.calls == []


def test_freeze_accepts_a_project_folder_reached_through_a_link(docker_session, monkeypatch):
    project, box = docker_session()
    (project / "check.sh").write_text("true\n", encoding="utf-8")
    link = project.parent / "link"
    link.symlink_to(project)
    monkeypatch.setenv("TERMINAL_CWD", str(link))
    box.host_cwd = str(link)
    for i, path in enumerate(("check.sh", link / "check.sh", project / "check.sh")):
        assert _check(_goal(f"gate-link-{i}", f"--freeze {path} sh check.sh"))["verdict"] == "done"
    assert len(box.calls) == 3


def test_freeze_is_refused_when_the_container_gets_no_mount(docker_session, monkeypatch):
    """A per-session container mounts only a folder the session registered, whatever the mount flag says."""
    project, _ = docker_session()
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
    (project / "check.sh").write_text("true\n", encoding="utf-8")
    refused = dispatch_goal_command(_goal("gate-unmounted"), "gate add --freeze check.sh sh check.sh",
                                    authorize_gate=lambda: None)
    assert refused.error and "without --freeze" in refused.output


def test_gate_runs_in_a_new_sandbox_when_the_idle_one_was_removed(docker_session):
    from hermes_cli.goals.gate_backend import gate_target
    from tools import terminal_tool
    docker_session()
    sandbox = gate_target("gate-idle", frozen=()).sandbox
    terminal_tool._active_environments.clear()
    assert sandbox.run("true", timeout=5, private_pycache=False)[0]
    assert len(terminal_tool._active_environments) == 1


@pytest.mark.parametrize("backend", ["modal", "daytona", "vercel_sandbox"])
@pytest.mark.parametrize("session_key", ["agent:main:telegram:dm:1", ""])
def test_gate_sees_the_turns_files_in_a_non_persistent_sandbox(docker_session, tmp_path, monkeypatch, backend, session_key):
    """These sandboxes outlive the turn (its cleanup names the task, not their cache key), so the gate gets the same one."""
    import json
    from types import SimpleNamespace

    from agent.chat_completion_helpers import cleanup_task_resources
    from gateway.session_context import scoped_session_key
    from tools import terminal_tool
    docker_session(mount=False)
    boxes = []

    class Cloud(SandboxStub):
        env_type, _persistent = backend, False

    def create(*a, **k):
        (tmp_path / f"box{len(boxes)}").mkdir()
        boxes.append(Cloud(None, tmp_path / f"box{len(boxes)}"))
        return boxes[-1]
    monkeypatch.setattr(terminal_tool, "_create_configured_env", create)
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
    with scoped_session_key(session_key):
        ran = json.loads(terminal_tool.terminal_tool("touch built.txt", task_id="gate-cloud", force=True))
        assert ran["exit_code"] == 0
        cleanup_task_resources(SimpleNamespace(verbose_logging=False), "gate-cloud")
        assert _check(_goal("gate-cloud", "test -f built.txt"))["verdict"] == "done"
    assert len(boxes) == 1


def test_gate_starts_in_workspace_when_docker_refused_the_mount(docker_session, monkeypatch):
    """An unmounted host folder is not a directory in the container; the agent's commands start in /workspace."""
    from tools.terminal_tool import _task_env_overrides, register_task_env_overrides
    project, box = docker_session(mount=False)
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    monkeypatch.setattr("terminal_backends.config._HOST_CWD_PREFIXES", ("/home/", "/Users/"))
    monkeypatch.setitem(_task_env_overrides, "gate-refused", {})
    box.refused_host_cwd = str(project)
    register_task_env_overrides("gate-refused", {"cwd": str(project), "cwd_source": "session"})
    assert _check(_goal("gate-refused", "true"))["verdict"] == "done"
    assert [cwd for _, cwd in box.calls] == ["/workspace"]


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("freeze", ["", "--freeze check.sh "])
def test_gate_pauses_when_the_shared_container_mounts_another_project(docker_session, monkeypatch, override, freeze):
    from tools.terminal_tool import _task_env_overrides, register_task_env_overrides
    project, box = docker_session()
    other = project.parent / "other"
    other.mkdir()
    for folder in (project, other):
        (folder / "check.sh").write_text("true\n", encoding="utf-8")
    box.host_cwd = str(other)
    if override:  # the process was launched in the mounted folder, the session chose its own
        monkeypatch.chdir(other)
        monkeypatch.setitem(_task_env_overrides, "gate-shared-b", {})
        register_task_env_overrides("gate-shared-b", {"cwd": str(project)})
    mgr = GoalManager(session_id="gate-shared-b")
    mgr.set("ship it")
    mgr.add_gate("sh check.sh")
    if freeze:
        from hermes_cli.goals.manager import freeze_digest
        mgr.state.gates[0].frozen = {"check.sh": freeze_digest("check.sh", str(project))}
    decision = _check(mgr)
    assert decision["status"] == "paused" and str(other) in decision["message"]
    assert box.calls == [] and mgr.state.gates[0].attempts == 0


def test_gate_starts_in_the_sessions_own_folder_of_a_wider_mount(docker_session):
    project, box = docker_session()
    box.host_cwd = str(project.parent)
    assert _check(_goal("gate-sub", "true"))["verdict"] == "done"
    assert [cwd for _, cwd in box.calls] == ["/workspace/project"]


def test_a_stop_request_is_not_a_failed_gate(docker_session, monkeypatch):
    from tools.context import is_interrupted, set_interrupt
    _, box = docker_session()
    run = box.execute
    stop_during = []

    def execute(command, cwd="", **kwargs):
        if stop_during:
            set_interrupt(True)
        if is_interrupted():
            return {"output": "[Command interrupted]", "returncode": 130, "hermes_interrupted": True}
        return run(command, cwd, **kwargs)
    monkeypatch.setattr(box, "execute", execute)
    try:
        set_interrupt(True)  # left on this thread by an earlier turn
        assert _check(_goal("gate-stale-stop", "true"))["verdict"] == "done"
        stop_during.append(True)
        mgr = _goal("gate-stop", "true")
        decision = _check(mgr)
    finally:
        set_interrupt(False)
    assert decision["status"] == "paused" and "stop request" in decision["message"]
    assert not decision["should_continue"] and mgr.state.gates[0].attempts == 0


def test_missing_start_directory_pauses_without_using_a_retry(docker_session, monkeypatch):
    """The shell wrapper answers 126 for a folder it cannot enter; a gate's own 126 stays a failed gate."""
    _, box = docker_session(mount=False)
    box.env_type, box.missing = "ssh", True
    run = box.execute
    monkeypatch.setattr(box, "execute", lambda command, cwd="", **kw: (
        {"output": f"cd: {cwd}: No such file or directory", "returncode": 126} if box.missing else run(command, cwd, **kw)))
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_CWD", "/srv/gone")
    mgr = _goal("gate-no-dir", "true")
    decision = _check(mgr)
    assert decision["status"] == "paused" and "/srv/gone" in decision["message"]
    assert mgr.state.gates[0].attempts == 0
    box.missing = False
    mgr = _goal("gate-own-126", "exit 126")
    assert _check(mgr)["verdict"] == "gate_failed" and mgr.state.gates[0].attempts == 1


@pytest.mark.parametrize("mount_flag", ["-v", "--mount"])
@pytest.mark.parametrize("frozen", ["checks/test.sh", "checks", "."])
def test_gate_pauses_when_another_volume_covers_a_frozen_path(docker_session, frozen, mount_flag):
    from terminal_backends.docker import DockerEnvironment
    project, box = docker_session()
    (project / "checks").mkdir()
    (project / "checks/test.sh").write_text("true\n", encoding="utf-8")
    (project / "other.sh").write_text("true\n", encoding="utf-8")
    other = project.parent / "other"
    other.mkdir()
    box._persistent = False
    volumes = [f"{other}:/workspace/checks:ro"] if mount_flag == "-v" else []
    box._all_run_args, _ = DockerEnvironment._mount_args(box, volumes, str(project), True, "gate-overlay")
    if mount_flag == "--mount":
        box._all_run_args += ["--mount", f"type=bind,source={other},target=/workspace/checks,readonly"]
    assert box.host_cwd_mount == "/workspace"
    decision = _check(_goal("gate-overlay", f"--freeze {frozen} sh checks/test.sh"))
    assert decision["status"] == "paused" and "under another volume" in decision["message"]
    assert box.calls == []
    assert _check(_goal("gate-beside", "--freeze other.sh sh other.sh"))["verdict"] == "done"


@pytest.mark.parametrize("raw, mount, expected", [
    ("/srv/app", None, "/srv/app"),         # an in-container path the user configured
    ("/home/me/app", None, "/root"),        # a host path nothing mounts
    ("/home/me/app", "/home/me", "/workspace/app"),
    ("/home/me", "/home/me", "/workspace"),
])
def test_container_start_directory(raw, mount, expected):
    from types import SimpleNamespace

    from hermes_cli.goals.gate_backend import _start_directory
    env = SimpleNamespace(host_cwd=mount, host_cwd_mount="/workspace" if mount else None)
    assert _start_directory(raw, SimpleNamespace(env_type="docker", config={"cwd": "/root"}), env) == expected


def test_ssh_gate_starts_in_the_remote_directory():
    from types import SimpleNamespace

    from hermes_cli.goals.gate_backend import _start_directory
    plan = SimpleNamespace(env_type="ssh", config={"cwd": "~"})
    assert _start_directory("~/app", plan, SimpleNamespace()) == "~/app"
