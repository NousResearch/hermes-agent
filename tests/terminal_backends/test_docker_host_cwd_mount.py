"""Which host directory the Docker backend binds as the container's working directory.

Drives the real ``DockerEnvironment`` constructor with ``subprocess.run`` faked (no daemon) and reads
the ``-v`` specs of the ``docker run`` argv it produced.
"""
import logging
import subprocess

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from terminal_backends import docker as docker_env
from tools import terminal_tool


@pytest.fixture
def docker_run_argv(monkeypatch):
    """Construct a DockerEnvironment; return it with the argv of its ``docker run``."""
    docker_env._cgroup_limits_ok = True
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = []

    def _run(cmd, **kwargs):
        calls.append(list(cmd) if isinstance(cmd, list) else cmd)
        stdout = "fresh-container\n" if isinstance(cmd, list) and cmd[1:2] == ["run"] else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    def build(host_cwd, *, volumes=None, persistent=False):
        calls.clear()
        env = docker_env.DockerEnvironment(
            image="python:3.11", cwd="/workspace", task_id="mount-guard", volumes=volumes or [],
            host_cwd=str(host_cwd), auto_mount_cwd=True, persistent_filesystem=persistent,
            persist_across_processes=False)
        return env, next(c for c in calls if isinstance(c, list) and c[1:2] == ["run"])

    return build


def _binds(argv):
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == "-v"]


def _workspace_sources(argv):
    return [spec.rsplit(":/workspace", 1)[0] for spec in _binds(argv) if spec.endswith(":/workspace")]


def _point_home(monkeypatch, home):
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("HERMES_REAL_HOME", raising=False)


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """A fake user home holding the Hermes root, with the active profile under it."""
    home = tmp_path / "home"
    root = home / ".hermes"
    profile = root / "profiles" / "work"
    project = home / "projects" / "app"
    for path in (profile, project):
        path.mkdir(parents=True)
    _point_home(monkeypatch, home)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    return {"home": home, "root": root, "profile": profile, "project": project, "tmp": tmp_path}


@pytest.mark.parametrize("which", ["home", "root", "profile", "tmp"])
def test_home_and_hermes_dirs_are_not_bound_into_the_container(docker_run_argv, layout, which, caplog):
    caplog.set_level(logging.WARNING, logger=docker_env.__name__)

    env, argv = docker_run_argv(layout[which])

    assert not any(spec.startswith(f"{layout[which]}:") for spec in _binds(argv))
    assert env.host_cwd is None and env.host_cwd_mount is None
    # The sandbox keeps its own /workspace and the container starts there.
    assert "--tmpfs" in argv and "/workspace:rw,exec,size=10g" in argv
    assert argv[argv.index("-w") + 1] == "/workspace"
    assert "project directory" in caplog.text and str(layout[which]) in caplog.text


@pytest.mark.parametrize("below", [
    "profiles", "profiles/other", "profiles/other/sessions", "profiles/work/sessions", "profiles/work/memories",
    "kanban", "kanban/boards/review", "kanban/attachments", "kanban/boards/review/logs", "sandboxes",
    "profiles/work/sandboxes/docker/t/home"])
def test_hermes_state_below_the_hermes_root_is_not_bound(docker_run_argv, layout, below):
    source = layout["root"] / below
    source.mkdir(parents=True, exist_ok=True)

    env, argv = docker_run_argv(source)

    assert _workspace_sources(argv) == [] and env.host_cwd is None


@pytest.mark.parametrize("below", [
    "hermes-agent", "kanban/workspaces/t1", "kanban/boards/review/workspaces/t1",
    "profiles/work/kanban/workspaces/t1", "profiles/work/workspace", "profiles/other/sandboxes/docker/t/workspace"])
def test_work_trees_hermes_keeps_below_its_home_are_still_bound(docker_run_argv, layout, below):
    source = layout["root"] / below
    source.mkdir(parents=True, exist_ok=True)

    _, argv = docker_run_argv(source)

    assert _workspace_sources(argv) == [str(source)]


def test_the_user_home_is_refused_when_hermes_lives_elsewhere(docker_run_argv, tmp_path, monkeypatch):
    """A service-style install: HERMES_HOME outside the user's home still never binds the home."""
    home, service = tmp_path / "home", tmp_path / "srv" / "hermes"
    (home / "code").mkdir(parents=True)
    service.mkdir(parents=True)
    _point_home(monkeypatch, home)
    monkeypatch.setenv("HERMES_REAL_HOME", str(tmp_path))  # the account home differs from HOME here
    monkeypatch.setenv("HERMES_HOME", str(service))

    assert _workspace_sources(docker_run_argv(home)[1]) == []
    assert _workspace_sources(docker_run_argv(home / "code")[1]) == [str(home / "code")]


def test_the_account_home_is_refused_when_home_is_repointed(docker_run_argv, layout, monkeypatch):
    account = layout["tmp"] / "account"
    account.mkdir()
    monkeypatch.setenv("HERMES_REAL_HOME", str(account))

    env, argv = docker_run_argv(account)

    assert _workspace_sources(argv) == [] and env.host_cwd is None


def test_the_launch_root_is_refused_while_serving_a_routed_profile(docker_run_argv, layout):
    """A multiplexed process serving a profile outside the launch root protects both roots."""
    routed = layout["tmp"] / "srv" / "hermes" / "profiles" / "ops"
    routed.mkdir(parents=True)
    token = set_hermes_home_override(routed)
    try:
        launch_root = docker_run_argv(layout["root"])[1]
        routed_root = docker_run_argv(routed.parent.parent)[1]
    finally:
        reset_hermes_home_override(token)

    assert _workspace_sources(launch_root) == []
    assert _workspace_sources(routed_root) == []


def test_symlink_to_the_home_is_not_bound(docker_run_argv, layout):
    link = layout["tmp"] / "link-to-home"
    link.symlink_to(layout["home"], target_is_directory=True)

    env, argv = docker_run_argv(link)

    assert _workspace_sources(argv) == [] and env.host_cwd is None


def test_persistent_sandbox_workspace_replaces_a_refused_bind(docker_run_argv, layout):
    env, argv = docker_run_argv(layout["home"], persistent=True)

    assert _workspace_sources(argv) == [env._workspace_dir]


def test_project_directory_under_the_home_is_still_bound(docker_run_argv, layout):
    env, argv = docker_run_argv(layout["project"])

    assert f"{layout['project']}:/workspace" in _binds(argv)
    assert (env.host_cwd, env.host_cwd_mount) == (str(layout["project"]), "/workspace")


def test_a_home_the_user_mounted_through_docker_volumes_keeps_its_mapping(docker_run_argv, layout, caplog):
    caplog.set_level(logging.WARNING, logger=docker_env.__name__)

    env, argv = docker_run_argv(layout["home"], volumes=[f"{layout['home']}:/host-home"])

    assert _binds(argv).count(f"{layout['home']}:/host-home") == 1
    assert (env.host_cwd, env.host_cwd_mount) == (str(layout["home"]), "/host-home")
    assert "Not mounting" not in caplog.text


@pytest.mark.parametrize("which,expected", [("home", "{src}/child"), ("project", "/workspace/child")])
def test_workdir_after_a_refused_bind(docker_run_argv, layout, which, expected):
    """The inherited cwd lands in /workspace either way. An explicit workdir is translated only
    through a real bind: under a refused source it is passed through unchanged as a container path."""
    source = str(layout[which])
    env, _ = docker_run_argv(source)
    terminal_tool.record_session_cwd("mount-guard-session", source)

    def resolve(workdir):
        return terminal_tool._resolve_command_cwd(
            workdir=workdir, default_cwd="/workspace", session_key="mount-guard-session",
            env_type="docker", mounted_host=env.host_cwd or source, env=env)

    try:
        assert resolve(None) == "/workspace"
        assert resolve(f"{source}/child") == expected.format(src=source)
    finally:
        terminal_tool.clear_session_cwd("mount-guard-session")


@pytest.fixture
def live_env_registry(monkeypatch):
    """Empty terminal-tool session state, so a test can cache one live env and re-register its cwd."""
    for name in ("_session_cwd", "_task_env_overrides", "_active_environments", "_container_aliases"):
        monkeypatch.setattr(terminal_tool, name, {})
    return terminal_tool._active_environments


@pytest.mark.parametrize("registered", ["{home}", "{home}/sessions", "{home}/workspace/app"])
def test_a_refused_host_cwd_never_becomes_the_live_container_cwd(
        docker_run_argv, live_env_registry, tmp_path, monkeypatch, registered):
    """A service-style HERMES_HOME (/srv/hermes) matches none of the /home, /Users or drive prefixes.
    Re-registering it (or a path under it) after the bind was refused must keep the container's own
    cwd: nothing of that host directory is mounted, so every file-tools ``cd`` would fail."""
    home, service = tmp_path / "home", tmp_path / "srv" / "hermes"
    (service / "sessions").mkdir(parents=True)
    (service / "workspace" / "app").mkdir(parents=True)
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(service))
    env, argv = docker_run_argv(service)
    env.env_type = "docker"  # the tag terminal_backends.backends._create_environment sets
    live_env_registry["default"] = env  # a cwd-only override resolves to the "default" container
    assert not any(spec.startswith(f"{service}:") for spec in _binds(argv))

    terminal_tool.register_task_env_overrides("svc-session", {"cwd": registered.format(home=service)})

    assert env.cwd == "/workspace"
    assert terminal_tool.get_session_cwd("svc-session") == registered.format(home=service)
    # The per-command path reads the session record (still the host path); it must not cd there.
    assert terminal_tool._resolve_command_cwd(
        workdir=None, default_cwd=env.cwd, session_key="svc-session", env_type="docker",
        mounted_host=env.host_cwd or str(service), env=env) == "/workspace"


def test_an_unrelated_absolute_cwd_still_reaches_the_live_env(docker_run_argv, live_env_registry, layout):
    """Only the refused directory is held back; other container paths are applied as before."""
    env, _ = docker_run_argv(layout["home"])
    env.env_type = "docker"
    live_env_registry["default"] = env

    terminal_tool.register_task_env_overrides("svc-session", {"cwd": "/opt/project"})

    assert env.cwd == "/opt/project"
