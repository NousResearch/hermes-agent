"""Which host directory the Docker backend binds as the container's working directory.

Drives the real ``DockerEnvironment`` constructor with ``subprocess.run`` faked (no daemon) and reads
the ``-v`` specs of the ``docker run`` argv it produced.
"""
import logging
import subprocess

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from terminal_backends import docker as docker_env


@pytest.fixture
def docker_run_argv(monkeypatch):
    """Construct a DockerEnvironment and return the argv of its ``docker run``."""
    docker_env._cgroup_limits_ok = True
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = []

    def _run(cmd, **kwargs):
        calls.append(list(cmd) if isinstance(cmd, list) else cmd)
        stdout = "fake-container-id\n" if isinstance(cmd, list) and cmd[1:2] == ["run"] else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    def build(host_cwd, *, volumes=None, persistent=False):
        calls.clear()
        env = docker_env.DockerEnvironment(
            image="python:3.11", cwd="/workspace", task_id="mount-guard", volumes=volumes or [],
            host_cwd=str(host_cwd), auto_mount_cwd=True, persistent_filesystem=persistent,
            persist_across_processes=False)
        run = next(c for c in calls if isinstance(c, list) and c[1:2] == ["run"])
        return env, run

    return build


def _binds(argv):
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == "-v"]


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """A fake user home holding the Hermes root, with the active profile under it."""
    home = tmp_path / "home"
    root = home / ".hermes"
    profile = root / "profiles" / "work"
    project = home / "projects" / "app"
    for path in (profile, project):
        path.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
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
    assert "terminal.cwd" in caplog.text and str(layout[which]) in caplog.text


def test_the_routed_profile_home_is_judged_not_the_launch_one(docker_run_argv, layout):
    """A multiplexed process serving another profile protects that profile's home."""
    routed = layout["tmp"] / "srv" / "hermes" / "profiles" / "ops"
    routed.mkdir(parents=True)
    token = set_hermes_home_override(routed)
    try:
        env, argv = docker_run_argv(routed.parent.parent)
    finally:
        reset_hermes_home_override(token)

    assert not any(spec.endswith(":/workspace") for spec in _binds(argv))
    assert env.host_cwd is None


def test_symlink_to_the_home_is_not_bound(docker_run_argv, layout):
    link = layout["tmp"] / "link-to-home"
    link.symlink_to(layout["home"], target_is_directory=True)

    env, argv = docker_run_argv(link)

    assert not any(spec.endswith(":/workspace") for spec in _binds(argv))
    assert env.host_cwd is None


def test_persistent_sandbox_workspace_replaces_a_refused_bind(docker_run_argv, layout):
    env, argv = docker_run_argv(layout["home"], persistent=True)

    workspace = [spec for spec in _binds(argv) if spec.endswith(":/workspace")]
    assert workspace == [f"{env._workspace_dir}:/workspace"]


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
