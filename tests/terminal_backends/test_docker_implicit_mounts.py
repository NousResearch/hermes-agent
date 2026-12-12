"""Profile configuration governs the host binds passed to Docker."""

from itertools import pairwise
from pathlib import Path

import pytest

from hermes_cli.config import atomic_config_replace
from hermes_constants import get_hermes_home
from terminal_backends import backends
from terminal_backends import docker
from terminal_backends.terminal_scope import (
    build_profile_terminal_scope,
    reset_terminal_scope,
    set_terminal_scope,
)
from tools import terminal_tool


@pytest.fixture
def sandbox(monkeypatch):
    home = get_hermes_home()
    (home / "skills").mkdir(exist_ok=True)
    (home / "fixture.txt").write_text("synthetic", encoding="utf-8")
    monkeypatch.setattr(docker, "_ensure_docker_available", lambda: None)
    monkeypatch.setattr(docker, "_cgroup_limits_available", lambda image: False)
    monkeypatch.setattr(docker, "_image_uses_init_entrypoint", lambda exe, image: False)
    monkeypatch.setattr(docker, "_egress_proxy_args_for_docker", lambda: ([], {}, []))
    monkeypatch.setattr(docker.DockerEnvironment, "_docker_run", lambda self, cwd: "fake-container")
    monkeypatch.setattr(docker.DockerEnvironment, "init_session", lambda self: None)

    def build(**options):
        config = {"backend": "docker", "container_disk": 0, "docker_orphan_reaper": False,
                  "docker_persist_across_processes": False, "credential_files": ["fixture.txt"], **options}
        atomic_config_replace(home / "config.yaml", {"terminal": config})
        scope = set_terminal_scope(build_profile_terminal_scope(home))
        try:
            return backends._build_docker_env(
                image="python:3.12", cwd="/workspace", timeout=60, task_id="default", host_cwd=None,
                cc=backends._container_config_from_config(terminal_tool._get_env_config()),
            )
        finally:
            reset_terminal_scope(scope)

    return build


def test_yaml_opt_out_preserves_explicit_mounts_but_not_implicit_mounts(sandbox, tmp_path):
    explicit = f"{tmp_path}:/workspace:ro"
    default = sandbox(docker_volumes=[explicit])
    strict = sandbox(docker_volumes=[explicit], docker_implicit_mounts=False)
    default_args = default._run_command("fixture", "/workspace")
    strict_args = strict._run_command("fixture", "/workspace")
    default_mounts = {right for left, right in pairwise(default_args) if left == "-v"}
    strict_mounts = {right for left, right in pairwise(strict_args) if left == "-v"}
    assert any(mount.endswith(":/root") for mount in default_mounts)
    for destination in ("skills", "cache/audio", "fixture.txt"):
        assert any(mount.endswith(f":/root/.hermes/{destination}:ro") for mount in default_mounts)
    assert strict_mounts == {explicit}
    assert strict._labels[docker._ENVIRONMENT_LABEL_KEY] != default._labels[docker._ENVIRONMENT_LABEL_KEY]
    assert sandbox(docker_implicit_mounts=False, docker_volumes=[f"{tmp_path}/other:/workspace:ro"])._labels[
        docker._ENVIRONMENT_LABEL_KEY] != strict._labels[docker._ENVIRONMENT_LABEL_KEY]


def test_opt_out_does_not_silently_ignore_sharing_or_proxy(sandbox, monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="docker_shared_container_key"):
        sandbox(docker_implicit_mounts=False, docker_shared_container_key="fixture")

    ca = Path(tmp_path, "fixture-ca")
    monkeypatch.setattr(docker, "_egress_proxy_args_for_docker",
                        lambda: (["-v", f"{ca}:/fixture-ca:ro"], {}, []))
    with pytest.raises(RuntimeError, match="egress proxy CA"):
        sandbox(docker_implicit_mounts=False)


def test_scoped_opt_out_skips_a_cached_container_with_implicit_mounts(sandbox, monkeypatch):
    old = sandbox()
    strict = sandbox(docker_implicit_mounts=False)
    old.env_type = strict.env_type = "docker"
    monkeypatch.setattr(terminal_tool, "_active_environments", {"old": old, "strict": strict})
    scope = set_terminal_scope({
        "TERMINAL_ENV": "docker",
        "TERMINAL_DOCKER_IMPLICIT_MOUNTS": "false",
    })
    try:
        assert terminal_tool._lookup_active_env("old", "strict", frozenset({"docker"})) is strict
    finally:
        reset_terminal_scope(scope)

    scope = set_terminal_scope({
        "TERMINAL_ENV": "docker",
        "TERMINAL_DOCKER_SHARED_CONTAINER_KEY": "fixture",
        "TERMINAL_DOCKER_IMPLICIT_MOUNTS": "false",
    })
    try:
        with pytest.raises(RuntimeError, match="docker_shared_container_key"):
            terminal_tool._resolve_container_task_id(None)
    finally:
        reset_terminal_scope(scope)
