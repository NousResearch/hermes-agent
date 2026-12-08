"""Dashboard docker-backend probe must follow the same runtime resolution as the agent.

Regression: Desktop showed "Docker CLI not found" on podman-only machines even
when the terminal backend was already running containers via HERMES_DOCKER_BINARY
or a PATH podman. The probe looked only for a `docker` binary and called
`docker info --format {{.ServerVersion}}` (a Docker-only field).
"""

from __future__ import annotations

import subprocess

import pytest

import hermes_constants
from hermes_cli.web_routers import tools as tools_mod
from terminal_backends import docker as docker_mod
from terminal_backends import remote_common


@pytest.fixture(autouse=True)
def _reset_docker_cache():
    docker_mod._docker_executable = None
    yield
    docker_mod._docker_executable = None


def _hide_host_runtimes(monkeypatch, *, in_container: bool = False):
    """Force find_docker() off the host PATH so the probe cannot luck into a real docker, and pin
    whether the probe believes it runs inside a container (CI may itself be one)."""
    monkeypatch.delenv("HERMES_DOCKER_BINARY", raising=False)
    monkeypatch.setattr(docker_mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(docker_mod, "_DOCKER_SEARCH_PATHS", [])
    monkeypatch.setattr(hermes_constants, "is_container", lambda: in_container)


def test_probe_ready_when_only_podman_is_configured(tmp_path, monkeypatch):
    """HERMES_DOCKER_BINARY=podman + working `version` is ready; never `docker info`."""
    _hide_host_runtimes(monkeypatch)
    fake = tmp_path / "podman"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("HERMES_DOCKER_BINARY", str(fake))

    captured: list[list[str]] = []

    def _run(argv, **kwargs):
        captured.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="podman version 5.0.0\n", stderr="")

    monkeypatch.setattr(remote_common, "run_capture", _run)

    status, detail = tools_mod._probe_docker_backend({})
    assert status == "ready"
    assert detail == ""
    assert captured == [[str(fake), "version"]]


def test_probe_needs_setup_when_docker_and_podman_are_absent(monkeypatch):
    _hide_host_runtimes(monkeypatch)

    status, detail = tools_mod._probe_docker_backend({})
    assert status == "needs_setup"
    assert "not found" in detail.lower()
    assert "podman" in detail.lower()


@pytest.mark.parametrize("cli_present", [True, False])
def test_probe_in_a_container_without_an_engine_is_unavailable_not_setup(tmp_path, monkeypatch, cli_present):
    """The Docker image (a cloud agent) ships the docker CLI but no engine. "Start Docker and retry"
    is advice nobody can follow there, so the backend is unavailable, with the reason."""
    _hide_host_runtimes(monkeypatch, in_container=True)
    if cli_present:
        fake = tmp_path / "docker"
        fake.write_text("#!/bin/sh\nexit 1\n")
        fake.chmod(0o755)
        monkeypatch.setenv("HERMES_DOCKER_BINARY", str(fake))
    monkeypatch.setattr(remote_common, "run_capture",
                        lambda argv, **kw: subprocess.CompletedProcess(argv, 1, stdout="", stderr="no socket"))

    status, detail = tools_mod._probe_docker_backend({})
    assert status == "unavailable"
    assert "container" in detail and "socket" in detail


def test_probe_in_a_container_with_a_mounted_engine_is_ready(tmp_path, monkeypatch):
    _hide_host_runtimes(monkeypatch, in_container=True)
    fake = tmp_path / "docker"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("HERMES_DOCKER_BINARY", str(fake))
    monkeypatch.setattr(remote_common, "run_capture",
                        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, stdout="", stderr=""))

    assert tools_mod._probe_docker_backend({}) == ("ready", "")
