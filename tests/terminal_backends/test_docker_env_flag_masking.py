"""An env value written into ``docker_extra_args`` reaches ``docker run`` but no log line and no tool result."""

import json
import logging
import subprocess

import pytest

from terminal_backends import docker as docker_env
from tools.terminal_tool import terminal_tool

VALUE = "plain-Value-7731"  # no known key format: only its place after an env flag marks it


@pytest.fixture
def docker(monkeypatch, tmp_path, caplog):
    """The docker backend over a recorded ``subprocess.run``; ``state["fail"]`` makes ``docker run`` raise."""
    state = {"fail": None, "runs": []}

    def run(cmd, **kwargs):
        if cmd[1] == "run":
            state["runs"].append(list(cmd))
            if state["fail"] is not None:
                raise state["fail"](cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="fake-container-id\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setattr(docker_env, "_cgroup_limits_ok", True)
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env.subprocess, "run", run)
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)
    caplog.set_level(logging.DEBUG)
    return state


def _failed(cmd):
    return subprocess.CalledProcessError(125, cmd, stderr="daemon error")


def _timed_out(cmd):
    return subprocess.TimeoutExpired(cmd, 120)


@pytest.mark.parametrize("failure", [_failed, _timed_out])
@pytest.mark.parametrize("flags,shown", [
    (["-e", f"DB_URI={VALUE}"], "DB_URI=***"),
    (["--env", f"DB_URI={VALUE}"], "DB_URI=***"),
    ([f"--env=DB_URI={VALUE}"], "--env=DB_URI=***"),
    ([f"-eDB_URI={VALUE}"], "-eDB_URI=***"),
    ([f"-e=DB_URI={VALUE}"], "-e=DB_URI=***"),
    (["-ite", f"DB_URI={VALUE}"], "DB_URI=***"),
    ([f"-e=DB_URI=a={VALUE}"], "-e=DB_URI=***"),
])
def test_a_failed_start_shows_the_name_only(docker, monkeypatch, caplog, failure, flags, shown):
    monkeypatch.setenv("TERMINAL_DOCKER_EXTRA_ARGS", json.dumps([*flags, "--gpus=all"]))
    docker["fail"] = failure

    result = terminal_tool("true", task_id="env-flag-start")

    assert json.loads(result)["status"] == "error"
    assert VALUE not in result and shown in result and "--gpus=all" in result
    assert VALUE not in caplog.text
    for line in ("Docker run_args", "Starting container", "docker run failed"):
        assert any(line in r.getMessage() and shown in r.getMessage() for r in caplog.records), line
    assert all(run[run.index(flags[0]):][:len(flags)] == flags for run in docker["runs"]) and docker["runs"]


def test_args_without_a_value_are_logged_unchanged(docker, caplog):
    extra = ["-e", "NAME_ONLY", "--env-file", "-example=a.env", "--label", "team=build", "--add-host=db:10.0.0.5"]
    docker_env.DockerEnvironment(image="python:3.11", extra_args=extra, persist_across_processes=False)
    line = next(r.getMessage() for r in caplog.records if "Docker run_args" in r.getMessage())
    assert repr(extra)[1:-1] in line


@pytest.mark.parametrize("failure", [_failed, _timed_out])
def test_a_failed_recovery_shows_the_name_only(docker, caplog, failure):
    env = docker_env.DockerEnvironment(image="python:3.11", extra_args=["-e", f"DB_URI={VALUE}"])
    docker["fail"] = failure
    assert env._recreate_container() is False
    assert f"DB_URI={VALUE}" in docker["runs"][-1]
    message = next(r.getMessage() for r in caplog.records if "failed to create new container" in r.getMessage())
    assert "DB_URI=***" in message and VALUE not in caplog.text


def test_a_recovery_without_a_docker_binary_is_reported(docker, caplog):
    env = docker_env.DockerEnvironment(image="python:3.11", extra_args=["-e", f"DB_URI={VALUE}"])
    docker["fail"] = lambda cmd: FileNotFoundError(2, "No such file", cmd[0])
    assert env._recreate_container() is False
    assert "failed to create new container" in caplog.text and VALUE not in caplog.text
