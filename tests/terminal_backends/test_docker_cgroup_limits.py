"""Tests for cgroup resource-limit gating in the docker backend.

On hosts where the cgroup v2 cpu/memory/pids controllers are not delegated
(e.g. unprivileged Proxmox LXCs), passing ``--cpus``/``--memory``/``--pids-limit``
to ``docker run`` fails every container start with OCI runtime error / exit 126.
``_cgroup_limits_available`` probes once and the resource flags are gated on it,
so the sandbox degrades gracefully instead of failing.
"""
import subprocess

import pytest

import terminal_backends.docker as docker_env


@pytest.fixture(autouse=True)
def _reset_cgroup_cache():
    """The probe results are cached in module-level globals; reset per test."""
    docker_env._cgroup_limits_ok = None
    docker_env._storage_opt_ok = None
    yield
    docker_env._cgroup_limits_ok = None
    docker_env._storage_opt_ok = None




def test_probe_returns_true_when_container_starts(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    captured = {}

    def _run(cmd, *a, **k):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    assert docker_env._cgroup_limits_available("hermes-agent:latest") is True
    # Probes all three controllers together against the real sandbox image.
    assert "--cpus" in captured["cmd"]
    assert "--memory" in captured["cmd"]
    assert "--pids-limit" in captured["cmd"]
    assert "hermes-agent:latest" in captured["cmd"]


def test_probe_result_is_cached(monkeypatch):
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = []

    def _run(cmd, *a, **k):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    docker_env._cgroup_limits_available("img")
    docker_env._cgroup_limits_available("img")
    docker_env._cgroup_limits_available("img")
    assert len(calls) == 1  # probe runs once, then cached


def test_probe_definitive_cgroup_failure_is_cached(monkeypatch):
    """A daemon rejection that names cgroups IS a host property; caching it is
    the point of the probe, so subsequent spawns do not pay it again (#116162
    only stops caching failures that say nothing about cgroups)."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = []

    def _run(cmd, *a, **k):
        calls.append(cmd)
        return subprocess.CompletedProcess(
            cmd, 126, stdout="", stderr="docker: Error response from daemon: failed to "
            "create task for container: OCI runtime create failed: error setting cgroup "
            "config for procHooks process: permission denied")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    assert docker_env._cgroup_limits_available("img") is False
    assert docker_env._cgroup_limits_available("img") is False
    assert len(calls) == 1


@pytest.mark.parametrize(
    "info, create, cached",
    [
        # `docker info` failing (daemon cold-start) is transient: not "not overlay2".
        ((1, "", "Cannot connect to the Docker daemon"), None, None),
        # The daemon rejecting --storage-opt is a host property: cached False.
        ((0, "overlay2\n", ""), (125, "", "Error response from daemon: --storage-opt is "
                                          "supported only for overlay2 with pquota"), False),
        # A create failure that never reached the storage check (pull error) is transient.
        ((0, "overlay2\n", ""), (125, "", "Unable to find image 'acme/x--storage-opt:latest'"), None),
    ],
)
def test_storage_opt_probe_caches_only_definitive_answers(monkeypatch, info, create, cached):
    """``_storage_opt_supported`` must not latch disk quota off for the process on a
    failure that says nothing about pquota support (#116162)."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")

    def _run(cmd, *a, **k):
        rc, out, err = info if cmd[1] == "info" else create
        return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr=err)

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    assert docker_env.DockerEnvironment._storage_opt_supported("img", []) is False
    assert docker_env._storage_opt_ok is cached


def test_transient_probe_failure_recovers_on_next_spawn(monkeypatch):
    """E2e through DockerEnvironment: the probe timing out on spawn one (auto-pull
    past the 60s timeout, daemon cold-start) leaves THAT container unlimited but
    must not disable limits process-wide. Spawn two re-probes, succeeds, and its
    docker run argv carries --cpus/--memory/--pids-limit."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls, probe_calls = [], []

    def _run(cmd, *a, **k):
        calls.append(cmd)
        if isinstance(cmd, list) and len(cmd) > 1 and cmd[1] == "run" and "--rm" in cmd:
            # the throwaway cgroup probe (`run --rm ... sleep 0`), not the real `run -d`
            probe_calls.append(cmd)
            if len(probe_calls) == 1:
                raise subprocess.TimeoutExpired(cmd, 60)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if isinstance(cmd, list) and len(cmd) > 1 and cmd[1] == "version":
            return subprocess.CompletedProcess(cmd, 0, stdout="Docker version", stderr="")
        if isinstance(cmd, list) and len(cmd) > 1 and cmd[1] == "run" and "-d" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="fake-container-id\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    docker_env.DockerEnvironment(image="img", cpu=1.0, memory=512, task_id="t1")
    docker_env.DockerEnvironment(image="img", cpu=1.0, memory=512, task_id="t2")

    run_argvs = [c for c in calls
                 if isinstance(c, list) and len(c) > 1 and c[1] == "run" and "-d" in c]
    assert len(run_argvs) == 2
    assert "--cpus" not in run_argvs[0] and "--memory" not in run_argvs[0]
    assert "--cpus" in run_argvs[1] and "1.0" in run_argvs[1]
    assert "--memory" in run_argvs[1] and "512m" in run_argvs[1]
    assert "--pids-limit" in run_argvs[1]
    assert len(probe_calls) == 2  # re-probed, not latched off the timeout


def _spawn_with_fake_docker(monkeypatch, answer, **env_kwargs) -> list[list[str]]:
    """Construct a ``DockerEnvironment`` against a fake CLI; every argv it issued. *answer* maps a
    probe argv to its ``(returncode, stderr)``."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = []

    def _run(cmd, *a, **k):
        calls.append(cmd)
        if cmd[1] == "info":
            return subprocess.CompletedProcess(cmd, 0, stdout="overlay2\n", stderr="")
        rc, err = answer(cmd) if cmd[1] == "create" or cmd[1:3] == ["run", "--rm"] else (0, "")
        return subprocess.CompletedProcess(cmd, rc, stdout="cid\n" if rc == 0 else "", stderr=err)

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    docker_env.DockerEnvironment(image="sandbox-img:1", cpu=1.0, memory=512, disk=1024, task_id="t", **env_kwargs)
    return calls


def _probes(calls) -> tuple[list[str], list[str]]:
    """The cgroup probe and the quota probe, each issued once and before the sandbox."""
    (cgroup,), (quota,) = [c for c in calls if c[1:3] == ["run", "--rm"]], [c for c in calls if c[1] == "create"]
    sandbox = next(c for c in calls if c[1:3] == ["run", "-d"])
    assert max(calls.index(cgroup), calls.index(quota)) < calls.index(sandbox)
    return cgroup, quota


@pytest.mark.platforms("not macos")  # no quota probe there
@pytest.mark.parametrize("extra_args, never_pull", [
    (None, False),
    (["--pull", "never"], True),
    (["--pull=never"], True),
    (["--pull=always"], False),  # a download could outlast the probe's timeout
    (["--pull=always", "--pull=never"], True),
    (["--pull=never", "--pull", "missing"], False),
])
@pytest.mark.parametrize("network", [True, False])
def test_probe_containers_have_no_network_and_follow_the_pull_policy(monkeypatch, network, extra_args, never_pull):
    """#164766: both probes start on the sandbox image, without a network or capabilities, and never
    pull when the operator says so."""
    calls = _spawn_with_fake_docker(monkeypatch, lambda cmd: (0, ""), network=network, extra_args=extra_args)

    cgroup, quota = _probes(calls)
    for probe in (cgroup, quota):
        flags = probe[:probe.index("sandbox-img:1")]
        assert "--network=none" in flags
        assert flags[flags.index("--cap-drop") + 1] == "ALL"
        assert "no-new-privileges" in flags
        assert ("--pull=never" in flags) is never_pull
        assert not any(a.startswith("--pull") for a in flags if a != "--pull=never")
    # The image's own init (s6 ``/init``) must not boot in a container without capabilities.
    assert cgroup[cgroup.index("--entrypoint"):] == ["--entrypoint", "sleep", "sandbox-img:1", "0"]
    # ``docker create`` refuses an image that declares no command unless one is given.
    assert quota[quota.index("sandbox-img:1"):] == ["sandbox-img:1", "sleep", "0"]


@pytest.mark.platforms("not macos")
def test_probe_containers_follow_snap_compat(monkeypatch):
    """Snap Docker refuses to start any process under no-new-privileges (#9730)."""
    for probe in _probes(_spawn_with_fake_docker(monkeypatch, lambda cmd: (0, ""), snap_compat=True)):
        assert "no-new-privileges" not in probe


@pytest.mark.platforms("not macos")
def test_missing_image_under_never_pull_is_asked_again(monkeypatch):
    """A probe that found no local image says nothing about the host: once the image is loaded, the
    next sandbox gets its limits."""
    def missing(cmd):
        if "--pull=never" not in cmd:
            return 0, ""  # docker pulls it
        return 125, "docker: Error response from daemon: No such image: sandbox-img:1"

    first = _spawn_with_fake_docker(monkeypatch, missing, extra_args=["--pull=never"])
    second = _spawn_with_fake_docker(monkeypatch, lambda cmd: (0, ""), extra_args=["--pull=never"])

    limits = [[flag in next(c for c in calls if c[1:3] == ["run", "-d"]) for flag in ("--memory", "--storage-opt")]
              for calls in (first, second)]
    assert limits == [[False, False], [True, True]]


@pytest.mark.parametrize("pull_notice", ["", "Unable to find image 'acme/cgroup-tools:1' locally\n"])
def test_image_whose_entrypoint_supplies_sleep_keeps_its_limits(monkeypatch, pull_notice):
    """The probe bypasses the image's entrypoint. When only that entrypoint puts ``sleep`` on PATH, the
    probe asks ``bash`` instead, under the same flags, and the sandbox still gets its limits."""
    def no_sleep(cmd):
        if "--entrypoint" in cmd and cmd[cmd.index("--entrypoint") + 1] == "sleep":
            return 127, pull_notice + 'exec: "sleep": executable file not found in $PATH'
        return 0, ""

    calls = _spawn_with_fake_docker(monkeypatch, no_sleep, extra_args=["--pull=never"])

    first, second = [c for c in calls if c[1:3] == ["run", "--rm"]]
    at = first.index("--entrypoint") + 1
    assert second[:at] == first[:at]
    assert second[at:] == ["bash", "sandbox-img:1", "-p", "-c", ":"]
    sandbox = next(c for c in calls if c[1:3] == ["run", "-d"])
    assert {"--cpus", "--memory", "--pids-limit"} <= set(sandbox)
    assert docker_env._cgroup_limits_ok is True


@pytest.mark.platforms("not macos")
@pytest.mark.parametrize("pull_done, quota_timeout", [(False, 15), (True, 60)])
def test_quota_probe_does_not_wait_out_a_slow_pull_twice(monkeypatch, pull_done, quota_timeout):
    """A cgroup probe that timed out on the pull has already held the start up for 60 s."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    timeouts = {}

    def _run(cmd, *a, timeout=None, **k):
        if cmd[1:3] == ["run", "--rm"] or cmd[1] == "create":
            timeouts[cmd[1]] = timeout
            if not pull_done:
                raise subprocess.TimeoutExpired(cmd, timeout)
        return subprocess.CompletedProcess(cmd, 0, stdout="overlay2\n" if cmd[1] == "info" else "cid\n", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    docker_env.DockerEnvironment(image="img", cpu=1.0, memory=512, disk=1024, task_id="t")

    assert timeouts == {"run": 60, "create": quota_timeout}
    assert docker_env._storage_opt_ok is (True if pull_done else None)  # a timeout is asked again
