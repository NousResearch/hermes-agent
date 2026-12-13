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
        ((0, "overlay2\n", ""), (125, "", "Unable to find image 'hello-world:latest'"), None),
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
    assert docker_env.DockerEnvironment._storage_opt_supported() is False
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


def test_cgroup_probe_applies_network_none_pull_policy_and_hardening(monkeypatch):
    """Regression for #164766: cgroup probe must never run on bridge network, pull under lockdown,
    or boot the image's ENTRYPOINT (e.g. s6 /init) under --cap-drop ALL."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    captured = []

    def _run(cmd, *a, **k):
        captured.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    assert docker_env._cgroup_limits_available("offline-img:1", network=False) is True
    cmd = captured[-1]
    assert "--network=none" in cmd
    assert ["--pull", "never"] == cmd[cmd.index("--pull"):cmd.index("--pull") + 2]
    assert "--cap-drop" in cmd and "ALL" in cmd
    assert "--security-opt" in cmd and "no-new-privileges" in cmd
    # Entrypoint override must precede the image so s6/init entrypoints never run under --cap-drop ALL.
    ep_idx = cmd.index("--entrypoint")
    img_idx = cmd.index("offline-img:1")
    assert cmd[ep_idx:ep_idx + 2] == ["--entrypoint", "sleep"]
    assert ep_idx < img_idx
    assert cmd[img_idx:] == ["offline-img:1", "0"]

    docker_env._cgroup_limits_ok = None
    assert docker_env._cgroup_limits_available(
        "offline-img:1", network=True, extra_args=["--pull=never"], snap_compat=True
    ) is True
    cmd_extra = captured[-1]
    assert "--network=none" in cmd_extra
    assert ["--pull", "never"] == cmd_extra[cmd_extra.index("--pull"):cmd_extra.index("--pull") + 2]
    assert "--security-opt" not in cmd_extra
    assert ["--entrypoint", "sleep"] == cmd_extra[cmd_extra.index("--entrypoint"):cmd_extra.index("--entrypoint") + 2]


def test_storage_opt_probe_uses_sandbox_image_with_network_and_pull_policy(monkeypatch):
    """Regression for #164766: quota probe must use the sandbox image and obey network/pull policy."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    captured = []

    def _run(cmd, *a, **k):
        captured.append(cmd)
        if cmd[1] == "info":
            return subprocess.CompletedProcess(cmd, 0, stdout="overlay2\n", stderr="")
        if cmd[1] == "create":
            return subprocess.CompletedProcess(cmd, 0, stdout="probe-cid\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    assert docker_env.DockerEnvironment._storage_opt_supported(
        image="offline-img:1", network=False
    ) is True
    create_cmd = next(c for c in captured if c[1] == "create")
    assert "offline-img:1" in create_cmd
    assert "hello-world" not in create_cmd
    assert "--network=none" in create_cmd
    assert ["--pull", "never"] == create_cmd[create_cmd.index("--pull"):create_cmd.index("--pull") + 2]
    assert "--cap-drop" in create_cmd and "ALL" in create_cmd


def test_offline_missing_image_probes_fail_without_caching(monkeypatch):
    """Under docker_network: false with an absent image, --pull never fails cleanly without
    latching host-unsupported so loading the image later recovers cgroup and quota support."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    image_present = False
    captured = []

    def _run(cmd, *a, **k):
        captured.append(cmd)
        if cmd[1] == "info":
            return subprocess.CompletedProcess(cmd, 0, stdout="overlay2\n", stderr="")
        if not image_present:
            return subprocess.CompletedProcess(
                cmd, 125, stdout="", stderr="Unable to find image 'offline-img:1' locally"
            )
        if cmd[1] == "create":
            return subprocess.CompletedProcess(cmd, 0, stdout="probe-cid\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    assert docker_env._cgroup_limits_available("offline-img:1", network=False) is False
    assert docker_env._cgroup_limits_ok is None
    assert docker_env.DockerEnvironment._storage_opt_supported(
        image="offline-img:1", network=False
    ) is False
    assert docker_env._storage_opt_ok is None

    # Both offline probes used --pull never and --network=none.
    cgroup_probe = next(c for c in captured if c[1] == "run")
    quota_probe = next(c for c in captured if c[1] == "create")
    for probe in (cgroup_probe, quota_probe):
        assert "--network=none" in probe
        assert ["--pull", "never"] == probe[probe.index("--pull"):probe.index("--pull") + 2]

    # Once the image is loaded locally, both probes retry and cache True.
    image_present = True
    assert docker_env._cgroup_limits_available("offline-img:1", network=False) is True
    assert docker_env._cgroup_limits_ok is True
    assert docker_env.DockerEnvironment._storage_opt_supported(
        image="offline-img:1", network=False
    ) is True
    assert docker_env._storage_opt_ok is True


@pytest.mark.platforms("not macos")
def test_airgapped_docker_environment_probes_stay_offline_without_pulls(monkeypatch):
    """E2E through DockerEnvironment(network=False): neither probe pulls or uses bridge networking."""
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = []

    def _run(cmd, *a, **k):
        calls.append(cmd)
        if len(cmd) > 1 and cmd[1] == "version":
            return subprocess.CompletedProcess(cmd, 0, stdout="Docker version", stderr="")
        if len(cmd) > 1 and cmd[1] == "info":
            return subprocess.CompletedProcess(cmd, 0, stdout="overlay2\n", stderr="")
        if len(cmd) > 1 and cmd[1] == "create":
            return subprocess.CompletedProcess(cmd, 0, stdout="quota-cid\n", stderr="")
        if len(cmd) > 1 and cmd[1] == "run" and "-d" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="sandbox-cid\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    docker_env.DockerEnvironment(
        image="offline-img:1", cpu=1.0, memory=512, disk=1024, network=False, task_id="t-airgap"
    )

    cgroup_idx, cgroup_probe = next(
        (i, c) for i, c in enumerate(calls) if len(c) > 1 and c[1] == "run" and "--rm" in c
    )
    quota_idx, quota_probe = next(
        (i, c) for i, c in enumerate(calls) if len(c) > 1 and c[1] == "create"
    )
    sandbox_idx = next(
        i for i, c in enumerate(calls) if len(c) > 1 and c[1] == "run" and "-d" in c
    )
    assert cgroup_idx < sandbox_idx
    assert quota_idx < sandbox_idx
    assert ["--entrypoint", "sleep"] == cgroup_probe[
        cgroup_probe.index("--entrypoint"):cgroup_probe.index("--entrypoint") + 2
    ]
    for probe in (cgroup_probe, quota_probe):
        assert "--network=none" in probe
        assert ["--pull", "never"] == probe[probe.index("--pull"):probe.index("--pull") + 2]
        assert "offline-img:1" in probe
        assert "hello-world" not in probe
