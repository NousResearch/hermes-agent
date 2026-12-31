"""Reuse candidate selection must not let an irremovable running box mask a
stopped compatible sibling, recovery must keep the tracked cwd, and snap label
staging must not leak dirs across SIGKILL (#84969 review)."""

import gc
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from terminal_backends import docker as docker_env
from tests.terminal_backends.test_docker_environment import _labels_in_run_args, _make_dummy_env


@pytest.fixture(autouse=True)
def _teardowns_finish_under_the_fakes(monkeypatch):
    """Join daemon teardown workers before monkeypatch unwinds (same contract as
    test_docker_ownership_handback)."""
    yield
    gc.collect()
    assert docker_env.DockerEnvironment.wait_for_all_teardowns(timeout=10)


def _stateful_docker(monkeypatch, fail_start: bool = False, *, long_ids: bool = False, fail_rm: bool = False):
    """Fake docker boundary with per-container state, labels, image and network."""
    containers: dict[str, dict] = {}
    calls: list[list[str]] = []

    def _resolve(cid):
        """Docker resolves an id prefix; the fake models that for truncated lookups."""
        if cid in containers:
            return cid
        return next((full for full in containers if full.startswith(cid)), None)

    def _ps(cmd):
        filters = [cmd[i + 1] for i, arg in enumerate(cmd[:-1]) if arg == "--filter"]
        labels = [pair[6:].split("=", 1) for pair in filters if pair.startswith("label=")]
        states = [pair[7:] for pair in filters if pair.startswith("status=")]
        # The daemon shows 12-char ids unless --no-trunc is given (#84969 review).
        shown = lambda cid: cid if not long_ids or "--no-trunc" in cmd else cid[:12]
        return "".join(
            (f"{shown(cid)}\t{rec['state']}\n" if "{{.State}}" in cmd[-1] else f"{shown(cid)}\n")
            for cid, rec in containers.items()
            if all(rec["labels"].get(k) == v for k, v in labels)
            and (not states or rec["state"] in states)
        ), 0

    def _create(cmd):
        cid = (f"{len(containers)}" + "a" * 63) if long_ids else f"cid-{len(containers)}"
        containers[cid] = {
            "image": cmd[-3],
            "network": "none" if "--network=none" in cmd else "bridge",
            "state": "running",
            "labels": dict(pair.split("=", 1) for pair in _labels_in_run_args(cmd)),
            "name": cmd[cmd.index("--name") + 1],
        }
        label_file = Path(cmd[cmd.index("--label-file") + 1])
        containers[cid]["labels"].update(
            pair.split("=", 1) for pair in label_file.read_text(encoding="utf-8").splitlines())
        return cid, 0

    def _inspect(cmd):
        full = _resolve(cmd[-1])
        if full is None:
            return "Error: No such container: " + cmd[-1], 1
        rec = containers[full]
        record = {"Id": cmd[-1], "Name": "/" + rec["name"],
                  "Config": {"Labels": rec["labels"], "User": ""}, "Mounts": [],
                  "State": {"Running": rec["state"] == "running"}}
        if "--format" not in cmd:
            return json.dumps([record]), 0
        fmt = cmd[cmd.index("--format") + 1]
        if fmt == "{{json .}}":
            return json.dumps(record), 0
        if fmt == "{{json .Mounts}}":
            return json.dumps(rec.get("mounts", [])), 0
        if fmt.startswith('{{index .Config.Labels "'):
            key = fmt.split('"')[1]
            return rec["labels"].get(key, ""), 0
        if fmt == "{{.Config.Image}}":
            return rec["image"], 0
        if fmt == "{{.HostConfig.NetworkMode}}":
            return rec["network"], 0
        assert fmt == '{{index .Config.Labels "hermes-runtime-fingerprint"}}'
        return rec["labels"].get("hermes-runtime-fingerprint", ""), 0

    def _image_inspect(cmd):
        assert cmd[2] == "inspect"
        return ("null" if "Entrypoint" in cmd[-2] else "sha256:fake\n"), 0

    def _set_state(state):
        def _handler(cmd):
            cid = _resolve(cmd[-1])
            if cid is None:
                return "", 1
            containers[cid]["state"] = state
            return "", 0
        return _handler

    def _rm(cmd):
        cid = _resolve(cmd[-1])
        if cid is None:
            return "", 0
        if not fail_rm and ("-f" in cmd or containers[cid]["state"] != "running"):
            del containers[cid]
            return "", 0
        return "", 1  # plain rm refuses a running container, like the daemon

    handlers = {
        "version": lambda cmd: ("Docker version", 0),
        "info": lambda cmd: ("vfs", 0),  # not overlay2: --storage-opt stays off, deterministically
        "ps": _ps,
        "run": _create,
        "inspect": _inspect,
        "image": _image_inspect,
        "pull": lambda cmd: ("", 0),
        "start": (lambda cmd: ("start refused", 1)) if fail_start else _set_state("running"),
        "stop": _set_state("exited"),
        "rm": _rm,
    }

    def _run(cmd, **kwargs):
        calls.append(list(cmd))
        sub = cmd[1] if len(cmd) > 1 else ""
        handler = handlers.get(sub)
        stdout, code = handler(cmd) if handler else ("", 0)
        if kwargs.get("check") and code:
            raise subprocess.CalledProcessError(code, cmd)
        return subprocess.CompletedProcess(cmd, code, stdout=stdout, stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env, "_cgroup_limits_ok", True)
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)
    return containers, calls


def test_stopped_compatible_candidate_is_not_masked_by_running_drifted_sibling(monkeypatch):
    """Shared key + pinned image drift: when the daemon could not remove the running old-image
    box, the stopped box on the requested image must win instead of a fresh create."""
    containers, _calls = _stateful_docker(monkeypatch, fail_rm=True)
    shared = {"shared_container_key": "trusted-team", "persistent_filesystem": True,
              "task_id": "shared-img"}
    first = _make_dummy_env(image="python:3.11", image_pinned=True, **shared)
    second = _make_dummy_env(image="python:3.12", image_pinned=True, **shared)
    assert second._container_id != first._container_id
    assert first._container_id in containers  # the refused removal left the drifted box running

    containers[second._container_id]["state"] = "exited"  # idle-stopped later
    third = _make_dummy_env(image="python:3.12", image_pinned=True, **shared)
    assert third._container_id == second._container_id
    assert containers[third._container_id]["state"] == "running"


def test_stopped_airgapped_candidate_is_not_masked_by_running_bridge_sibling(monkeypatch):
    """Shared key + docker_network=false: when the daemon could not remove the running bridge
    box, the stopped ``--network=none`` sibling must be selected."""
    containers, _calls = _stateful_docker(monkeypatch, fail_rm=True)
    shared = {"shared_container_key": "trusted-team", "persistent_filesystem": True,
              "task_id": "shared-net"}
    first = _make_dummy_env(network=True, **shared)
    second = _make_dummy_env(network=False, **shared)
    assert second._container_id != first._container_id
    assert containers[second._container_id]["network"] == "none"

    containers[second._container_id]["state"] = "exited"
    third = _make_dummy_env(network=False, **shared)
    assert third._container_id == second._container_id


def test_unpinned_default_image_preserves_the_running_shared_sandbox(monkeypatch):
    """A compatible new-image sibling must not bypass the default-image approval guard."""
    containers, _calls = _stateful_docker(monkeypatch, fail_rm=True)
    shared = {"shared_container_key": "trusted-team", "persistent_filesystem": True}
    first = _make_dummy_env(image="python:3.11", **shared)
    second = _make_dummy_env(image="python:3.12", image_pinned=True, **shared)
    containers[second._container_id]["state"] = "exited"

    third = _make_dummy_env(image="python:3.12", **shared)

    assert third._container_id == first._container_id
    assert third._image == "python:3.11"
    assert containers[second._container_id]["state"] == "exited"


@pytest.mark.parametrize("shared_key", ["trusted-team", ""])
def test_lockdown_replaces_a_running_container_only_under_an_explicit_shared_key(monkeypatch, shared_key):
    """A shared key names one container, so ``docker_network: false`` replaces it while it runs. A
    running container without a key or an ownership record may hold another process's work."""
    containers, _calls = _stateful_docker(monkeypatch)
    options = {"shared_container_key": shared_key, "persistent_filesystem": True}
    first = _make_dummy_env(network=True, **options)
    name = containers[first._container_id]["name"]
    containers[first._container_id]["labels"].pop(docker_env.OWNER_LABEL, None)  # created by an older build

    second = _make_dummy_env(network=False, **options)

    assert containers[second._container_id]["network"] == "none"
    assert (name in {record["name"] for record in containers.values()}) is (not shared_key)


@pytest.mark.parametrize("change", [{"image": "python:3.12", "image_pinned": True}, {"network": False}])
def test_shared_replacement_leaves_a_container_whose_cwd_bind_is_refused(monkeypatch, change):
    """The forced replacement under a shared key applies to reusable containers only: one whose cwd
    bind the mount guard refuses may be another session's own request and keeps running."""
    containers, calls = _stateful_docker(monkeypatch)
    options = {"shared_container_key": "trusted-team", "persistent_filesystem": True}
    refused = _make_dummy_env(**options)._container_id
    containers[refused]["mounts"] = [
        {"Type": "bind", "Source": str(Path.home()), "Destination": "/workspace", "RW": True}]
    calls.clear()

    replacement = _make_dummy_env(**options, **change)

    assert replacement._container_id != refused
    assert containers[refused]["state"] == "running"
    assert not [cmd for cmd in calls if cmd[1] == "rm"]


def test_compatible_stopped_container_is_found_behind_many_drifted_ones(monkeypatch):
    """The cap on inspected mounts applies after fingerprint matches were moved to the front."""
    containers, _calls = _stateful_docker(monkeypatch)
    wanted = _make_dummy_env(persistent_filesystem=True, memory=1024)._container_id
    for index in range(docker_env._REUSE_CANDIDATE_LIMIT):
        _make_dummy_env(persistent_filesystem=True, memory=2048 + index)
    containers[wanted]["state"] = "exited"

    assert _make_dummy_env(persistent_filesystem=True, memory=1024)._container_id == wanted


def test_superseded_running_container_is_reaped_only_after_last_owner_releases(monkeypatch):
    """Config drift must not leak an abandoned running container or kill an active sibling."""
    containers, _calls = _stateful_docker(monkeypatch)
    first = _make_dummy_env(persistent_filesystem=True, memory=1024)
    sibling = _make_dummy_env(persistent_filesystem=True, memory=1024)
    stale_id = first._container_id
    replacement = _make_dummy_env(persistent_filesystem=True, memory=2048)
    assert sibling._container_id == stale_id != replacement._container_id
    assert docker_env.reap_orphan_containers(max_age_seconds=0) == 0
    first.cleanup()
    assert first.wait_for_cleanup()
    assert docker_env.reap_orphan_containers(max_age_seconds=0) == 0
    sibling.cleanup()
    assert sibling.wait_for_cleanup()

    assert docker_env.reap_orphan_containers(max_age_seconds=0) == 1
    assert stale_id not in containers
    assert containers[replacement._container_id]["state"] == "running"


def test_failed_reuse_start_restores_the_requested_image(monkeypatch):
    """A refused attach after default-image adoption must not leak the preserved
    sandbox's image into the fresh container: the request-side image wins."""
    containers, _calls = _stateful_docker(monkeypatch, fail_start=True)
    shared = {"shared_container_key": "trusted-team", "persistent_filesystem": True,
              "task_id": "img-adopt"}
    first = _make_dummy_env(image="python:3.11", **shared)
    containers[first._container_id]["state"] = "exited"

    second = _make_dummy_env(image="python:3.12", **shared)

    assert second._image == "python:3.12"
    assert containers[second._container_id]["image"] == "python:3.12"
    assert containers[first._container_id]["state"] == "exited"  # preserved, never killed


def test_recreate_container_starts_in_the_tracked_cwd(monkeypatch):
    """Recovery after out-of-band removal must recreate at the session's current
    cwd, not the original creation cwd — otherwise ``pwd`` silently regresses."""
    containers, calls = _stateful_docker(monkeypatch)
    env = _make_dummy_env(task_id="cwd-recovery", cwd="/root", persistent_filesystem=True)
    env.cwd = "/opt/transient"  # the session cd'd after creation
    containers.clear()  # container removed out-of-band

    assert env._recreate_container()
    run_cmds = [c for c in calls if len(c) > 1 and c[1] == "run"]
    assert run_cmds, "recovery must create a fresh container"
    assert run_cmds[-1][run_cmds[-1].index("-w") + 1] == "/opt/transient"


def test_snap_label_sweep_removes_only_stale_owned_dirs(monkeypatch, tmp_path):
    """A SIGKILLed snap-mode creator leaves its 0700 label dir under $HOME; the
    once-per-process sweep removes only stale dirs with our prefix and mode."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(docker_env, "_snap_label_dirs_swept", False)
    old = time.time() - docker_env._SNAP_LABEL_STALE_SECONDS - 60

    def _dir(name, mode):
        path = home / name
        path.mkdir(mode=mode)
        os.chmod(path, mode)
        os.utime(path, (old, old))
        return path

    stale = home / "hermes-docker-label-stale"
    stale.mkdir(mode=0o700)
    os.chmod(stale, 0o700)
    (stale / "runtime.label").write_text("k=v\n", encoding="utf-8")
    os.utime(stale, (old, old))  # last: writing inside bumps the dir mtime
    fresh = home / "hermes-docker-label-fresh"
    fresh.mkdir(mode=0o700)
    foreign = _dir("other-prefix-stale", 0o700)
    wide = _dir("hermes-docker-label-wide", 0o755)

    docker_env._sweep_stale_snap_label_dirs()

    assert not stale.exists()
    assert fresh.exists() and foreign.exists() and wide.exists()
