"""A replaced sandbox is reclaimable only after every kernel-held owner lease ends (#84969)."""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_constants import get_hermes_home
from tests.terminal_backends.test_docker_environment import _make_dummy_env
from tests.tools.test_docker_environment_reuse_candidates import _stateful_docker
from tests.waiting import wait_until
from terminal_backends import docker as docker_env
from terminal_backends.docker_reuse_owners import OWNER_LABEL, ReuseOwners


def registered_runtime_fingerprint(environment: docker_env.DockerEnvironment, container_id: str) -> str:
    """Seed the real ownership receipt for the existing-container boundary fixtures."""
    owners = environment._reuse_owners
    if owners is not None:
        with owners.transaction() as db:
            recorded = db.execute("SELECT 1 FROM containers WHERE container_id=?", (container_id,)).fetchone()
        if recorded is None:
            name = "fixture-" + uuid.uuid4().hex
            lease = owners.reserve(name, environment._labels, environment._runtime_fp)
            owners.finish(name, container_id)
            owners.release(lease)
    return environment._runtime_fp


@pytest.mark.parametrize("ending", ["release", "kill"])
def test_real_process_owner_protects_container_until_release_or_death(monkeypatch, tmp_path, ending):
    containers, _calls = _stateful_docker(monkeypatch)
    first = _make_dummy_env(persistent_filesystem=True, memory=1024)
    stale_id = first._container_id
    first.cleanup()
    assert first.wait_for_cleanup()
    ready = tmp_path / "ready"
    child_code = """
import sys
from pathlib import Path
from terminal_backends.docker_reuse_owners import ReuseOwners
store = ReuseOwners(Path(sys.argv[1]))
lease = store.claim(sys.argv[2], lambda: True)
assert lease is not None
Path(sys.argv[3]).touch()
sys.stdin.buffer.read(1)
store.release(lease)
"""
    child = subprocess.Popen(
        [sys.executable, "-c", child_code, str(get_hermes_home()), stale_id, str(ready)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    try:
        wait_until(lambda: ready.exists() or child.poll() is not None, what="child acquired sandbox lease")
        assert ready.exists(), child.communicate(timeout=10)
        replacement = _make_dummy_env(persistent_filesystem=True, memory=2048)
        assert docker_env.reap_orphan_containers(max_age_seconds=0) == 0
        assert containers[stale_id]["state"] == "running"
        if ending == "kill":
            child.kill()
            child.communicate(timeout=10)
        else:
            child.communicate(input=b"x", timeout=10)
            assert child.returncode == 0
        assert docker_env.reap_orphan_containers(max_age_seconds=0) == 1
        assert stale_id not in containers
        assert containers[replacement._container_id]["state"] == "running"
        replacement.cleanup()
        assert replacement.wait_for_cleanup()
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=10)


@pytest.mark.parametrize("guard", ["compatible", "young", "foreign-profile", "foreign-label", "missing-lock", "copied-store"])
def test_unproven_or_current_container_is_never_reaped(monkeypatch, tmp_path, guard):
    containers, _calls = _stateful_docker(monkeypatch)
    first = _make_dummy_env(persistent_filesystem=True, memory=1024)
    stale_id = first._container_id
    store = first._reuse_owners
    assert store is not None
    lease = first._reuse_lease
    assert lease is not None
    replacement = None
    if guard != "compatible":
        replacement = _make_dummy_env(persistent_filesystem=True, memory=2048)
    if guard == "missing-lock":
        lease.lock.__exit__(None, None, None)
        lease.lock.path.unlink()
        first._reuse_lease = None  # corrupted record remains, without an owner lock
    else:
        first.cleanup()
        assert first.wait_for_cleanup()
    if guard == "foreign-label":
        containers[stale_id]["labels"][OWNER_LABEL] = "0" * 32
    if guard == "copied-store":
        copied = tmp_path / "copied-home"
        destination = copied / "runtime" / "docker-reuse-owners"
        destination.mkdir(parents=True)
        shutil.copy2(store.path, destination / store.path.name)
        assert ReuseOwners(copied).namespace != store.namespace
        assert ReuseOwners(copied).reap("/usr/bin/docker", 0, None) == 0
    else:
        age = 600 if guard == "young" else 0
        profile = "unrelated-profile" if guard == "foreign-profile" else None
        assert docker_env.reap_orphan_containers(max_age_seconds=age, profile_filter=profile) == 0
    assert containers[stale_id]["state"] == "running"
    first.cleanup()
    assert first.wait_for_cleanup()
    if replacement is not None:
        replacement.cleanup()
        assert replacement.wait_for_cleanup()


def test_claim_cancels_retirement_and_removed_receipt_cannot_be_revived(monkeypatch):
    containers, _calls = _stateful_docker(monkeypatch)
    first = _make_dummy_env(persistent_filesystem=True, memory=1024)
    stale_id = first._container_id
    store = first._reuse_owners
    assert store is not None
    first.cleanup()
    assert first.wait_for_cleanup()
    replacement = _make_dummy_env(persistent_filesystem=True, memory=2048)

    revived = _make_dummy_env(persistent_filesystem=True, memory=1024)
    assert revived._container_id == stale_id
    revived.cleanup()
    assert revived.wait_for_cleanup()
    assert store.reap("/usr/bin/docker", 0, None) == 0  # claim cancelled old retirement

    successor = _make_dummy_env(persistent_filesystem=True, memory=2048)
    assert store.reap("/usr/bin/docker", 0, None) == 1
    assert stale_id not in containers
    starts = []
    assert store.claim(stale_id, lambda: starts.append(stale_id) or True) is None
    assert starts == []  # stale inventory cannot restart a retired container
    for env in (replacement, successor):
        env.cleanup()
        assert env.wait_for_cleanup()


def test_protocol_upgrade_preserves_old_container_and_rejects_downgrade_match(monkeypatch):
    containers, _calls = _stateful_docker(monkeypatch)
    old = _make_dummy_env(persistent_filesystem=True)
    stale_id = old._container_id
    legacy_fp = docker_env._runtime_reuse_fingerprint(
        old._image, old._all_run_args, workdir=old._create_cwd,
        client_env=old._run_client_env, init=not (old._image_uses_s6_init or old._snap_compat))
    containers[stale_id]["labels"]["hermes-runtime-fingerprint"] = legacy_fp
    del containers[stale_id]["labels"][OWNER_LABEL]
    old.cleanup()
    assert old.wait_for_cleanup()

    upgraded = _make_dummy_env(persistent_filesystem=True)
    assert upgraded._container_id != stale_id
    assert upgraded._runtime_fp != legacy_fp  # old client cannot match the ownership protocol
    changed = _make_dummy_env(persistent_filesystem=True, memory=2048)
    upgraded.cleanup()
    assert upgraded.wait_for_cleanup()
    assert docker_env.reap_orphan_containers(max_age_seconds=0) == 1
    assert containers[stale_id]["state"] == "running"  # unknown legacy state is never reclaimed
    changed.cleanup()
    assert changed.wait_for_cleanup()


def test_retirement_scope_separates_workspaces_sharing_a_truncated_task_id(tmp_path):
    """``hermes-task-id`` truncates at 63 chars; ``hermes-workspace`` keeps two
    ``<long-base>:ws:<digest>`` workspaces from retiring each other's containers."""
    store = ReuseOwners(tmp_path)
    shared = {"hermes-task-id": "t" * 63, "hermes-profile": "default", "hermes-egress": "off"}
    lease = store.reserve("box-a", {**shared, "hermes-workspace": "digest-a"}, "fp-old")
    store.finish("box-a", "cid-a")
    store.release(lease)

    store.supersede({**shared, "hermes-workspace": "digest-b"}, "fp-new")
    with store.transaction() as db:
        assert db.execute("SELECT superseded FROM containers WHERE name='box-a'").fetchone()[0] is None

    store.supersede({**shared, "hermes-workspace": "digest-a"}, "fp-new")
    with store.transaction() as db:
        assert db.execute("SELECT superseded FROM containers WHERE name='box-a'").fetchone()[0] is not None


def test_reap_accepts_the_unprefixed_name_podman_inspect_returns(tmp_path, monkeypatch):
    """Podman inspect reports ``Name`` without Docker's leading slash (#84969 review)."""
    store = ReuseOwners(tmp_path)
    labels = {"hermes-task-id": "t", "hermes-profile": "p", "hermes-egress": "off"}
    lease = store.reserve("hermes-box", labels, "fp")
    store.finish("hermes-box", "cid-1")
    store.release(lease)
    store.supersede(labels, "fp-new")

    record = {"Id": "cid-1", "Name": "hermes-box",
              "Config": {"Labels": {OWNER_LABEL: store.namespace, "hermes-runtime-fingerprint": "fp"}},
              "State": {"Running": False}}

    def fake_run_capture(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(record), stderr="")

    monkeypatch.setattr("terminal_backends.docker_reuse_owners.run_capture", fake_run_capture)
    monkeypatch.setattr("terminal_backends.docker_reuse_owners.strip_sandbox_privileges", lambda *a, **k: None)
    assert store.reap("/usr/bin/docker", 0, None) == 1


def test_delayed_cleanup_cannot_release_a_later_recoverys_owner(monkeypatch):
    containers, _calls = _stateful_docker(monkeypatch)
    env = _make_dummy_env(persistent_filesystem=True, memory=1024)
    stale_id = env._container_id
    entered, finish = threading.Event(), threading.Event()

    def strip(_docker, _container):
        entered.set()
        assert finish.wait(5)

    monkeypatch.setattr(docker_env, "strip_sandbox_privileges", strip)
    env.cleanup()
    try:
        assert entered.wait(5)
        assert env._recreate_container()
        current_lease = env._reuse_lease
        assert current_lease is not None
    finally:
        finish.set()
        assert env.wait_for_cleanup()
    replacement = _make_dummy_env(persistent_filesystem=True, memory=2048)
    assert env._reuse_lease is current_lease
    assert docker_env.reap_orphan_containers(max_age_seconds=0) == 0
    assert containers[stale_id]["state"] == "running"
    env.cleanup()
    assert env.wait_for_cleanup()
    assert docker_env.reap_orphan_containers(max_age_seconds=0) == 1
    replacement.cleanup()
    assert replacement.wait_for_cleanup()


def test_long_ids_are_reused_under_id_list_truncation(monkeypatch):
    """``docker run`` reports the full 64-hex id while the daemon's id list shows 12
    unless ``--no-trunc`` is given: the registry must still match them (#84969 review)."""
    containers, _calls = _stateful_docker(monkeypatch, long_ids=True)
    first = _make_dummy_env(persistent_filesystem=True, task_id="id-shape")
    assert len(first._container_id) == 64
    second = _make_dummy_env(persistent_filesystem=True, task_id="id-shape")
    assert second._container_id == first._container_id
    assert containers[first._container_id]["state"] == "running"
    for env in (first, second):
        env.cleanup()
        assert env.wait_for_cleanup()


def test_registry_namespace_survives_a_remount(tmp_path, monkeypatch):
    """The namespace must not hash the mount device: the same store remounted (only
    ``st_dev`` changed) keeps its identity; a copy on a new inode still differs (#84969 review)."""
    store = ReuseOwners(tmp_path)
    namespace = store.namespace
    store_parent = store.path.parent  # the directory whose stat feeds the namespace
    real_stat = Path.stat
    remounted_paths = []

    def remounted(self, *args, **kwargs):
        result = real_stat(self, *args, **kwargs)
        if self == store_parent:
            remounted_paths.append(self)
            return SimpleNamespace(st_mode=result.st_mode, st_dev=987654, st_ino=result.st_ino)
        return result

    monkeypatch.setattr(Path, "stat", remounted)
    assert ReuseOwners(tmp_path).namespace == namespace
    assert remounted_paths


def test_busy_ownership_database_defers_recovery_instead_of_raising(monkeypatch):
    """A held BEGIN IMMEDIATE must fail recovery softly (False, lease kept), never escape
    as OperationalError, and the retry after the lock frees succeeds (#84969 review)."""
    containers, _calls = _stateful_docker(monkeypatch)
    env = _make_dummy_env(persistent_filesystem=True)
    store = env._reuse_owners
    assert store is not None and env._reuse_lease is not None
    containers.clear()  # the container is gone out-of-band
    lease = env._reuse_lease
    real_connect = sqlite3.connect
    monkeypatch.setattr("terminal_backends.docker_reuse_owners.sqlite3.connect",
                        lambda *a, **k: real_connect(*a, timeout=0.2))
    blocker = real_connect(store.path)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        assert env._recreate_container() is False
    finally:
        blocker.rollback()
        blocker.close()
    assert env._reuse_lease is lease  # kept for the next retry
    assert env._recreate_container() is True
    assert env._reuse_lease is not None
    env.cleanup()
    assert env.wait_for_cleanup()


def test_reap_retires_rows_for_confirmed_missing_containers(tmp_path, monkeypatch):
    """A superseded row whose container is confirmed gone is retired; a daemon that
    cannot be reached keeps its row for a later sweep (#84969 review)."""
    store = ReuseOwners(tmp_path)
    labels = {"hermes-task-id": "t", "hermes-profile": "p", "hermes-egress": "off"}
    lease = store.reserve("hermes-box", labels, "fp")
    store.finish("hermes-box", "cid-1")
    store.release(lease)
    store.supersede(labels, "fp-new")

    def absent(argv, **kwargs):
        raise subprocess.CalledProcessError(1, argv, output="", stderr="Error: No such container: cid-1")

    monkeypatch.setattr("terminal_backends.docker_reuse_owners.run_capture", absent)
    assert store.reap("/usr/bin/docker", 0, None) == 1
    with store.transaction() as db:
        assert db.execute("SELECT retired FROM containers WHERE name='hermes-box'").fetchone()[0] == 1

    lease = store.reserve("hermes-box-2", labels, "fp")
    store.finish("hermes-box-2", "cid-2")
    store.release(lease)
    store.supersede(labels, "fp-new")

    def unavailable(argv, **kwargs):
        raise subprocess.CalledProcessError(
            1, argv, output="", stderr="Cannot connect to the Docker daemon at unix:///var/run/docker.sock")

    monkeypatch.setattr("terminal_backends.docker_reuse_owners.run_capture", unavailable)
    assert store.reap("/usr/bin/docker", 0, None) == 0
    with store.transaction() as db:
        assert db.execute("SELECT retired FROM containers WHERE name='hermes-box-2'").fetchone()[0] == 0


def test_reap_removes_without_holding_the_write_lock(tmp_path, monkeypatch):
    """A slow stop/remove must not starve other registry processes: no write transaction
    is held while Docker waits (#84969 review)."""
    store = ReuseOwners(tmp_path)
    labels = {"hermes-task-id": "t", "hermes-profile": "p", "hermes-egress": "off"}
    lease = store.reserve("hermes-box", labels, "fp")
    store.finish("hermes-box", "cid-1")
    store.release(lease)
    store.supersede(labels, "fp-new")

    record = {"Id": "cid-1", "Name": "hermes-box",
              "Config": {"Labels": {OWNER_LABEL: store.namespace, "hermes-runtime-fingerprint": "fp"}},
              "State": {"Running": True}}
    stop_entered, stop_release = threading.Event(), threading.Event()

    def fake_run_capture(argv, **kwargs):
        sub = argv[1]
        if sub == "inspect":
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(record), stderr="")
        if sub == "stop":
            stop_entered.set()
            assert stop_release.wait(5)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if sub == "rm":
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        raise AssertionError(sub)

    monkeypatch.setattr("terminal_backends.docker_reuse_owners.run_capture", fake_run_capture)
    monkeypatch.setattr("terminal_backends.docker_reuse_owners.strip_sandbox_privileges", lambda *a, **k: None)
    done: list[int] = []
    worker = threading.Thread(target=lambda: done.append(store.reap("/usr/bin/docker", 0, None)), daemon=True)
    worker.start()
    assert stop_entered.wait(5)
    probe = sqlite3.connect(store.path, timeout=1)  # would raise if reap held BEGIN IMMEDIATE
    probe.execute("BEGIN IMMEDIATE")
    probe.rollback()
    probe.close()
    stop_release.set()
    worker.join(10)
    assert not worker.is_alive()
    assert done == [1]
