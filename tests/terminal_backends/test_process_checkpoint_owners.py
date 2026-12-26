"""A multiplexed process registry checkpoints each job in its own profile (#176763)."""

import json
import os
from pathlib import Path

import pytest

from agent.runtime_scope import bind_profile_scope
from terminal_backends.process_registry import ProcessRegistry, ProcessSession
from terminal_backends.process_registry_output_log import output_dir
import utils


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    design = root / "profiles" / "design"
    design.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root, design


def _ids(home):
    return {entry["session_id"] for entry in json.loads((home / "processes.json").read_text(encoding="utf-8"))}


@pytest.mark.parametrize("design_key", ["agent:design:telegram:dm:2", "job-42"])
def test_each_profile_recovers_its_own_job_and_clears_its_last_exit(profiles, design_key):
    root, design = profiles
    registry = ProcessRegistry()
    with bind_profile_scope(design, hydrate_secrets=False):
        job = registry._new_session("render", "job-42", "job-42", design_key, None, pid=os.getpid())
        registry._running[job.id] = job
        registry._write_checkpoint()
    with bind_profile_scope(root, hydrate_secrets=False):
        chat = registry._new_session("build", "t", "t", "agent:main:telegram:dm:1", None, pid=os.getpid())
        registry._running[chat.id] = chat
        registry._write_checkpoint()
        assert _ids(root) == {chat.id}
        assert _ids(design) == {job.id}
        restarted = ProcessRegistry()
        assert restarted.recover_from_checkpoint() == 1
        assert set(restarted._running) == {chat.id}
    with bind_profile_scope(design, hydrate_secrets=False):
        assert restarted.recover_from_checkpoint() == 1
        assert set(restarted._running) == {chat.id, job.id}
        # Pruning a detached job can run on another profile's tick.
        restarted._prune_uncollected_detached(restarted._running[chat.id])
        assert _ids(root) == set()
        assert _ids(design) == {job.id}


def test_failed_write_preserves_worker_handoff_and_unreaped_scope(profiles, monkeypatch):
    root, design = profiles
    registry = ProcessRegistry()
    with bind_profile_scope(design, hydrate_secrets=False):
        job = ProcessSession(id="proc_render", command="render", pid=os.getpid())
        registry._running[job.id] = job
        log = output_dir() / "proc_worker.log"
        log.parent.mkdir(parents=True)
        log.touch()
        worker = {"session_id": "proc_worker", "output_log": str(log), "pid": os.getpid()}
        (design / "processes.json").write_text(json.dumps([worker]), encoding="utf-8")
        pending = {"session_id": "proc_scope", "systemd_unit": "hermes-worker-proc_scope.scope"}
        registry._write_checkpoint(extra_entries=[pending])
        expected = {job.id, "proc_worker", "proc_scope"}
        assert _ids(design) == expected

    write = utils.atomic_json_write
    attempts = []

    def fail_once(path, entries):
        if path.parent == design:
            attempts.append(len(entries))
            if len(attempts) == 1:
                raise OSError("transient failure")
        write(path, entries)

    monkeypatch.setattr(utils, "atomic_json_write", fail_once)
    with bind_profile_scope(root, hydrate_secrets=False):
        other = ProcessSession(id="proc_build", command="build", pid=os.getpid())
        registry._running[other.id] = other
        registry._write_checkpoint()
        assert attempts == [3]
        assert _ids(design) == expected
        assert _ids(root) == {other.id}
        registry._write_checkpoint()
        assert _ids(design) == expected
    with bind_profile_scope(design, hydrate_secrets=False):
        registry._write_checkpoint(extra_entries=[])
        assert _ids(design) == {job.id, "proc_worker"}
