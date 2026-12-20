"""Superseded side/test-environment generations (`gen-*`) are reclaimed by `pm gc`."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import pytest


def _make_gen(root: Path, hex32: str, *, age_seconds: float, now: float) -> Path:
    gen = root / f"gen-{hex32}"
    (gen / "venv").mkdir(parents=True)
    payload = gen / "venv" / "marker.txt"
    payload.write_text(hex32, encoding="utf-8")
    ts = now - age_seconds
    for target in (payload, gen / "venv", gen):
        os.utime(target, (ts, ts))
    return gen


def test_cmd_gc_reclaims_stale_testenv_generations_and_keeps_active_and_young(
    tmp_path, monkeypatch, capsys
):
    from pm import cli as pm_cli

    now = time.time()
    state_dir = tmp_path / "state"
    testenv = state_dir / "test-environment"

    active = _make_gen(testenv, "a" * 32, age_seconds=10 * 86400, now=now)
    stale_1 = _make_gen(testenv, "b" * 32, age_seconds=3 * 86400, now=now)
    stale_2 = _make_gen(testenv, "c" * 32, age_seconds=2 * 86400, now=now)
    young = _make_gen(testenv, "d" * 32, age_seconds=3600, now=now)
    (testenv / "active.json").write_text(
        json.dumps({"generation": active.name, "inputs": "deadbeef"}),
        encoding="utf-8",
    )

    monkeypatch.setattr("hermes_cli.runtime_state.collect_generations", lambda *a, **kw: [])
    monkeypatch.setattr("pm.runtime.collect_runtime_generations", lambda root: [])
    monkeypatch.setattr("pm.install_states.collect_orphan_install_states", lambda root: [])
    monkeypatch.setattr(pm_cli, "_gc_store", lambda store, facts: (0, 1))
    monkeypatch.setattr("pm.paths.writable_store_root", lambda: tmp_path / "store")
    monkeypatch.setattr("pm.lock.Facts", lambda root: None)
    monkeypatch.setattr("pm.paths.repo_root", lambda: tmp_path)
    monkeypatch.setattr("pm.environments.install_state_dir", lambda project: state_dir)
    monkeypatch.setattr("pm.environments.installs_root", lambda: tmp_path / "installs")

    assert pm_cli.cmd_gc(None) == 0

    out = capsys.readouterr().out
    assert "2 test environment generations" in out, out
    assert active.is_dir(), "active.json selected generation must survive"
    assert young.is_dir(), "<24h generation must survive"
    assert not stale_1.exists(), "superseded >24h generation must be removed"
    assert not stale_2.exists(), "superseded >24h generation must be removed"


@pytest.mark.platforms("posix")
def test_testenv_gc_skips_open_fd_and_install_lock_and_missing_active_json(tmp_path):
    from pm.filesystem import lock_fd
    from pm.operations import collect_environment_generations

    now = time.time()
    testenv = tmp_path / "test-environment"
    active = _make_gen(testenv, "1" * 32, age_seconds=5 * 86400, now=now)
    held_gen = _make_gen(testenv, "2" * 32, age_seconds=5 * 86400, now=now)

    # 1. Missing active.json -> fail closed, collect nothing
    assert collect_environment_generations(testenv) == []
    assert held_gen.is_dir()

    (testenv / "active.json").write_text(
        json.dumps({"generation": active.name, "inputs": "ok"}),
        encoding="utf-8",
    )

    # 2. In-flight .install.lock -> yield immediately
    with (testenv / ".install.lock").open("a+b") as mutex:
        assert lock_fd(mutex.fileno(), wait=False)
        assert collect_environment_generations(testenv) == []
    assert held_gen.is_dir()

    # 3. Open FD inside held_gen -> spared until FD closes
    with (held_gen / "venv" / "marker.txt").open("rb") as fh:
        assert fh.read(4) == b"2222"
        assert collect_environment_generations(testenv) == []
        assert held_gen.is_dir()

    # 4. Once FD is closed, stale generation is collected
    assert collect_environment_generations(testenv) == [held_gen]
    assert not held_gen.exists()
    assert active.is_dir()
