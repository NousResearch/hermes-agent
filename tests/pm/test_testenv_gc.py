"""Superseded side/test-environment generations (`gen-*`) are reclaimed by `pm gc`."""
from __future__ import annotations

import errno
import json
import logging
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import venv

import pytest


def _age_tree(root: Path, ts: float) -> None:
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        base = Path(dirpath)
        for name in filenames:
            target = base / name
            if not target.is_symlink():
                os.utime(target, (ts, ts))
        for name in dirnames:
            target = base / name
            if not target.is_symlink():
                os.utime(target, (ts, ts))
    os.utime(root, (ts, ts))


def _make_gen(
    root: Path, hex32: str, *, age_seconds: float, now: float, leased: bool = True,
) -> Path:
    from pm.operations import install_environment_lease

    gen = root / f"gen-{hex32}"
    (gen / "venv").mkdir(parents=True)
    payload = gen / "venv" / "marker.txt"
    payload.write_text(hex32, encoding="utf-8")
    if leased:
        install_environment_lease(gen)
    _age_tree(gen, now - age_seconds)
    return gen


def _make_real_venv_gen(root: Path, hex32: str, *, age_seconds: float, now: float) -> Path:
    from pm.operations import install_environment_lease

    gen = root / f"gen-{hex32}"
    gen.mkdir(parents=True)
    venv.EnvBuilder(symlinks=(os.name != "nt"), with_pip=False).create(gen / "venv")
    install_environment_lease(gen)
    _age_tree(gen, now - age_seconds)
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


@pytest.mark.platforms("posix")
def test_testenv_gc_skips_live_cwd_exe_cmdline_and_mmap_holders(tmp_path):
    from pm.environments import venv_python
    from pm.operations import collect_environment_generations

    now = time.time()
    testenv = tmp_path / "test-environment"
    active = _make_gen(testenv, "1" * 32, age_seconds=5 * 86400, now=now)
    cwd_gen = _make_gen(testenv, "2" * 32, age_seconds=5 * 86400, now=now)
    exe_gen = _make_gen(testenv, "3" * 32, age_seconds=5 * 86400, now=now)
    sym_gen = _make_real_venv_gen(testenv, "4" * 32, age_seconds=5 * 86400, now=now)
    mmap_gen = _make_gen(testenv, "5" * 32, age_seconds=5 * 86400, now=now)
    free_gen = _make_gen(testenv, "6" * 32, age_seconds=5 * 86400, now=now)
    (testenv / "active.json").write_text(
        json.dumps({"generation": active.name, "inputs": "ok"}),
        encoding="utf-8",
    )

    wait_code = "import sys; print('ready', flush=True); sys.stdin.readline()"
    old_ts = now - 5 * 86400

    # 1. Subprocess with cwd inside cwd_gen (no open FD inside cwd_gen)
    cwd_proc = subprocess.Popen(
        [sys.executable, "-c", wait_code],
        cwd=cwd_gen / "venv",
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    # 2. Subprocess whose real executable binary resides inside exe_gen
    #    Use copyfile + chmod (never copy2/copystat: macOS SIP flags on /bin/cat fail chflags).
    cat_src = shutil.which("cat") or "/bin/cat"
    bin_dir = exe_gen / "venv" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    copied_cat = bin_dir / "cat-holder"
    shutil.copyfile(cat_src, copied_cat)
    copied_cat.chmod(0o755)
    _age_tree(exe_gen, old_ts)
    exe_proc = subprocess.Popen(
        [str(copied_cat)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )

    # 3. Subprocess launched via a real symlinked venv interpreter inside sym_gen
    sym_py = venv_python(sym_gen / "venv")
    sym_proc = subprocess.Popen(
        [str(sym_py), "-c", wait_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    # 4. File memory-mapped from mmap_gen with its underlying FD already closed
    mapped_path = mmap_gen / "venv" / "lib_ext.so"
    mapped_path.write_bytes(b"\0" * 4096)
    _age_tree(mmap_gen, old_ts)
    raw_fd = os.open(mapped_path, os.O_RDONLY)
    mm = mmap.mmap(raw_fd, 4096, access=mmap.ACCESS_READ)
    os.close(raw_fd)

    try:
        assert cwd_proc.stdout is not None and cwd_proc.stdout.readline().strip() == "ready"
        assert sym_proc.stdout is not None and sym_proc.stdout.readline().strip() == "ready"
        assert exe_proc.stdin is not None and exe_proc.stdout is not None
        exe_proc.stdin.write(b"ready\n")
        exe_proc.stdin.flush()
        assert exe_proc.stdout.readline() == b"ready\n"

        # Only free_gen is unheld; all four live-held stale generations survive.
        removed = collect_environment_generations(testenv)
        assert removed == [free_gen]
        assert not free_gen.exists()
        for kept in (active, cwd_gen, exe_gen, sym_gen, mmap_gen):
            assert kept.is_dir(), f"{kept.name} must survive while held"
    finally:
        mm.close()
        cwd_proc.communicate("done\n", timeout=10)
        sym_proc.communicate("done\n", timeout=10)
        if exe_proc.stdin is not None:
            exe_proc.stdin.close()
        exe_proc.wait(timeout=10)

    # Once every holder has exited / unmapped, all four stale generations are reclaimed.
    reclaimed = collect_environment_generations(testenv)
    assert set(reclaimed) == {cwd_gen, exe_gen, sym_gen, mmap_gen}
    for gone in (cwd_gen, exe_gen, sym_gen, mmap_gen):
        assert not gone.exists()
    assert active.is_dir()


def test_testenv_gc_rmtree_oserror_skips_failed_and_collects_remaining(
    tmp_path, monkeypatch, caplog
):
    from pm import operations

    now = time.time()
    testenv = tmp_path / "test-environment"
    active = _make_gen(testenv, "a" * 32, age_seconds=5 * 86400, now=now)
    stale_1 = _make_gen(testenv, "b" * 32, age_seconds=5 * 86400, now=now)
    stale_fail = _make_gen(testenv, "c" * 32, age_seconds=5 * 86400, now=now)
    stale_3 = _make_gen(testenv, "d" * 32, age_seconds=5 * 86400, now=now)
    (testenv / "active.json").write_text(
        json.dumps({"generation": active.name, "inputs": "ok"}),
        encoding="utf-8",
    )

    real_rmtree = shutil.rmtree

    def flaky_rmtree(target, *args, **kwargs):
        if Path(str(target).removeprefix("\\\\?\\")).name == stale_fail.name:
            raise PermissionError("device or resource busy")
        return real_rmtree(target, *args, **kwargs)

    monkeypatch.setattr(operations.shutil, "rmtree", flaky_rmtree)
    with caplog.at_level(logging.WARNING, logger="pm.operations"):
        removed = operations.collect_environment_generations(testenv)

    assert removed == [stale_1, stale_3]
    assert not stale_1.exists()
    assert not stale_3.exists()
    assert stale_fail.is_dir(), "failed generation remains on disk without aborting the loop"
    assert active.is_dir()
    assert any(stale_fail.name in rec.getMessage() for rec in caplog.records)


@pytest.mark.platforms("posix")
def test_testenv_gc_non_proc_lsof_fallback_and_fail_closed(tmp_path, monkeypatch, caplog):
    from pm import operations

    now = time.time()
    testenv = tmp_path / "test-environment"
    active = _make_gen(testenv, "1" * 32, age_seconds=5 * 86400, now=now)
    held_gen = _make_gen(testenv, "2" * 32, age_seconds=5 * 86400, now=now)
    free_gen = _make_gen(testenv, "3" * 32, age_seconds=5 * 86400, now=now)
    (testenv / "active.json").write_text(
        json.dumps({"generation": active.name, "inputs": "ok"}),
        encoding="utf-8",
    )

    # Force the macOS/BSD branch where /proc/self/fd does not exist.
    monkeypatch.setattr(operations, "_PROC_ROOT", tmp_path / "no-proc")

    # 1. Missing lsof -> fail closed with warning, delete nothing.
    with monkeypatch.context() as mp, caplog.at_level(logging.WARNING, logger="pm.operations"):
        mp.setattr(operations, "_resolve_posix_tool", lambda name, dirs: None)
        assert operations.collect_environment_generations(testenv) == []
    assert held_gen.is_dir() and free_gen.is_dir()
    assert any("cannot inspect live environment holders" in r.getMessage() for r in caplog.records)

    # 2. Failing lsof (exit 1 without self-PID output) -> fail closed, delete nothing.
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    bad_lsof = fake_bin / "lsof"
    bad_lsof.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    bad_lsof.chmod(0o755)
    with monkeypatch.context() as mp:
        mp.setattr(
            operations,
            "_resolve_posix_tool",
            lambda name, dirs: str(bad_lsof) if name == "lsof" else None,
        )
        assert operations.collect_environment_generations(testenv) == []
    assert held_gen.is_dir() and free_gen.is_dir()

    # 3. Working lsof output -> held_gen preserved, free_gen collected.
    good_lsof = fake_bin / "good-lsof"
    good_lsof.write_text(
        f"#!/bin/sh\nprintf 'p%s\\nn%s\\n' \"{os.getpid()}\" "
        f"\"{held_gen.resolve() / 'venv' / 'marker.txt'}\"\n",
        encoding="utf-8",
    )
    good_lsof.chmod(0o755)
    with monkeypatch.context() as mp:
        mp.setattr(
            operations,
            "_resolve_posix_tool",
            lambda name, dirs: str(good_lsof) if name == "lsof" else None,
        )
        assert operations.collect_environment_generations(testenv) == [free_gen]
    assert held_gen.is_dir()
    assert not free_gen.exists()

    # 4. If real host lsof is installed, verify end-to-end live FD detection through it too.
    if operations._resolve_posix_tool("lsof", ("/usr/sbin", "/usr/bin")) is not None:
        with (held_gen / "venv" / "marker.txt").open("rb") as fh:
            assert fh.read(4) == b"2222"
            assert operations.collect_environment_generations(testenv) == []
            assert held_gen.is_dir()
        assert operations.collect_environment_generations(testenv) == [held_gen]
        assert not held_gen.exists()


def test_testenv_gc_venv_interpreter_lease_protects_without_proc(tmp_path, monkeypatch):
    """A Python process launched from ``<gen>/venv`` holds ``<gen>/.lease`` directly,
    protecting the generation even when ``/proc`` and ``lsof`` report nothing (e.g.,
    macOS framework Python re-exec or cross-UID Linux runners)."""
    from pm import operations
    from pm.environments import venv_python

    now = time.time()
    testenv = tmp_path / "test-environment"
    active = _make_gen(testenv, "1" * 32, age_seconds=5 * 86400, now=now)
    leased_gen = _make_real_venv_gen(testenv, "2" * 32, age_seconds=5 * 86400, now=now)
    idle_gen = _make_real_venv_gen(testenv, "3" * 32, age_seconds=5 * 86400, now=now)
    (testenv / "active.json").write_text(
        json.dumps({"generation": active.name, "inputs": "ok"}),
        encoding="utf-8",
    )

    # Blind the secondary OS probe completely so survival relies strictly on `.lease`.
    monkeypatch.setattr(operations, "_probe_live_holders", lambda *a, **kw: (set(), True))

    py = venv_python(leased_gen / "venv")
    child = subprocess.Popen(
        [str(py), "-c", "import sys; print('ready', flush=True); sys.stdin.readline()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None and child.stdout.readline().strip() == "ready"
        removed = operations.collect_environment_generations(testenv)
        assert removed == [idle_gen]
        assert not idle_gen.exists()
        assert leased_gen.is_dir(), "live venv interpreter must pin its generation via .lease"
    finally:
        child.communicate("done\n", timeout=10)
    assert child.returncode == 0

    assert operations.collect_environment_generations(testenv) == [leased_gen]
    assert not leased_gen.exists()
    assert active.is_dir()


@pytest.mark.platforms("posix")
def test_testenv_gc_proc_eacces_fails_closed_for_unleased_and_shared_trees(
    tmp_path, monkeypatch, caplog
):
    """Unreadable ``/proc/<pid>`` entries (``EACCES``) must never silently fail open when a
    generation lacks ``.lease`` coordination or sits in a foreign-UID / shared directory."""
    from pm import operations

    now = time.time()
    testenv = tmp_path / "test-environment"
    active = _make_gen(testenv, "1" * 32, age_seconds=5 * 86400, now=now)
    unleased_gen = _make_gen(testenv, "2" * 32, age_seconds=5 * 86400, now=now, leased=False)
    leased_gen = _make_gen(testenv, "3" * 32, age_seconds=5 * 86400, now=now, leased=True)
    (testenv / "active.json").write_text(
        json.dumps({"generation": active.name, "inputs": "ok"}),
        encoding="utf-8",
    )

    fake_proc = tmp_path / "proc"
    self_pid = str(os.getpid())
    (fake_proc / self_pid / "fd").mkdir(parents=True)
    (fake_proc / self_pid / "maps").write_text("", encoding="utf-8")
    (fake_proc / self_pid / "cmdline").write_bytes(b"python\x00")
    (fake_proc / "self").symlink_to(fake_proc / self_pid)

    foreign_dir = fake_proc / "99999"
    (foreign_dir / "fd").mkdir(parents=True)
    (foreign_dir / "cmdline").write_bytes(b"/usr/bin/holder\x00")

    real_listdir = operations.os.listdir

    def guarded_listdir(path):
        if Path(path) == foreign_dir / "fd":
            raise PermissionError(errno.EACCES, "Permission denied")
        return real_listdir(path)

    monkeypatch.setattr(operations, "_PROC_ROOT", fake_proc)
    monkeypatch.setattr(operations.os, "listdir", guarded_listdir)

    # 1. Shared / foreign-UID tree: even a leased generation fails closed when /proc has EACCES.
    with monkeypatch.context() as mp, caplog.at_level(logging.WARNING, logger="pm.operations"):
        mp.setattr(operations, "_owned_privately_by_current_user", lambda _r, _e: False)
        assert operations.collect_environment_generations(testenv) == []
    assert unleased_gen.is_dir() and leased_gen.is_dir()
    assert any("unreadable process entries" in r.getMessage() for r in caplog.records)

    # 2. Private single-UID tree: leased_gen (whose .lease is unlocked) is provably free of
    #    venv holders and is reclaimed, while unleased_gen still fails closed under EACCES.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="pm.operations"):
        assert operations.collect_environment_generations(testenv) == [leased_gen]
    assert not leased_gen.exists()
    assert unleased_gen.is_dir(), "un-leased generation must fail closed when /proc hits EACCES"
    assert any(unleased_gen.name in r.getMessage() for r in caplog.records)

    # 3. Once the unreadable PID exits (scan is complete), unleased_gen can be reclaimed too.
    shutil.rmtree(foreign_dir)
    assert operations.collect_environment_generations(testenv) == [unleased_gen]
    assert not unleased_gen.exists()
    assert active.is_dir()
