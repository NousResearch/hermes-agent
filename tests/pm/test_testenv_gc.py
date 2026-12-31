"""``hermes pm gc`` reclaims unused pooled and private test-environment generations safely.

Pooled generations are collected only when idle past ``POOL_IDLE_SECONDS``, their
per-identity lock is free, no live checkout selects them, and no running process
holds their shared lease. Per-checkout private/pre-pool generations follow the same
idleness and lease rules against that checkout's own ``active.json``, failing closed
when ``active.json`` is missing, unreadable, or malformed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time

import pytest


def _gc_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, data_root: Path | None = None):
    from pm import _uv, cli as pm_cli, operations

    root = tmp_path if data_root is None else data_root
    store = root / "store"
    store.mkdir(parents=True, exist_ok=True)
    base = store / "python"
    base.touch()
    monkeypatch.setattr(_uv, "_toolchain", lambda **kwargs: (None, base))

    def build_environment(*, source, out, **kwargs):
        python = operations._python(out)
        python.parent.mkdir(parents=True)
        python.touch()
        (out / "pyvenv.cfg").write_text("home = fixture\n", encoding="utf-8")
        return python

    monkeypatch.setattr(operations, "build_environment", build_environment)
    installs = root / "installs"
    pool = installs / "test-environments"
    repo = root / "repo"
    repo.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    monkeypatch.setattr("pm.paths.writable_store_root", lambda: store)
    monkeypatch.setattr("pm.paths.repo_root", lambda: repo)
    monkeypatch.setattr("pm.environments.installs_root", lambda: installs)
    monkeypatch.setattr("pm.environments.install_state_dir", lambda project: installs / Path(project).name)
    monkeypatch.setattr("hermes_cli.runtime_state.collect_generations",
                        lambda project, *, min_age_seconds=86400, leased_generations=None: [])
    monkeypatch.setattr("pm.runtime.collect_runtime_generations", lambda _root: [])
    monkeypatch.setattr(pm_cli, "_gc_store", lambda _store, _facts: (0, 0))
    monkeypatch.setattr(pm_cli, "_facts", lambda: None)
    monkeypatch.setattr("pm.lock.Facts", lambda _path: None)

    def checkout(name: str, lock: str, *, parent: Path | None = None, uv_toml: str | None = None):
        project = (root if parent is None else parent) / name
        project.mkdir(parents=True, exist_ok=True)
        (project / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
        (project / "uv.lock").write_text(lock, encoding="utf-8")
        if uv_toml is not None:
            (project / "uv.toml").write_text(uv_toml, encoding="utf-8")
        state = installs / name
        (state / "inputs").mkdir(parents=True, exist_ok=True)
        (state / "inputs" / ".project-root").write_text(str(project), encoding="utf-8")
        return project, state / "test-environment"

    def ensure(project: Path, env_root: Path, *, via: Path | None = pool):
        return operations.ensure_project_environment(
            "test-environment", project, groups=["test"], root=env_root, pool=via, explicit=True,
        )

    def age(path: Path, seconds: float | None = None) -> None:
        stale = time.time() - (2 * operations.POOL_IDLE_SECONDS if seconds is None else seconds)
        os.utime(path, (stale, stale))

    return pm_cli, operations, installs, pool, checkout, ensure, age


@pytest.mark.platforms("posix")
def test_cmd_gc_reclaims_idle_unselected_pooled_generations_and_reports_count(tmp_path, monkeypatch, capsys):
    pm_cli, operations, installs, _pool, checkout, ensure, age = _gc_fixture(tmp_path, monkeypatch)
    live, live_root = checkout("live", "# lock-live")
    gone, _gone_root = checkout("gone", "# lock-old")
    recent, _recent_root = checkout("recent", "# lock-young")

    selected = ensure(live, live_root).parents[2]
    idle_unselected = ensure(gone, _gone_root).parents[2]
    young_unselected = ensure(recent, _recent_root).parents[2]

    shutil.rmtree(gone)
    shutil.rmtree(recent)
    age(selected / ".last-used")
    age(idle_unselected / ".last-used")

    # Point installs_root through a symlink spelling to prove canonical pool matching preserves live selections.
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    monkeypatch.setattr("pm.environments.installs_root", lambda: alias / "installs")

    assert pm_cli.cmd_gc(None) == 0
    out = capsys.readouterr().out

    assert not idle_unselected.exists(), "idle unselected pooled generation must be reclaimed"
    assert selected.is_dir(), "generation selected by a live checkout must survive even when idle"
    assert young_unselected.is_dir(), "unselected generation younger than POOL_IDLE_SECONDS must survive"
    assert operations.environment_python("test-environment", root=live_root) is not None
    assert not (installs / "gone").exists() and not (installs / "recent").exists()
    assert ("gc: removed 0, kept 0; removed 0 dependency generations, 0 PM runtime generations, "
            "2 install state dir(s) of deleted checkouts, 1 test-environment generations") in out


@pytest.mark.platforms("posix")
def test_cmd_gc_keeps_leased_pooled_generation_until_released(tmp_path, monkeypatch, capsys):
    pm_cli, operations, _installs, _pool, checkout, ensure, age = _gc_fixture(tmp_path, monkeypatch)
    running, running_root = checkout("running", "# lock-held")
    held = ensure(running, running_root).parents[2]
    shutil.rmtree(running)
    age(held / ".last-used")

    lease = operations.hold_generation(held / "venv")
    try:
        assert pm_cli.cmd_gc(None) == 0
        out = capsys.readouterr().out
        assert held.is_dir(), "a pooled generation with an active shared lease must not be removed"
        assert "0 test-environment generations" in out
    finally:
        lease.close()

    assert pm_cli.cmd_gc(None) == 0
    out = capsys.readouterr().out
    assert not held.exists(), "once the shared lease closes, the idle unselected generation is reclaimed"
    assert "1 test-environment generations" in out


@pytest.mark.platforms("posix")
def test_cmd_gc_fails_closed_when_pool_lock_held_or_selection_unreadable(tmp_path, monkeypatch, capsys):
    from pm import filesystem

    pm_cli, _operations, _installs, pool, checkout, ensure, age = _gc_fixture(tmp_path, monkeypatch)
    gone_a, gone_a_root = checkout("gone-a", "# lock-a")
    gone_b, gone_b_root = checkout("gone-b", "# lock-b")
    locked_gen = ensure(gone_a, gone_a_root).parents[2]
    other_gen = ensure(gone_b, gone_b_root).parents[2]
    shutil.rmtree(gone_a)
    age(locked_gen / ".last-used")

    # Per-identity lock held: fail closed and keep the locked generation (other_gen is still selected).
    with (pool / f"{locked_gen.name}.lock").open("a+b") as mutex:
        assert filesystem.lock_fd(mutex.fileno(), wait=False)
        assert pm_cli.cmd_gc(None) == 0
        out = capsys.readouterr().out
        assert locked_gen.is_dir(), "a generation whose per-identity lock is held must survive"
        assert "0 test-environment generations" in out

    # Unreadable / malformed selection record in any live checkout: fail closed for the whole pool.
    shutil.rmtree(gone_b)
    age(other_gen / ".last-used")
    _broken, broken_root = checkout("broken", "# lock-broken")
    broken_root.mkdir(parents=True, exist_ok=True)
    (broken_root / "active.json").write_text("{not valid json", encoding="utf-8")

    assert pm_cli.cmd_gc(None) == 0
    out = capsys.readouterr().out
    assert locked_gen.is_dir() and other_gen.is_dir(), "unreadable selection must keep every generation in the pool"
    assert "0 test-environment generations" in out

    (broken_root / "active.json").unlink()
    assert pm_cli.cmd_gc(None) == 0
    out = capsys.readouterr().out
    assert not locked_gen.exists() and not other_gen.exists()
    assert "2 test-environment generations" in out


def test_cmd_gc_reclaims_private_and_legacy_generations_failing_closed_on_bad_selection(
    tmp_path, monkeypatch, capsys,
):
    pm_cli, operations, _installs, pool, checkout, ensure, age = _gc_fixture(tmp_path, monkeypatch)

    # Checkout using private generations (uv.toml disables pooling on every OS).
    private, private_root = checkout("private", "# lock-private", uv_toml="no-build-isolation = true\n")
    old_gen = ensure(private, private_root).parents[2]
    (private / "uv.toml").write_text("no-build-isolation = false\n", encoding="utf-8")
    cur_gen = ensure(private, private_root).parents[2]
    assert old_gen.parent == private_root and cur_gen.parent == private_root and old_gen != cur_gen
    young_gen = private_root / f"gen-{'b' * 32}"
    (young_gen / "venv").mkdir(parents=True)
    age(old_gen)
    age(cur_gen)

    # Checkout migrated to the shared pool with a leftover idle pre-pool generation in its own root.
    _migrated, migrated_root = checkout("migrated", "# lock-migrated")
    migrated_root.mkdir(parents=True, exist_ok=True)
    (migrated_root / "active.json").write_text(
        json.dumps({"generation": f"gen-{'c' * 32}", "pool": str(pool.resolve())}),
        encoding="utf-8",
    )
    legacy_gen = migrated_root / f"gen-{'d' * 32}"
    (legacy_gen / "venv").mkdir(parents=True)
    age(legacy_gen)

    # Checkout with missing active.json: fail closed and keep its generations.
    _missing, missing_root = checkout("missing", "# lock-missing")
    missing_gen = missing_root / f"gen-{'e' * 32}"
    (missing_gen / "venv").mkdir(parents=True)
    age(missing_gen)

    # Checkout with invalid active.json: fail closed and keep its generations.
    _invalid, invalid_root = checkout("invalid", "# lock-invalid")
    invalid_gen = invalid_root / f"gen-{'f' * 32}"
    (invalid_gen / "venv").mkdir(parents=True)
    (invalid_root / "active.json").write_text(json.dumps({"generation": "not-a-generation"}), encoding="utf-8")
    age(invalid_gen)

    assert pm_cli.cmd_gc(None) == 0
    out = capsys.readouterr().out

    assert not old_gen.exists(), "idle unselected private generation must be reclaimed"
    assert cur_gen.is_dir(), "selected private generation must survive"
    assert young_gen.is_dir(), "young unselected private generation must survive"
    assert private_root.is_dir(), "checkout state folder must not be deleted"
    assert operations.environment_python("test-environment", root=private_root) is not None
    assert not legacy_gen.exists(), "idle pre-pool generation under a pooled checkout must be reclaimed"
    assert migrated_root.is_dir(), "migrated checkout state folder must not be deleted"
    assert missing_gen.is_dir(), "missing active.json must fail closed and keep private generations"
    assert invalid_gen.is_dir(), "invalid active.json must fail closed and keep private generations"
    assert "2 test-environment generations" in out


@pytest.mark.platforms("posix")
def test_cmd_gc_keeps_leased_private_generation_and_respects_install_lock(tmp_path, monkeypatch, capsys):
    from pm import filesystem

    pm_cli, operations, _installs, _pool, checkout, ensure, age = _gc_fixture(tmp_path, monkeypatch)

    p1, p1_root = checkout("p1", "# lock-p1", uv_toml="no-build-isolation = true\n")
    leased_gen = ensure(p1, p1_root).parents[2]
    (p1 / "uv.toml").write_text("no-build-isolation = false\n", encoding="utf-8")
    ensure(p1, p1_root)
    age(leased_gen)

    p2, p2_root = checkout("p2", "# lock-p2", uv_toml="no-build-isolation = true\n")
    locked_gen = ensure(p2, p2_root).parents[2]
    (p2 / "uv.toml").write_text("no-build-isolation = false\n", encoding="utf-8")
    ensure(p2, p2_root)
    age(locked_gen)

    lease = operations.hold_generation(leased_gen / "venv")
    try:
        with (p2_root / ".install.lock").open("a+b") as mutex:
            assert filesystem.lock_fd(mutex.fileno(), wait=False)
            assert pm_cli.cmd_gc(None) == 0
            out = capsys.readouterr().out
            assert leased_gen.is_dir(), "leased private generation must survive"
            assert locked_gen.is_dir(), "private root with held install lock must be skipped"
            assert "0 test-environment generations" in out
    finally:
        lease.close()

    assert pm_cli.cmd_gc(None) == 0
    out = capsys.readouterr().out
    assert not leased_gen.exists() and not locked_gen.exists()
    assert "2 test-environment generations" in out


@pytest.mark.platforms("posix")
def test_cmd_gc_orphan_sweep_releases_selection_before_pool_collection(tmp_path, monkeypatch, capsys):
    data_root = tmp_path / "home"
    outside = tmp_path / "outside"
    pm_cli, _operations, installs, _pool, checkout, ensure, age = _gc_fixture(
        tmp_path, monkeypatch, data_root=data_root,
    )
    ext, ext_root = checkout("ext", "# lock-ext", parent=outside)
    ext_gen = ensure(ext, ext_root).parents[2]
    shutil.rmtree(ext)
    # Outside data_root, _provably_deleted is False; orphan sweep removes the state once past retention.
    age(installs / "ext" / "inputs", seconds=15 * 86400)
    age(ext_gen / ".last-used")

    assert pm_cli.cmd_gc(None) == 0
    out = capsys.readouterr().out

    assert not (installs / "ext").exists(), "orphan checkout state past retention must be removed first"
    assert not ext_gen.exists(), "pooled generation whose orphan state was swept must be reclaimed in the same pass"
    assert "1 install state dir(s) of deleted checkouts, 1 test-environment generations" in out
