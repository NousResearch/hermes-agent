"""Checkouts with equal locked inputs share one test environment; different inputs never do.

The test environment never installs the project, so its content is a function of
the identity ``ensure_project_environment`` hashes. Pooling generations by that
identity must keep both halves: one build for N checkouts of one lockfile, and a
separate tree for a checkout whose lockfile differs.
"""
from __future__ import annotations

import os
import time


def _fixture(tmp_path, monkeypatch):
    from pm import _uv, operations

    base = tmp_path / "store" / "python"
    base.parent.mkdir()
    base.touch()
    monkeypatch.setattr(_uv, "_toolchain", lambda **kwargs: (None, base))
    builds: list = []

    def build_environment(*, source, out, **kwargs):
        python = operations._python(out)
        python.parent.mkdir(parents=True)
        python.touch()
        (out / "pyvenv.cfg").write_text("home = fixture\n", encoding="utf-8")
        builds.append(source)
        return python

    monkeypatch.setattr(operations, "build_environment", build_environment)
    installs = tmp_path / "installs"
    pool = installs / "test-environments"

    def checkout(name: str, lock: str):
        project = tmp_path / name
        project.mkdir()
        (project / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
        (project / "uv.lock").write_text(lock, encoding="utf-8")
        state = installs / name
        (state / "inputs").mkdir(parents=True)
        (state / "inputs" / ".project-root").write_text(str(project), encoding="utf-8")
        return project, state / "test-environment"

    def ensure(project, root):
        return operations.ensure_project_environment("test-environment", project, groups=["test"],
                                                     root=root, pool=pool, explicit=True)
    return operations, pool, builds, checkout, ensure


def test_equal_lockfiles_share_one_build_and_different_lockfiles_never_do(tmp_path, monkeypatch):
    operations, pool, builds, checkout, ensure = _fixture(tmp_path, monkeypatch)
    a, a_root = checkout("a", "lock-1")
    b, b_root = checkout("b", "lock-1")
    c, c_root = checkout("c", "lock-2")

    first, second, other = ensure(a, a_root), ensure(b, b_root), ensure(c, c_root)

    assert first == second, "a second checkout of the same lockfile must reuse the first's environment"
    assert other != first, "a different lockfile must never resolve to another lockfile's environment"
    assert builds == [a, c], "the shared environment is built once per distinct lockfile"
    assert first.is_relative_to(pool) and other.is_relative_to(pool)
    for project, root, python in ((a, a_root, first), (b, b_root, second), (c, c_root, other)):
        assert operations.environment_python("test-environment", root=root) == python
        assert not any(root.glob("gen-*")), "a checkout keeps only its selection, never a tree"
    assert ensure(b, b_root) == first and len(builds) == 2, "a current selection rebuilds nothing"


def test_reclaims_only_idle_generations_no_live_checkout_selects(tmp_path, monkeypatch):
    operations, _pool, _builds, checkout, ensure = _fixture(tmp_path, monkeypatch)
    a, a_root = checkout("a", "lock-1")
    gone, gone_root = checkout("gone", "lock-2")
    kept = ensure(a, a_root).parents[2]
    orphaned = ensure(gone, gone_root).parents[2]
    os.rename(gone, tmp_path / "moved-away")  # inside the data root: provably deleted
    fresh, fresh_root = checkout("fresh", "lock-3")
    legacy = fresh_root / f"gen-{'0' * 32}"
    legacy.mkdir(parents=True)
    stale = time.time() - 2 * operations.POOL_IDLE_SECONDS
    for path in (kept / ".last-used", orphaned / ".last-used", legacy):
        os.utime(path, (stale, stale))

    ensure(fresh, fresh_root)

    assert kept.is_dir(), "a generation a live checkout selects survives however idle"
    assert not orphaned.exists(), "an idle generation only a deleted checkout selected is reclaimed"
    assert not legacy.exists(), "a checkout's own pre-pool generation is reclaimed once idle"
    assert operations.environment_python("test-environment", root=a_root) is not None
