"""Checkouts with equal locked inputs share one test environment; different inputs never do.

The test environment never installs the project, so its content is a function of
the identity ``ensure_project_environment`` hashes. Pooling generations by that
identity must keep both halves: one build for N checkouts of one lockfile, and a
separate tree for a checkout whose lockfile differs (or names the checkout's own
files). Reclaim must never delete a generation that is selected, reused or running.
"""
from __future__ import annotations

import os
import time

import pytest

from pm.package import InstallError


def _fixture(tmp_path, monkeypatch):
    from pm import _uv, operations

    base = tmp_path / "store" / "python"
    base.parent.mkdir()
    base.touch()
    monkeypatch.setattr(_uv, "_toolchain", lambda **kwargs: (None, base))
    builds: list = []
    during_build: list = []

    def build_environment(*, source, out, **kwargs):
        python = operations._python(out)
        python.parent.mkdir(parents=True)
        python.touch()
        (out / "pyvenv.cfg").write_text("home = fixture\n", encoding="utf-8")
        builds.append((source / "uv.lock").read_text(encoding="utf-8-sig"))
        while during_build:
            during_build.pop()()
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

    def ensure(project, root, *, via=pool):
        return operations.ensure_project_environment("test-environment", project, groups=["test"],
                                                     root=root, pool=via, explicit=True)
    return operations, pool, builds, during_build, checkout, ensure


def test_equal_lockfiles_share_one_build_and_different_lockfiles_never_do(tmp_path, monkeypatch):
    operations, pool, builds, during_build, checkout, ensure = _fixture(tmp_path, monkeypatch)
    a, a_root = checkout("a", "# lock-1")
    b, b_root = checkout("b", "# lock-1")
    c, c_root = checkout("c", "# lock-2")

    first, second, other = ensure(a, a_root), ensure(b, b_root), ensure(c, c_root)

    assert first == second, "a second checkout of the same lockfile must reuse the first's environment"
    assert other != first, "a different lockfile must never resolve to another lockfile's environment"
    assert builds == ["# lock-1", "# lock-2"], "the shared environment is built once per distinct lockfile"
    assert first.is_relative_to(pool) and other.is_relative_to(pool)
    for project, root, python in ((a, a_root, first), (b, b_root, second), (c, c_root, other)):
        assert operations.environment_python("test-environment", root=root) == python
        assert not any(root.glob("gen-*")), "a checkout keeps only its selection, never a tree"
    assert ensure(b, b_root) == first and len(builds) == 2, "a current selection rebuilds nothing"

    # A lock switched while the build ran: the build syncs the bytes the identity hashed, never the new ones.
    racing, racing_root = checkout("racing", "# lock-3")
    during_build.append(lambda: (racing / "uv.lock").write_text("# lock-4", encoding="utf-8"))
    ensure(racing, racing_root)
    assert builds[-1] == "# lock-3", "a pooled build must install the lock its identity names"

    # Pooling only where isolation is provable; every other input keeps main's private environment.
    wheels = '[[package]]\nname = "w"\nsource = { registry = "wheels" }\n'
    ineligible = {
        "checkout-relative member": (dict(lock='[[package]]\nname = "m"\nsource = { editable = "packages/m" }\n'), {}),
        "relative wheel registry": (dict(lock=wheels, manifest='[tool.uv]\nfind-links = ["wheels"]\n'), {}),
        "wheels beside pyproject": (dict(lock='[[package]]\nname = "s"\nsource = { registry = "." }\n'), {}),
        "find-links from the environment": ({}, dict(env={"UV_FIND_LINKS": "."})),
        "custom root of the same name": ({}, dict(root=lambda r: r.parent / "nested" / "test-environment")),
        "uv.toml beside pyproject": (dict(uv_toml="no-build-isolation = true\n"), {}),
    }
    for label, (files, how) in ineligible.items():
        project, root = checkout(label.replace(" ", "-"), files.get("lock", "# lock-5"))
        if "manifest" in files:
            (project / "pyproject.toml").write_text(files["manifest"], encoding="utf-8")
        if "uv_toml" in files:
            (project / "uv.toml").write_text(files["uv_toml"], encoding="utf-8")
        root = how.get("root", lambda r: r)(root)
        captured = operations._project_inputs(project)
        with monkeypatch.context() as patched:
            for var, value in how.get("env", {}).items():
                patched.setenv(var, value)
            assert not operations._poolable(project, captured, root, "test-environment", pool.resolve()), label
            private = ensure(project, root)
            assert private.is_relative_to(root), f"{label}: must build a private environment"
        if "uv_toml" in files:  # a private build reads uv.toml, so editing it selects a new generation
            (project / "uv.toml").write_text("no-build-isolation = false\n", encoding="utf-8")
            assert ensure(project, root) != private, "a uv.toml edit must not reuse the old environment"
    assert operations._poolable(tmp_path / "a", operations._project_inputs(a), a_root, "test-environment",
                                pool.resolve()), "a registry-only lock in the standard layout pools"

    # A private build reads the live checkout, so a lock switched meanwhile is refused, never recorded.
    switched, switched_root = checkout("switched", '[[package]]\nname = "m"\nsource = { path = "m" }\n')
    during_build.append(lambda: (switched / "uv.lock").write_text("# lock-6", encoding="utf-8"))
    with pytest.raises(InstallError, match="changed its lock"):
        ensure(switched, switched_root)
    assert operations.environment_python("test-environment", root=switched_root) is None

    # Lookup and reuse apply one validity test: an unpublished tree is never used, and is rebuilt.
    (first.parents[2] / ".complete").unlink()
    assert operations.environment_python("test-environment", root=a_root) is None
    assert ensure(a, a_root) == first and builds[-1] == "# lock-1"


@pytest.mark.platforms("posix")  # Windows refuses to rename a running interpreter's tree instead
def test_reclaims_only_idle_generations_no_live_checkout_selects_reuses_or_runs(tmp_path, monkeypatch):
    operations, pool, _builds, _during, checkout, ensure = _fixture(tmp_path, monkeypatch)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    a, a_root = checkout("a", "# lock-1")
    gone, gone_root = checkout("gone", "# lock-2")
    running, running_root = checkout("running", "# lock-3")
    reused, reused_root = checkout("reused", "# lock-4")
    late, late_root = checkout("late", "# lock-4")
    rerun, rerun_root = checkout("rerun", "# lock-3")
    # Selected through a symlinked spelling of the same data root.
    kept = ensure(alias / "a", alias / "installs" / "a" / "test-environment",
                  via=alias / "installs" / "test-environments").parents[2]
    orphaned = ensure(gone, gone_root).parents[2]
    held = ensure(running, running_root).parents[2]
    contended = ensure(reused, reused_root).parents[2]
    for project in (gone, running, reused):  # inside the data root: provably deleted
        os.rename(project, tmp_path / f"{project.name}-away")
    lease = operations.hold_generation(held / "venv")
    legacy = a_root / f"gen-{'0' * 32}"
    (legacy / "venv").mkdir(parents=True)
    stale = time.time() - 2 * operations.POOL_IDLE_SECONDS
    for path in (kept / ".last-used", orphaned / ".last-used", held / ".last-used", contended / ".last-used", legacy):
        os.utime(path, (stale, stale))

    # Another checkout reuses ``contended`` after the collector judged it idle, just before it locks it.
    from pm import filesystem
    lock_fd, pending = filesystem.lock_fd, [True]

    def reuse_first(fd, *, wait, **kwargs):
        if not wait and pending and os.fstat(fd).st_ino == (pool / f"{contended.name}.lock").stat().st_ino:
            pending.clear()
            ensure(late, late_root)
        return lock_fd(fd, wait=wait, **kwargs)

    monkeypatch.setattr(filesystem, "lock_fd", reuse_first)
    ensure(a, a_root)  # an unchanged sync collects too

    assert not pending, "the collector must have contended for the reused generation"
    assert kept.is_dir(), "a generation a live checkout selects survives however idle, whatever its path spelling"
    assert contended.is_dir(), "a generation reused while the collector waited for its lock survives"
    assert held.is_dir(), "a generation a running test process leases survives"
    # Repair is destructive too: an unpublished tree a running process leases is refused, never replaced.
    (held / ".complete").unlink()
    with pytest.raises(InstallError, match="running test process"):
        ensure(rerun, rerun_root)
    assert (held / "venv" / "pyvenv.cfg").is_file(), "repair must never delete a leased generation"
    assert not orphaned.exists(), "an idle generation only a deleted checkout selected is reclaimed"
    assert not legacy.exists(), "a checkout's own pre-pool generation is reclaimed once idle"
    for root in (a_root, late_root):
        assert operations.environment_python("test-environment", root=root) is not None
    lease.close()
    ensure(a, a_root)
    assert not held.exists(), "once the run ends, the unselected idle generation is reclaimed"
