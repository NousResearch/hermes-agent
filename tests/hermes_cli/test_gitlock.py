"""Tests for hermes_cli.gitlock — stale git lock recovery + ancestry probe.

These cover the two failure modes that produced the false "update available"
notification and the hard ``update --check`` failure after a crashed fetch on
a shallow clone:

1. A stale ``.git/shallow.lock`` makes every later ``git fetch`` fail with
   "File exists" unless cleared.
2. On a shallow clone the update check compares tip SHAs, so local
   cherry-picks on top of the remote tip look like "update available" even
   though HEAD already contains the remote tip.

The module's safety rules are also pinned: a *young* lock or a *running git
process* must never be cleared.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from hermes_cli.gitlock import (
    LOCK_NAMES,
    STALE_LOCK_MIN_AGE_SECONDS,
    _git_proc_running as _REAL_GIT_GUARD,
    clear_stale_git_locks,
)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A real, tiny git repo with two commits (no network)."""
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    (root / "a.txt").write_text("one\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=root, check=True)
    # No detached `maintenance run --auto` / `gc --auto` (git >= 2.55 spawns several per commit): one
    # still working in the checkout is a live git to the lock reclaim and races copytree. Flag, not config.
    quiet = ["git", "-c", "maintenance.auto=false", "-c", "gc.auto=0", "commit", "-q", "-m"]
    subprocess.run([*quiet, "first"], cwd=root, check=True)
    (root / "b.txt").write_text("two\n", encoding="utf-8")
    subprocess.run(["git", "add", "b.txt"], cwd=root, check=True)
    subprocess.run([*quiet, "second"], cwd=root, check=True)
    return root


def _touch(path: Path, age_seconds: float) -> None:
    """Create (or truncate) a file and backdate its mtime."""
    path.touch()
    old = time.time() - age_seconds
    os.utime(path, (old, old))


@pytest.mark.platforms("macos")
def test_parent_batch_probe_does_not_deadlock_when_both_pipes_fill(repo: Path, tmp_path: Path) -> None:
    """A large candidate batch and an early large commit must never fill both stdio pipes."""
    from hermes_cli import gitlock

    message = tmp_path / "message.txt"
    message.write_bytes(b"large commit body\n" + b"x" * (256 * 1024))
    subprocess.run(
        ["git", "-c", "maintenance.auto=false", "-c", "gc.auto=0", "commit", "--amend", "-q",
         "-F", str(message)], cwd=repo, check=True,
    )
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True,
                            text=True, encoding="utf-8").stdout.strip()

    assert gitlock._batch_missing_parents(repo, [commit] * 401) == set()


@pytest.fixture
def no_git_running(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the process guard: pretend no git process is running.

    The removal tests exercise the sweep itself, not the guard.  Without
    this pin they are flaky on CI: the parallel per-file test runner is
    almost always running a real ``git`` subprocess somewhere, the
    ``pgrep -x git`` probe hits, and the sweep (correctly) refuses to
    remove anything — failing the assertion for reasons unrelated to the
    code under test.  The guard's own behavior is pinned separately in
    :func:`test_clear_skips_sweep_while_git_running`.
    """
    from hermes_cli import gitlock

    monkeypatch.setattr(gitlock, "_git_proc_running", lambda: False)


def test_clear_removes_stale_shallow_lock(repo: Path, no_git_running: None) -> None:
    _touch(repo / ".git" / "shallow.lock", STALE_LOCK_MIN_AGE_SECONDS + 60)
    removed = clear_stale_git_locks(repo)
    assert str(repo / ".git" / "shallow.lock") in removed
    assert not (repo / ".git" / "shallow.lock").exists()


def test_clear_removes_all_stale_lock_kinds(repo: Path, no_git_running: None) -> None:
    for name in LOCK_NAMES:
        _touch(repo / ".git" / name, STALE_LOCK_MIN_AGE_SECONDS + 60)
    removed = clear_stale_git_locks(repo)
    assert len(removed) == len(LOCK_NAMES)
    for name in LOCK_NAMES:
        assert not (repo / ".git" / name).exists()


def test_graph_refresh_clears_object_store_debris_and_leaves_the_index_lock(
        repo: Path, no_git_running: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A killed graph/midx writer's lock fails every later write of that file (git: "File exists"). The
    refresh also runs in whatever repo ``hermes -w`` started in, where index.lock is the user's git's.

    An old lock is no proof its writer is dead (a stopped writer's lock ages too): while a git of any
    form runs (git-core's dashed executables included), or when no process list can be read, every
    lock stays, and a write that could not run leaves no freshness stamp."""
    import sys

    from hermes_cli import gitlock
    from hermes_cli.git_commit_graph import _FRESH_STAMP, refresh_commit_graph

    git_dir = repo / ".git"
    debris = [git_dir / "objects" / rel for rel in (
        "info/commit-graph.lock", "info/commit-graphs/commit-graph-chain.lock", "info/commit-graphs/tmp_graph_x1",
        "pack/multi-pack-index.lock", "pack/multi-pack-index.d/multi-pack-index-chain.lock")]
    for path in (*debris, git_dir / "index.lock"):
        path.parent.mkdir(parents=True, exist_ok=True)
        _touch(path, STALE_LOCK_MIN_AGE_SECONDS + 60)
    refresh_commit_graph(str(repo), git_dir)
    assert [path for path in debris if path.exists()] == []
    assert (git_dir / "index.lock").exists()
    subprocess.run(["git", "commit-graph", "verify"], cwd=repo, check=True)
    # The install checkout's own sweep (every update) still takes it.
    assert clear_stale_git_locks(repo) == [str(git_dir / "index.lock")]

    monkeypatch.setattr(gitlock, "_git_proc_running", _REAL_GIT_GUARD)
    lock = git_dir / "objects" / "info" / "commit-graphs" / "commit-graph-chain.lock"
    exec_path = Path(subprocess.run(["git", "--exec-path"], capture_output=True, text=True, check=True).stdout.strip())
    dashed = next(exec_path.glob("git-cat-file*"), None)
    if dashed is None:
        pytest.skip("this git ships no dashed executables")
    blind = tmp_path / "bin"  # git and nice only: no pgrep
    blind.mkdir()
    for tool in ("git", "nice"):
        (blind / tool).symlink_to(shutil.which(tool))
    for case in ("dashed git running", "no process list"):
        # A commit the graph lacks, so the write needs its lock (with nothing new it touches nothing).
        subprocess.run(["git", "-c", "maintenance.auto=false", "-c", "gc.auto=0", "commit", "-q", "--allow-empty",
                        "-m", case], cwd=repo, check=True)
        _touch(lock, STALE_LOCK_MIN_AGE_SECONDS + 60)
        (git_dir / _FRESH_STAMP).unlink(missing_ok=True)
        if case == "dashed git running":
            with subprocess.Popen([str(dashed), "--batch"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as live:
                refresh_commit_graph(str(repo), git_dir)
                live.communicate()
        else:
            monkeypatch.setitem(sys.modules, "psutil", None)
            monkeypatch.setenv("PATH", str(blind))
            refresh_commit_graph(str(repo), git_dir)
        assert lock.exists(), case
        assert not (git_dir / _FRESH_STAMP).exists(), case


def test_clear_skips_sweep_while_git_running(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A running git process must block the sweep even for stale locks."""
    from hermes_cli import gitlock

    monkeypatch.setattr(gitlock, "_git_proc_running", lambda: True)
    _touch(repo / ".git" / "shallow.lock", STALE_LOCK_MIN_AGE_SECONDS + 60)
    removed = clear_stale_git_locks(repo)
    assert removed == []
    assert (repo / ".git" / "shallow.lock").exists()


def test_clear_keeps_young_lock(repo: Path, no_git_running: None) -> None:
    _touch(repo / ".git" / "shallow.lock", 1)  # 1 second old — presumably live
    removed = clear_stale_git_locks(repo)
    assert removed == []
    assert (repo / ".git" / "shallow.lock").exists()


def test_clear_noop_on_non_repo(tmp_path: Path) -> None:
    bare = tmp_path / "not-a-repo"
    bare.mkdir()
    assert clear_stale_git_locks(bare) == []


def test_clear_noop_with_no_locks(repo: Path) -> None:
    assert clear_stale_git_locks(repo) == []


# ---- Partial-clone pack-objects fetch crash (#124272) ----
#
# On a partial clone git 2.53+ crashes fetches: index-pack's repack_local_links feeds
# pack-objects --exclude-promisor-objects-best-effort the objects outside promisor packs, and
# pack-objects BUG()s (SIGABRT) on the missing objects they lead to. Unmarked packs keep the
# crash coming, so the recovery marks them and retries once. These pin the recognizer against
# look-alike failures and the retry contract: retry exactly once, only on this crash, args untouched.

from subprocess import CompletedProcess

from hermes_cli.gitlock import (
    fetch_with_partial_clone_recovery,
    is_partial_clone_pack_objects_crash,
)

_CRASH_STDERR = (
    "remote: Enumerating objects: 12, done.\n"
    "BUG: builtin/pack-objects.c:4842: should_include_obj should only be called on existing objects\n"
    "error: pack-objects died of signal 6\n"
    "fatal: could not finish pack-objects to repack local links\n"
    "fatal: index-pack failed\n"
)

# Git for Windows 2.54 field evidence (#124293): no signal line — the BUG()
# assertion is followed directly by the repack fatal and index-pack failure.
_CRASH_STDERR_WINDOWS = (
    "remote: Enumerating objects: 12, done.\n"
    "BUG: builtin/pack-objects.c:4967: should_include_obj should only be called on existing objects\n"
    "fatal: could not finish pack-objects to repack local links\n"
    "fatal: index-pack failed\n"
)

# git 2.55 builds report the aborted helper as "fetch-pack: invalid index-pack output" and no
# longer print "index-pack failed" (#125138).
_CRASH_STDERR_GIT_255 = (
    "BUG: builtin/pack-objects.c:5004: should_include_obj should only be called on existing objects\n"
    "fatal: fetch-pack: invalid index-pack output\n"
)


def test_crash_recognizer_rejects_unrelated_failures():
    assert not is_partial_clone_pack_objects_crash(
        "fatal: Authentication failed for 'https://github.com/example.git'")
    assert not is_partial_clone_pack_objects_crash(
        "error: pack-objects died of signal 6")  # one marker alone is not the crash
    assert not is_partial_clone_pack_objects_crash(
        "BUG: builtin/pack-objects.c:4842: should_include_obj should only be called on existing objects\n"
        "fatal: index-pack failed\n")  # fingerprint without a terminator line: not this crash
    assert not is_partial_clone_pack_objects_crash(
        "fatal: fetch-pack: invalid index-pack output\n")  # 2.55 wrapper alone is not the crash
    assert not is_partial_clone_pack_objects_crash("")
    assert not is_partial_clone_pack_objects_crash(None)


@pytest.mark.parametrize(
    "crash_stderr",
    [_CRASH_STDERR, _CRASH_STDERR_WINDOWS, _CRASH_STDERR_GIT_255],
    ids=["posix", "windows", "git-255"],
)
def test_recovery_marks_unmarked_packs_and_retries_the_same_fetch(crash_stderr, tmp_path):
    pack_dir = tmp_path / ".git" / "objects" / "pack"
    pack_dir.mkdir(parents=True)
    (pack_dir / "pack-local.pack").write_bytes(b"")
    (pack_dir / "pack-fetched.pack").write_bytes(b"")
    (pack_dir / "pack-fetched.promisor").write_bytes(b"")
    calls = []

    def runner(git_cmd, args):
        calls.append((list(git_cmd), list(args)))
        if len(calls) == 1:
            return CompletedProcess(git_cmd + args, 1, stdout="", stderr=crash_stderr)
        return CompletedProcess(git_cmd + args, 0, stdout="", stderr="")

    result = fetch_with_partial_clone_recovery(runner, ["git"], ["fetch", "origin", "main"], tmp_path)

    assert calls == [(["git"], ["fetch", "origin", "main"])] * 2
    assert (pack_dir / "pack-local.promisor").exists()
    assert result.returncode == 0


# ---- partial-clone pack growth (#129712, #127711) ----
#
# Every on-demand fetch from a promisor remote writes its own pack, and a commit-graph write over
# commits the graph has not seen lazy-fetches their trees, one pack each. The fold rides
# `git gc --auto` (git's own gc.autoPackLimit decides when it is worth it). Real git against a
# local blobless clone: these pin how the pieces interact, not their command lines.

from hermes_cli.gitlock import settle_partial_clone_maintenance, disable_tree0_auto_maintenance

_GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def _run_git(*args: str, cwd: Path, env: dict = _GIT_ENV) -> str:
    return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=cwd, env=env,
                          check=True, capture_output=True, text=True).stdout.strip()


def _packs(repo: Path) -> list:
    return list((repo / ".git" / "objects" / "pack").glob("pack-*.pack"))


def _blobless_clone(tmp_path: Path, commits: int) -> tuple[Path, Path, Path]:
    """(seed, upstream.git, clone): a blobless clone of an upstream with ``commits`` commits."""
    seed, up, clone = tmp_path / "seed", tmp_path / "up.git", tmp_path / "clone"
    _run_git("init", "-q", "-b", "main", str(seed), cwd=tmp_path)
    for i in range(commits):
        (seed / f"d{i % 3}").mkdir(exist_ok=True)
        (seed / f"d{i % 3}" / "f.txt").write_text(f"v{i}\n", encoding="utf-8")
        _run_git("add", "-A", cwd=seed)
        _run_git("commit", "-qm", f"c{i}", cwd=seed)
    _run_git("clone", "-q", "--bare", str(seed), str(up), cwd=tmp_path)
    _run_git("config", "uploadpack.allowFilter", "true", cwd=up)
    _run_git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=up)
    _run_git("clone", "-q", "--filter=tree:0", "--no-checkout", up.as_uri(), str(clone), cwd=tmp_path)
    return seed, up, clone


@pytest.fixture
def partial_clone(tmp_path: Path) -> Path:
    """Blobless clone that has lazy-fetched one pack per object it was asked for."""
    _seed, _up, clone = _blobless_clone(tmp_path, 3)
    _run_git("config", "gc.autoPackLimit", "2", cwd=clone)  # the wild default (50) cannot be crossed here
    # Else each lazy fetch's detached auto-maintenance races the test and folds the packs itself.
    _run_git("config", "maintenance.auto", "false", cwd=clone)
    for name in ("d0/f.txt", "d1/f.txt", "d2/f.txt"):
        _run_git("cat-file", "-p", _run_git("rev-parse", f"HEAD:{name}", cwd=clone), cwd=clone)
    return clone


def test_gits_own_gc_does_not_lazy_fetch_the_trees_of_commits_a_bloom_graph_has_not_seen(tmp_path: Path) -> None:
    """A gc that folds the packs, left to write a commit-graph, adds one pack per unseen commit."""
    seed, up, clone = _blobless_clone(tmp_path, 12)
    full = tmp_path / "full"
    _run_git("clone", "-q", up.as_uri(), str(full), cwd=tmp_path)
    _run_git("commit-graph", "write", "--reachable", "--changed-paths", cwd=full)
    graph = clone / ".git" / "objects" / "info"
    for entry in (full / ".git" / "objects" / "info").glob("commit-graph*"):
        (shutil.copytree if entry.is_dir() else shutil.copy)(entry, graph / entry.name)
    for i in range(10):
        (seed / "new.txt").write_text(f"n{i}\n", encoding="utf-8")
        _run_git("add", "-A", cwd=seed)
        _run_git("commit", "-qm", f"n{i}", cwd=seed)
    _run_git("push", "-q", str(up), "main", cwd=seed)
    _run_git("-c", "maintenance.auto=false", "fetch", "-q", "origin", cwd=clone)
    _run_git("-c", "maintenance.auto=false", "log", "-p", cwd=clone)
    _run_git("config", "gc.autoPackLimit", "3", cwd=clone)
    assert len(_packs(clone)) > 3

    settle_partial_clone_maintenance(clone)
    _run_git("-c", "gc.autoDetach=false", "gc", "--auto", cwd=clone)

    assert len(_packs(clone)) == 1


def test_maintenance_keys_leave_gits_own_fold_running(tmp_path: Path) -> None:
    """Between updates, git's post-lazy-fetch auto maintenance is what folds packs (git <= 2.53).

    The keys stop the commit-graph write without switching that fold off: ``maintenance.auto=false``
    let the packs pile up until the next ``hermes update``. Compared against a stock-config clone
    because newer git (2.55) does not fold lazy-fetch packs on its own at all.
    """
    def lazy_packs(name: str, keys: bool) -> int:
        (tmp_path / name).mkdir()
        _seed, _up, clone = _blobless_clone(tmp_path / name, 3)
        for key, value in (("gc.autoPackLimit", "2"), ("gc.autoDetach", "false"), ("maintenance.autoDetach", "false")):
            _run_git("config", key, value, cwd=clone)  # git's own auto gc, in the foreground
        if keys:
            # what the first cut persisted: all three keys together, none of the new one
            for key in ("maintenance.auto", "gc.writeCommitGraph", "fetch.writeCommitGraph"):
                _run_git("config", key, "false", cwd=clone)
            disable_tree0_auto_maintenance(clone)
        for path in ("d0/f.txt", "d1/f.txt", "d2/f.txt"):
            _run_git("cat-file", "-p", _run_git("rev-parse", f"HEAD:{path}", cwd=clone), cwd=clone)
        return len(_packs(clone))

    assert lazy_packs("keys", keys=True) <= lazy_packs("stock", keys=False)


def test_an_operators_own_maintenance_auto_false_is_never_erased(repo: Path) -> None:
    _run_git("config", "maintenance.auto", "false", cwd=repo)

    disable_tree0_auto_maintenance(repo)
    disable_tree0_auto_maintenance(repo)

    assert _run_git("config", "--local", "--get", "maintenance.auto", cwd=repo) == "false"


def test_a_checkout_the_first_cut_configured_folds_again(partial_clone: Path) -> None:
    """73c17151f61 persisted ``gc.auto=0`` (beside ``maintenance.auto=false`` and
    ``fetch.writeCommitGraph=false``); left in place, ``gc --auto`` is a no-op and no fold ever runs."""
    for key, value in (("gc.auto", "0"), ("fetch.writeCommitGraph", "false")):
        _run_git("config", key, value, cwd=partial_clone)
    assert len(_packs(partial_clone)) > 2

    settle_partial_clone_maintenance(partial_clone)
    _run_git("-c", "gc.autoDetach=false", "gc", "--auto", cwd=partial_clone)

    assert len(_packs(partial_clone)) == 1
    left = subprocess.run(["git", "config", "--local", "--get-regexp", r"^(maintenance\.auto|gc\.auto)$"],
                          cwd=partial_clone, capture_output=True, text=True, check=False).stdout
    assert left == ""


def test_non_partial_checkout_is_left_alone(repo: Path) -> None:
    settle_partial_clone_maintenance(repo)
    keys = subprocess.run(["git", "config", "--local", "--get-regexp", "maintenance|writecommitgraph"], cwd=repo,
                          capture_output=True, text=True, check=False).stdout
    assert keys == "", "a full clone keeps git's stock maintenance"


# ---- a killed git's index.lock (#132089) ----


def _status_blocked_on_a_fifo(repo: Path, *argv: str) -> subprocess.Popen:
    """A real ``git status`` that takes ``.git/index.lock`` and then blocks: its untracked scan
    opens a FIFO ``.gitignore`` nobody writes."""
    (repo / "junk").mkdir()
    os.mkfifo(repo / "junk" / ".gitignore")
    (repo / "junk" / "x").touch()
    (repo / "a.txt").touch()  # stat-dirty: status refreshes (and so locks) the index
    proc = subprocess.Popen(["git", *argv, "status", "--porcelain"], cwd=repo,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 20
    try:
        while not (repo / ".git" / "index.lock").exists():
            assert proc.poll() is None and time.monotonic() < deadline, "git status never took index.lock"
            time.sleep(0.05)
    except BaseException:
        proc.kill()  # never leave the blocked git behind a failed setup
        proc.wait()
        raise
    return proc


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="ownership proof via /proc (Linux)")
def test_a_killed_gits_index_lock_goes_at_once_and_a_live_ones_stays(repo: Path) -> None:
    """The next update must not die on the lock a killed one left (the age floor kept it for 10
    minutes), and must never take the lock of a git that is still running."""
    from hermes_cli import update_receipt
    from hermes_cli.gitlock import release_dead_index_lock

    lock = repo / ".git" / "index.lock"
    _killed_update_receipt()
    proc = _status_blocked_on_a_fifo(repo)
    try:
        assert release_dead_index_lock(repo) is False
        assert lock.exists()
    finally:
        proc.kill()
        proc.wait()

    assert lock.exists(), "premise: a SIGKILLed status strands index.lock"
    assert update_receipt.read_latest_receipt()["outcome"] == "running"
    assert release_dead_index_lock(repo) is True
    assert not lock.exists()


def test_a_fresh_lock_with_no_killed_update_behind_it_is_kept(repo: Path) -> None:
    """No process holding a lock it just created proves nothing (the git may not have opened it
    yet): without a killed update run behind it, the update refuses on it and the lock stays."""
    from hermes_cli.gitlock import release_dead_index_lock

    lock = repo / ".git" / "index.lock"
    lock.write_text("", encoding="utf-8")
    assert release_dead_index_lock(repo) is False
    assert lock.exists()


def _killed_update_receipt() -> None:
    """A real running receipt whose owner is a pid that already exited (the killed update)."""
    import json

    from hermes_cli import update_receipt

    dead = subprocess.Popen(["true"])
    dead.wait()
    update_receipt.begin_update_receipt()
    current = update_receipt._current.get()
    current.data.update(pid=dead.pid, pid_create_time=None, writer_pid=dead.pid, writer_create_time=None)
    # A killed run started well before its git took the lock. Same-instant would be a coin flip: the
    # lock's mtime comes from the kernel's coarse clock, up to a tick BEHIND this precise started_at.
    started = datetime.fromisoformat(current.data["started_at"]) - timedelta(seconds=5)
    current.data["started_at"] = started.isoformat()
    payload = (json.dumps(current.data) + "\n").encode("utf-8")
    for stale in update_receipt._receipt_dir().glob(f"update_*_{current.data['update_id']}.json"):
        stale.unlink()  # the run's own archive, as its dead process last wrote it
    update_receipt._run_file(update_receipt._receipt_dir(), current.data).write_bytes(payload)
    update_receipt._write_latest(payload)
    update_receipt._current.set(None)


def _git_in_the_editor(repo: Path, tmp_path: Path, argv: list[str]) -> subprocess.Popen:
    """A real ``git commit`` form holding ``index.lock`` while its editor waits: the lock fd is CLOSED."""
    import sys

    editor = tmp_path / "editor.py"
    editor.write_text("import sys, time\nfrom pathlib import Path\n"
                      "Path(sys.argv[1] + '.ready').write_text('')\n"
                      "while not Path(sys.argv[1] + '.go').exists(): time.sleep(0.02)\n"
                      "Path(sys.argv[1]).write_text('fixture\\n')\n", encoding="utf-8")
    (repo / "a.txt").write_text("changed\n", encoding="utf-8")
    proc = subprocess.Popen(argv, cwd=repo, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env={**os.environ, "GIT_EDITOR": f"{sys.executable} {editor}"})
    msg = repo / ".git" / "COMMIT_EDITMSG"
    deadline = time.monotonic() + 20
    while not Path(f"{msg}.ready").exists():
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            proc.wait()
            raise AssertionError(f"{argv} never reached its editor")
        time.sleep(0.02)
    return proc


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="ownership proof via /proc (Linux)")
@pytest.mark.parametrize("form", ["dashed git-commit in the editor", "a reader git in the checkout"])
def test_a_killed_updates_lock_stays_while_any_git_works_in_the_checkout(repo: Path, tmp_path: Path, form) -> None:
    """Review P1: the killed-update receipt plus a younger lock let the reclaim delete the lock of a
    live ``/usr/lib/git-core/git-commit -a`` waiting in its editor (fd closed, and not ``comm == git``):
    the user's commit then died "unable to write new index file". No git of any form may be working in
    the checkout when the start-of-update reclaim takes the lock."""
    from hermes_cli.gitlock import release_dead_index_lock

    lock = repo / ".git" / "index.lock"
    _killed_update_receipt()
    if form.startswith("dashed"):
        exec_path = subprocess.run(["git", "--exec-path"], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
        dashed = Path(exec_path) / "git-commit"
        if not dashed.exists():
            pytest.skip("this git ships no dashed git-commit")
        proc = _git_in_the_editor(repo, tmp_path, [str(dashed), "-a"])
        assert lock.exists(), "premise: git commit holds index.lock in its editor"
    else:
        lock.write_bytes(b"")
        proc = subprocess.Popen(["git", "cat-file", "--batch"], cwd=repo, stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert release_dead_index_lock(repo) is False
        assert lock.exists(), f"{form}: the reclaim deleted a lock a live git may own"
    finally:
        Path(f"{repo / '.git' / 'COMMIT_EDITMSG'}.go").write_text("", encoding="utf-8")
        if form.startswith("dashed"):
            assert proc.wait(timeout=20) == 0, "the user's commit failed"
        else:
            proc.kill()
            proc.wait()
    if not form.startswith("dashed"):
        released = release_dead_index_lock(repo)
        why = None
        if not released:  # name which leg kept it: owner proof, an unreadable process, or a holder
            from hermes_cli import _early_recovery as er
            from hermes_cli.gitlock import _killed_update_owns
            why = {"lock_exists": lock.exists(), "killed_update_owns": _killed_update_owns(lock),
                   "held_open": er._held_open(lock, repo, any_git=True)}
        assert released is True, f"once the checkout's git is gone the killed update's lock goes: {why}"


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="ownership proof via /proc (Linux)")
def test_a_git_elsewhere_exiting_mid_scan_is_gone_not_a_hidden_holder(repo: Path, tmp_path: Path, monkeypatch) -> None:
    """A git in ANOTHER repository that exits between the scan reading its argv and its cwd/environ
    (unreadable once it has released its memory) is gone: it holds nothing and takes no lock. Read
    as a hidden git that may work here, any busy machine's git churn postponed the launch repair
    ("a running git holds the index after an interrupted `hermes update`")."""
    from hermes_cli import _early_recovery as er
    from tests.waiting import wait_until

    other = tmp_path / "other"
    # git >= 2.55 detaches `git maintenance run --auto` after the fixture's commits; it can delete
    # .git/objects/maintenance.lock mid-copy (shutil.Error). Copy only what the scan needs.
    shutil.copytree(repo, other, ignore=shutil.ignore_patterns("*.lock"))
    lock = repo / ".git" / "index.lock"
    lock.write_bytes(b"")  # a killed git's: nothing holds it
    marker = "hermes.test=exits-mid-scan"
    proc = _git_in_the_editor(other, tmp_path, ["git", "-c", marker, "commit", "-a"])
    real = er._counts_as_holder

    def exits_after_its_argv_was_read(args: list[str], any_git: bool) -> bool:
        if marker in args and proc.returncode is None:
            Path(f"{other / '.git' / 'COMMIT_EDITMSG'}.go").write_text("", encoding="utf-8")
            wait_until(lambda: Path(f"/proc/{proc.pid}/stat").read_bytes().rsplit(b") ", 1)[1][:1] == b"Z",
                       what="the other repository's git to exit (unreaped)")
        return real(args, any_git)

    monkeypatch.setattr(er, "_counts_as_holder", exits_after_its_argv_was_read)
    try:
        assert er._held_open(lock, repo) is False
    finally:
        Path(f"{other / '.git' / 'COMMIT_EDITMSG'}.go").write_text("", encoding="utf-8")
        proc.wait(timeout=20)


def test_lock_keeping_git_is_recognised_in_every_form_and_by_path_components(tmp_path: Path, monkeypatch) -> None:
    """Review P1/secondary, the hosts with no /proc: the macOS branch had only an (empty) ``lsof``,
    and the Windows scan matched ``git.exe`` alone and compared paths with ``startswith``
    (``hermes-backup`` read as inside ``hermes``). Injected process metadata, not a native run."""
    import types

    from hermes_cli import _early_recovery as er
    from hermes_cli import gitlock

    assert er._git_subcommand_of(b"/usr/lib/git-core/git-commit\0-a\0") == "commit"
    assert er._git_subcommand_of(["C:\\Git\\mingw64\\libexec\\git-core\\GIT-COMMIT.EXE"]) == "commit"
    assert er._git_subcommand_of(["git", "-C", "x", "-c", "k=v", "--no-pager", "save", "-a"]) == "save"

    root = tmp_path / "hermes"
    (root / ".git").mkdir(parents=True)
    (tmp_path / "hermes-backup").mkdir()
    lock = root / ".git" / "index.lock"
    lock.write_bytes(b"")

    def ps_lists(command: str, cwd: Path = root):
        def run(argv, **_kw):
            if argv[0] == "lsof":
                return subprocess.CompletedProcess(argv, 0 if "cwd" in argv else 1,
                                                   f"p4242\nn{cwd}\n" if "cwd" in argv else "", "")
            rows = (f"4242 {getattr(os, 'getuid', lambda: 0)()} {command.split()[0]}" if "-ocomm=" in argv else f"4242 {command}")
            return subprocess.CompletedProcess(argv, 0, rows + "\n", "")
        return run

    monkeypatch.setattr("shutil.which", lambda name: name)
    monkeypatch.setattr(er.subprocess, "run", ps_lists("/Library/Developer/CommandLineTools/usr/libexec/git-core/git-commit -a"))
    assert er._held_open_lsof(lock, root, False), "macOS: a dashed git-commit with its fd closed keeps the lock"
    monkeypatch.setattr(er.subprocess, "run", ps_lists("git commit -a", tmp_path / "hermes-backup"))
    assert er._held_open_lsof(lock, root, False) is False, "a commit in another repository is not this checkout's"
    monkeypatch.setattr(er.subprocess, "run", ps_lists("git log --oneline"))
    assert er._held_open_lsof(lock, root, False) is False and er._held_open_lsof(lock, root, True)
    monkeypatch.undo()

    def scan(cwd: Path, name: str = "git.exe"):
        proc = types.SimpleNamespace(info={"pid": 4242, "name": name, "cwd": str(cwd), "cmdline": [name, "commit"],
                                           "environ": {}}, is_running=lambda: True)
        psutil = types.SimpleNamespace(process_iter=lambda attrs: [proc])
        monkeypatch.setitem(__import__("sys").modules, "psutil", psutil)
        return gitlock._windows_git_in_checkout(root)

    assert scan(tmp_path / "hermes-backup") is False, "a sibling directory is not this checkout"
    assert scan(root / "sub") is True and scan(root, "git-commit.exe") is True


def test_a_failed_retry_never_erases_the_killed_updates_claim(repo: Path) -> None:
    """Review secondary: a retry that kept the then-live lock and failed replaced latest.json, so once
    the git died the killed run's lock waited for the 10-minute sweep. The durable per-run records
    still name the killed run: the last run that started before the lock was written."""
    from hermes_cli import update_receipt
    from hermes_cli.gitlock import release_dead_index_lock

    lock = repo / ".git" / "index.lock"
    _killed_update_receipt()  # started before the lock, as a real killed run did
    lock.write_bytes(b"")  # the killed run's git took it, then died with it
    # No wait before the retry: the lock's coarse mtime never runs AHEAD of the precise clock, so
    # the retry's started_at is always after it.
    update_receipt.begin_update_receipt()  # the retry: refused on the lock, and finalized failed
    update_receipt.finalize_update_receipt("failed")
    assert update_receipt.read_latest_receipt()["outcome"] == "failed"

    assert release_dead_index_lock(repo) is True
    assert not lock.exists()


# ---- a killed fetch's ref lock (Windows crash cell mid_fetch: "reference already exists") ----

# Git's own hook: it runs while the fetch holds its ref locks ("prepared") and waits for a release
# file, so the kill lands inside the ref transaction instead of wherever a timer happens to be.
_HOLD_IN_REF_TRANSACTION = """#!/bin/sh
input=$(cat)
case "$1:$input" in
  prepared:*refs/remotes/origin/main*)
    dir=$(git rev-parse --git-dir)  # once: a git spawned in the loop would be a live git here
    : > "$dir/held"
    while [ ! -e "$dir/release" ]; do sleep 0.05; done ;;
esac
"""


_FETCH = ["git", "-c", "maintenance.auto=false", "-c", "gc.auto=0", "fetch", "origin",
          "+refs/heads/main:refs/remotes/origin/main"]


def _fetch(clone: Path) -> subprocess.CompletedProcess:
    return subprocess.run(_FETCH, cwd=clone, capture_output=True, text=True, encoding="utf-8", check=False)


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="ownership proof via /proc (Linux)")
def test_a_killed_fetchs_ref_lock_goes_and_the_next_fetch_lands(repo: Path, tmp_path: Path) -> None:
    """A fetch killed inside its ref transaction strands ``refs/remotes/origin/main.lock`` and git
    then refuses every later fetch ("reference already exists"): the next update must drop that
    lock once its killed run's git is gone, and never while the fetch still runs."""
    from hermes_cli.gitlock import release_dead_fetch_locks

    clone = tmp_path / "clone"
    subprocess.run(["git", "branch", "-M", "main"], cwd=repo, check=True)
    subprocess.run(["git", "clone", "-q", f"file://{repo}", str(clone)], check=True)
    subprocess.run(["git", "-c", "maintenance.auto=false", "commit", "-q", "--allow-empty", "-m", "next"],
                   cwd=repo, check=True)
    git_dir = clone / ".git"
    hook = git_dir / "hooks" / "reference-transaction"
    hook.write_text(_HOLD_IN_REF_TRANSACTION, encoding="utf-8")
    hook.chmod(0o755)
    lock = git_dir / "refs" / "remotes" / "origin" / "main.lock"
    _killed_update_receipt()
    err = tmp_path / "fetch.err"  # a file, not a pipe: the hook inherits it and outlives the killed git
    with err.open("w", encoding="utf-8") as sink:
        proc = subprocess.Popen(_FETCH, cwd=clone, stdout=subprocess.DEVNULL, stderr=sink)
    try:
        deadline = time.monotonic() + 30
        while not (git_dir / "held").exists():
            assert proc.poll() is None and time.monotonic() < deadline, \
                f"the fetch never reached its ref transaction: {err.read_text(encoding='utf-8')}"
            time.sleep(0.05)
        assert lock.exists(), "premise: the held fetch holds its ref lock"
        assert release_dead_fetch_locks(clone) == [] and lock.exists(), "the reclaim took a live fetch's lock"
    finally:
        proc.kill()
        proc.wait()
        (git_dir / "release").touch()  # the hook (not a git) exits; the dead fetch's lock stays

    hook.unlink()

    stuck = _fetch(clone)  # git 2.51+: "reference already exists"; older git: "...main.lock': File exists"
    assert stuck.returncode != 0 and "origin/main" in stuck.stderr, f"premise: {stuck.stderr}"
    assert release_dead_fetch_locks(clone) == [str(lock)]
    landed = _fetch(clone)
    assert landed.returncode == 0, landed.stderr
    tips = [subprocess.run(["git", "rev-parse", ref], cwd=cwd, capture_output=True, text=True, check=True).stdout
            for cwd, ref in ((clone, "refs/remotes/origin/main"), (repo, "HEAD"))]
    assert tips[0] == tips[1]


# ---- a killed shallow fetch's shallow.lock (installer checkouts are `--depth 1`) ----

# Upload-pack's pack-objects hook (honored from global config only) runs after the server sent
# its shallow-info, so the client already holds shallow.lock: the kill lands in the pack transfer.
_HOLD_IN_PACK_TRANSFER = """#!/bin/sh
: > "{held}"
while [ ! -e "{release}" ]; do sleep 0.05; done
exec "$@"
"""


@pytest.mark.platforms("linux")
def test_a_killed_shallow_fetchs_shallow_lock_goes_and_the_next_fetch_lands(repo: Path, tmp_path: Path) -> None:
    """A ``--depth 1`` fetch killed mid-transfer strands ``.git/shallow.lock`` and git refuses every
    later fetch ("shallow.lock': File exists") until the age sweep: the next update drops it once
    its killed run's git is gone, never while the fetch still runs."""
    from tests.waiting import wait_until

    from hermes_cli.gitlock import release_dead_fetch_locks

    clone = tmp_path / "clone"
    subprocess.run(["git", "branch", "-M", "main"], cwd=repo, check=True)
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{repo}", str(clone)], check=True)
    subprocess.run(["git", "-c", "maintenance.auto=false", "commit", "-q", "--allow-empty", "-m", "next"],
                   cwd=repo, check=True)
    held, release = tmp_path / "held", tmp_path / "release"
    hook = tmp_path / "pack-objects-hook"
    hook.write_text(_HOLD_IN_PACK_TRANSFER.format(held=held, release=release), encoding="utf-8")
    hook.chmod(0o755)
    config = tmp_path / "gitconfig"
    config.write_text(f"[uploadpack]\n\tpackObjectsHook = {hook}\n", encoding="utf-8")
    fetch = ["git", "-c", "maintenance.auto=false", "-c", "gc.auto=0", "fetch", "--depth", "1", "origin",
             "+refs/heads/main:refs/remotes/origin/main"]
    lock = clone / ".git" / "shallow.lock"
    _killed_update_receipt()
    err = tmp_path / "fetch.err"
    with err.open("w", encoding="utf-8") as sink:
        proc = subprocess.Popen(fetch, cwd=clone, env={**os.environ, "GIT_CONFIG_GLOBAL": str(config)},
                                stdout=subprocess.DEVNULL, stderr=sink)
    try:
        def reached_pack_transfer() -> bool:
            assert proc.poll() is None, f"the fetch exited early: {err.read_text(encoding='utf-8')}"
            return held.exists()

        wait_until(reached_pack_transfer, timeout=30, what="the fetch reaching its pack transfer")
        assert lock.exists(), "premise: the shallow fetch holds shallow.lock"
        assert release_dead_fetch_locks(clone) == [] and lock.exists(), "the reclaim took a live fetch's lock"
    finally:
        proc.kill()
        proc.wait()
        release.touch()  # the server side (working in repo, not the clone) finishes and exits

    stuck = subprocess.run(fetch, cwd=clone, capture_output=True, text=True, encoding="utf-8", check=False)
    assert stuck.returncode != 0 and "shallow.lock" in stuck.stderr, f"premise: {stuck.stderr}"
    assert release_dead_fetch_locks(clone) == [str(lock)]
    landed = subprocess.run(fetch, cwd=clone, capture_output=True, text=True, encoding="utf-8", check=False)
    assert landed.returncode == 0, landed.stderr
    tips = [subprocess.run(["git", "rev-parse", ref], cwd=cwd, capture_output=True, text=True, check=True).stdout
            for cwd, ref in ((clone, "refs/remotes/origin/main"), (repo, "HEAD"))]
    assert tips[0] == tips[1]


@pytest.mark.platforms("linux")
def test_a_live_hermes_shallow_lock_holder_keeps_its_lock(repo: Path) -> None:
    """Hermes's own ``_ShallowLock`` holder runs no git between its git calls: the reclaim must
    still see it (it keeps the lock open), even after a killed update."""
    from hermes_cli.gitlock import _ShallowLock, release_dead_fetch_locks

    _killed_update_receipt()
    with _ShallowLock(repo / ".git" / "shallow"):
        assert release_dead_fetch_locks(repo) == []
        assert (repo / ".git" / "shallow.lock").exists()


def _write_running_receipt_record(record: dict) -> None:
    import json

    from hermes_cli import update_receipt

    directory = update_receipt._receipt_dir()
    directory.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(record) + "\n").encode("utf-8")
    update_receipt._run_file(directory, record).write_bytes(payload)
    update_receipt._write_latest(payload)


def test_killed_fetch_ref_lock_reclaimed_when_next_update_inherits_same_pid_within_two_seconds(repo: Path) -> None:
    from datetime import UTC
    import sys

    from hermes_cli.gitlock import release_dead_fetch_locks
    from hermes_cli.process_identity import _process_create_time

    own_ct = _process_create_time(os.getpid())
    assert own_ct is not None
    ref_dir = repo / ".git" / "refs" / "remotes" / "origin"
    ref_dir.mkdir(parents=True, exist_ok=True)
    lock = ref_dir / "main.lock"
    started = (datetime.now(UTC) - timedelta(seconds=5)).isoformat()
    _write_running_receipt_record({
        "schema": 1,
        "update_id": "killed-same-pid-run",
        "started_at": started,
        "finished_at": None,
        "outcome": "running",
        "pid": os.getpid(),
        "pid_create_time": own_ct - 0.5,
        "writer_pid": os.getpid(),
        "writer_create_time": own_ct - 0.5,
    })
    lock.write_bytes(b"")

    assert release_dead_fetch_locks(repo) == [str(lock)]
    assert not lock.exists()

    live_owner = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        live_ct = _process_create_time(live_owner.pid)
        assert live_ct is not None
        _write_running_receipt_record({
            "schema": 1,
            "update_id": "live-other-pid-run",
            "started_at": (datetime.now(UTC) - timedelta(seconds=2)).isoformat(),
            "finished_at": None,
            "outcome": "running",
            "pid": live_owner.pid,
            "pid_create_time": live_ct,
            "writer_pid": live_owner.pid,
            "writer_create_time": live_ct,
        })
        lock.write_bytes(b"")
        assert release_dead_fetch_locks(repo) == []
        assert lock.exists()
    finally:
        live_owner.stdin.close()
        live_owner.wait(timeout=10)
