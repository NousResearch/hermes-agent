"""An archive commit this repository does not have must never reach a promisor remote.

In a partial clone (``--filter=blob:none``, ``remote.origin.promisor=true``) any git command named
an object the store lacks starts a lazy ``git fetch`` of the promisor. ``git update-ref`` verifies
the object it is handed, so when a worktree's archive commit had been garbage-collected (and never
pushed) every one of ``_create_ref``'s up-to-49 candidate ref names paid for a remote round trip
that answers ``not our ref``. Measured 2026-12-14/15 on the Hermes VM: ~98% CPU per attempt, load
average 16, and every connected chat client dropped on websocket keepalive timeout. The same class
as #138672: ``subprocess.run``'s ``timeout`` cannot bound it, because its post-timeout cleanup
drains the pipes with an unbounded ``communicate()`` while a git helper still holds them.

The fix has two halves, both asserted here: ``_create_ref`` asks whether the commit is in the local
object store first (``NO_LAZY_FETCH_ENV``, so the answer is a millisecond refusal) and refuses the
archive — which keeps the tree — instead of negotiating with a remote; and every git child runs
through ``bounded_probe_run`` with a per-attempt cap, so a wedged git is killed with its group and
reported as exit 124 rather than parking the sweep.
"""

import os
import subprocess
import time
from pathlib import Path

import pytest

from hermes_cli import worktree_archive as wa


def _git(args, cwd, env=None):
    result = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=str(cwd),
                            capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False,
                            env={**os.environ, **(env or {})})
    assert result.returncode == 0, f"git {args}: {result.stderr}"
    return result.stdout.strip()


@pytest.fixture
def partial_repo(tmp_path):
    """A ``blob:none`` clone whose promisor is a local bare repo — the Hermes VM's shape.

    The promisor never holds the doomed commit below, so it answers exactly what GitHub answered
    during the storm: ``upload-pack: not our ref <sha>``.
    """
    origin = tmp_path / "origin.git"
    _git(["init", "-q", "--bare", "-b", "main", str(origin)], tmp_path)
    seed = tmp_path / "seed"
    _git(["init", "-q", "-b", "main", str(seed)], tmp_path)
    (seed / "a.txt").write_text("one\n", encoding="utf-8")
    _git(["add", "-A"], seed)
    _git(["commit", "-qm", "init"], seed)
    _git(["push", "-q", str(origin), "main"], seed)
    repo = tmp_path / "repo"
    _git(["clone", "-q", "--filter=blob:none", str(origin), str(repo)], tmp_path)
    assert _git(["config", "--get", "remote.origin.promisor"], repo) == "true"
    return repo


def _lost_commit(repo) -> str:
    """A commit the repository had and lost: pruned locally, unknown to the promisor remote."""
    sha = _git(["commit-tree", _git(["mktree"], repo), "-p", _git(["rev-parse", "HEAD"], repo),
                "-m", "worktree work that gc took"], repo)
    loose = Path(_git(["rev-parse", "--git-path", f"objects/{sha[:2]}/{sha[2:]}"], repo))
    loose = loose if loose.is_absolute() else repo / loose
    assert loose.is_file(), "the commit must start out local to be pruned"
    loose.unlink()
    return sha


def _archive_refs(repo):
    out = _git(["for-each-ref", "--format=%(refname)", wa.ARCHIVE_PREFIX], repo)
    return [line for line in out.splitlines() if line]


def test_a_pruned_archive_commit_refuses_the_archive_and_writes_no_ref(partial_repo):
    """The storm, end to end: a doomed sha raises ArchiveError with a local verdict and no ref."""
    sha = _lost_commit(partial_repo)
    started = time.monotonic()
    with pytest.raises(wa.ArchiveError) as refused:
        wa._create_ref(str(partial_repo), "lane-pruned", sha, wa._env(partial_repo))
    assert time.monotonic() - started < 30
    reason = str(refused.value)
    assert sha[:12] in reason
    # Pre-fix this was a promisor negotiation: "upload-pack: not our ref <sha>" (a remote round trip
    # per ref name). The refusal must be answerable from this repository alone.
    for remote_word in ("not our ref", "upload-pack", "fetch"):
        assert remote_word not in reason


def test_the_local_object_probe_reports_a_lost_commit_and_accepts_a_local_one(partial_repo):
    sha = _lost_commit(partial_repo)
    env = wa._env(partial_repo)
    present, why = wa._commit_is_local(str(partial_repo), sha, env)
    assert present is False and why
    head = _git(["rev-parse", "HEAD"], partial_repo)
    assert wa._commit_is_local(str(partial_repo), head, env) == (True, "")


def test_every_ref_write_is_spawned_offline_and_time_boxed(partial_repo, monkeypatch):
    """``GIT_NO_LAZY_FETCH=1`` and a per-attempt cap reach every spawn _create_ref makes.

    The healthy-ref test below proves the flag does not break the write; this proves the write is
    the bounded one, so a git that wedges on any name is cut off instead of burning 49 attempts.
    """
    spawns = []
    real = wa.bounded_probe_run

    def record(argv, **kw):
        spawns.append((list(argv), kw))
        return real(argv, **kw)

    monkeypatch.setattr(wa, "bounded_probe_run", record)
    head = _git(["rev-parse", "HEAD"], partial_repo)
    ref = wa._create_ref(str(partial_repo), "lane-bounded", head, wa._env(partial_repo))
    assert _archive_refs(partial_repo) == [ref]
    assert spawns, "the archive writes its ref through the bounded runner"
    for argv, kw in spawns:
        assert kw["env"].get("GIT_NO_LAZY_FETCH") == "1", argv
        assert 0 < kw["timeout"] <= wa._REF_TIMEOUT, argv
    writes = [kw for argv, kw in spawns if "update-ref" in argv]
    assert writes and all(kw["timeout"] < 300 for kw in writes)


def test_a_git_that_never_returns_is_reported_as_exit_124(monkeypatch, partial_repo):
    """The ``timeout never fires`` class: no verdict arrives, so the caller must still get one."""
    seen = {}

    def never_returns(argv, **kw):
        # Implicit None: bounded_probe_run's own "timed out (or never spawned)" signal.
        seen["timeout"] = kw["timeout"]

    monkeypatch.setattr(wa, "bounded_probe_run", never_returns)
    result = wa._run(["rev-parse", "HEAD"], partial_repo, wa._env(partial_repo), timeout=7)
    assert seen["timeout"] == 7
    assert result.returncode == 124 and "did not finish within 7s" in result.stderr
    with pytest.raises(wa.ArchiveError):
        wa._ok(["rev-parse", "HEAD"], partial_repo, wa._env(partial_repo))


def test_a_ref_name_in_use_still_falls_through_to_the_stamped_name(partial_repo):
    """Create-only semantics survive: a taken name is retried, never overwritten."""
    head = _git(["rev-parse", "HEAD"], partial_repo)
    env = wa._env(partial_repo)
    first = wa._create_ref(str(partial_repo), "lane-taken", head, env)
    second = wa._create_ref(str(partial_repo), "lane-taken", head, env)
    assert first != second and second.startswith(first + "--")
    assert sorted(_archive_refs(partial_repo)) == sorted([first, second])


def test_a_healthy_archive_still_round_trips_in_a_partial_clone(partial_repo):
    """No regression from the offline env: the ordinary archive of a dirty tree still works."""
    wt = partial_repo / ".worktrees" / "lane-healthy"
    (partial_repo / ".worktrees").mkdir()
    _git(["worktree", "add", "-q", "-b", "wt/lane-healthy", str(wt), "HEAD"], partial_repo)
    (wt / "notes.md").write_text("uncommitted work\n", encoding="utf-8")
    arc = wa.snapshot_worktree(str(partial_repo), wt, reason="test")
    assert arc.sha and _archive_refs(partial_repo) == [arc.ref]
    assert "uncommitted work" in _git(["show", f"{arc.sha}:notes.md"], partial_repo)
