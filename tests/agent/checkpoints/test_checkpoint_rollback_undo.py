"""Rollback either refuses before touching the project or leaves an undo that restores it byte-for-byte.

The pre-rollback snapshot is the only copy of edits made since the last checkpoint. A readable
ref tip does not prove that snapshot can be taken or read back: its tree or a blob it names can be
missing from the store, or present with damaged bytes, while ``cat-file``/``for-each-ref`` still
succeed. A refusal names what failed, so the user knows what to fix.
"""

import os
import subprocess
import time
import zlib
from pathlib import Path

import pytest

from agent.checkpoints import manager
from agent.checkpoints.manager import CheckpointManager, _run_git, _store_path

REFUSED = "Could not snapshot the current files first; rollback was not performed"


@pytest.fixture()
def work_dir(tmp_path):
    d = tmp_path / "project"
    d.mkdir()
    (d / "main.py").write_bytes(b"v1\n")
    (d / "README.md").write_bytes(b"# Project\n")
    return d


@pytest.fixture()
def mgr(work_dir):
    return CheckpointManager(enabled=True, max_snapshots=50)


def _snapshot(work_dir: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(work_dir)): p.read_bytes()
        for p in sorted(work_dir.rglob("*")) if p.is_file()
    }


def _checkpoint(mgr: CheckpointManager, work_dir: Path, reason: str) -> str:
    mgr.new_turn()
    assert mgr.ensure_checkpoint(str(work_dir), reason) is True
    return mgr.list_checkpoints(str(work_dir))[0]["hash"]


def _loose(work_dir: Path, rev: str) -> Path:
    store = _store_path()
    ok, sha, err = _run_git(["rev-parse", rev], store, str(work_dir))
    assert ok, err
    loose = store / "objects" / sha[:2] / sha[2:]
    assert loose.is_file(), f"{rev} is not a loose object"
    loose.chmod(0o600)
    return loose


def _drop_object(work_dir: Path, rev: str) -> None:
    _loose(work_dir, rev).unlink()


def _damage_object(work_dir: Path, rev: str, data: bytes) -> None:
    """Keep ``rev``'s object file but replace its bytes: it still exists, so ``add -A`` does
    not rewrite it, yet it no longer reads back (a crash before loose objects reach disk)."""
    _loose(work_dir, rev).write_bytes(data)


DAMAGE = [
    pytest.param(b"", id="truncated"),
    pytest.param(b"\x00not zlib at all", id="garbage"),
    # Well-formed, but the content no longer matches the object's name.
    pytest.param(zlib.compress(b"blob 3\x00v9\n"), id="wrong-content"),
]


def _two_checkpoints(mgr, work_dir):
    older = _checkpoint(mgr, work_dir, "older")
    (work_dir / "main.py").write_bytes(b"v2\n")
    latest = _checkpoint(mgr, work_dir, "latest")
    return older, latest


def _assert_refused_or_recoverable(mgr, work_dir, before, result):
    if not result["success"]:
        assert _snapshot(work_dir) == before, "a refused rollback must not touch the project"
        assert result["error"].startswith(REFUSED + ": "), result
        assert result["error"][len(REFUSED) + 2:].strip(), "a refusal must say what failed"
        return
    assert _snapshot(work_dir)["main.py"] == b"v1\n"
    undo = mgr.list_checkpoints(str(work_dir))[0]["hash"]
    back = mgr.restore(str(work_dir), undo)
    assert back["success"], back
    assert _snapshot(work_dir) == before, "the undo point must restore the pre-rollback bytes"


RESTORES = [
    pytest.param({}, id="full"),
    pytest.param({"safe": True}, id="safe"),
    pytest.param({"file_path": "main.py"}, id="file"),
]


@pytest.mark.parametrize("kwargs", RESTORES)
def test_latest_tree_missing_with_unsaved_edits(mgr, work_dir, kwargs):
    older, latest = _two_checkpoints(mgr, work_dir)
    (work_dir / "main.py").write_bytes(b"v3 unsaved\n")
    _drop_object(work_dir, f"{latest}^{{tree}}")
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, **kwargs)

    _assert_refused_or_recoverable(mgr, work_dir, before, result)


@pytest.mark.parametrize("kwargs", RESTORES)
def test_latest_tree_missing_without_edits(mgr, work_dir, kwargs):
    older, latest = _two_checkpoints(mgr, work_dir)
    _drop_object(work_dir, f"{latest}^{{tree}}")
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, **kwargs)

    _assert_refused_or_recoverable(mgr, work_dir, before, result)


@pytest.mark.parametrize("kwargs", RESTORES)
def test_latest_blob_missing_without_edits(mgr, work_dir, kwargs):
    older, latest = _two_checkpoints(mgr, work_dir)
    _drop_object(work_dir, f"{latest}:main.py")
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, **kwargs)

    _assert_refused_or_recoverable(mgr, work_dir, before, result)


@pytest.mark.parametrize("kwargs", RESTORES)
@pytest.mark.parametrize("damage", DAMAGE)
@pytest.mark.parametrize("edited", [True, False], ids=["edited", "unchanged"])
def test_latest_blob_damaged(mgr, work_dir, kwargs, damage, edited):
    # main.py is unchanged since the latest checkpoint, so the undo point reuses its v2 blob, and
    # rollback overwrites main.py with v1: the damaged blob is then the only copy of v2.
    older, latest = _two_checkpoints(mgr, work_dir)
    if edited:
        (work_dir / "README.md").write_bytes(b"# edited, unsaved\n")
    _damage_object(work_dir, f"{latest}:main.py", damage)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, **kwargs)

    _assert_refused_or_recoverable(mgr, work_dir, before, result)


@pytest.mark.parametrize("kwargs", RESTORES)
@pytest.mark.parametrize("edited", [True, False], ids=["edited", "unchanged"])
def test_healthy_store_still_rolls_back_with_undo(mgr, work_dir, kwargs, edited):
    older, _latest = _two_checkpoints(mgr, work_dir)
    if edited:
        (work_dir / "main.py").write_bytes(b"v3 unsaved\n")
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, **kwargs)

    assert result["success"], result
    _assert_refused_or_recoverable(mgr, work_dir, before, result)


@pytest.mark.parametrize("kwargs", RESTORES)
@pytest.mark.parametrize("edited", [True, False], ids=["edited", "unchanged"])
def test_latest_subtree_missing(mgr, work_dir, kwargs, edited):
    (work_dir / "sub").mkdir()
    (work_dir / "sub" / "a.txt").write_bytes(b"a1\n")
    older = _checkpoint(mgr, work_dir, "older")
    (work_dir / "main.py").write_bytes(b"v2\n")
    (work_dir / "sub" / "a.txt").write_bytes(b"a2\n")
    for path in work_dir.rglob("*"):
        # Not racily clean: the take trusts the stored subtree instead of re-reading it.
        os.utime(path, (time.time() - 60, time.time() - 60))
    latest = _checkpoint(mgr, work_dir, "latest")
    if edited:
        (work_dir / "main.py").write_bytes(b"v3 unsaved\n")
    _drop_object(work_dir, f"{latest}:sub")
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, **kwargs)

    _assert_refused_or_recoverable(mgr, work_dir, before, result)


def _agent_writes(mgr, work_dir):
    """Hermes edits main.py and creates new.py, both recorded in the agent-write ledger, so a safe
    restore checks out one file and deletes the other rather than falling back to a full restore."""
    older = _checkpoint(mgr, work_dir, "older")
    (work_dir / "main.py").write_bytes(b"v2 by hermes\n")
    (work_dir / "new.py").write_bytes(b"created by hermes\n")
    mgr.record_agent_write(str(work_dir / "main.py"))
    mgr.record_agent_write(str(work_dir / "new.py"))
    latest = _checkpoint(mgr, work_dir, "latest")
    plan = mgr._safe_restore_plan(str(work_dir), older)
    assert not plan.get("ledger_empty") and sorted(plan["restore"]) == ["main.py", "new.py"], plan
    return older, latest


BREAKS = [
    pytest.param(lambda d, latest: _drop_object(d, f"{latest}^{{tree}}"), id="tree-missing"),
    pytest.param(lambda d, latest: _damage_object(d, f"{latest}:main.py", b""), id="blob-truncated"),
]


@pytest.mark.parametrize("break_store", BREAKS)
def test_safe_restore_with_ledger_refuses_before_deleting(mgr, work_dir, break_store):
    older, latest = _agent_writes(mgr, work_dir)
    break_store(work_dir, latest)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, safe=True)

    assert not result["success"], result
    _assert_refused_or_recoverable(mgr, work_dir, before, result)


def test_safe_restore_with_ledger_deletes_and_undo_brings_back(mgr, work_dir):
    older, _latest = _agent_writes(mgr, work_dir)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, safe=True)

    assert result["success"], result
    assert sorted(result["restored_files"]) == ["main.py", "new.py"], result
    assert not (work_dir / "new.py").exists()
    _assert_refused_or_recoverable(mgr, work_dir, before, result)


def test_refusal_names_unstageable_path(mgr, work_dir):
    # An empty nested repository makes `git add -A` fail, even for a single-file rollback.
    older, _latest = _two_checkpoints(mgr, work_dir)
    subprocess.run(["git", "init", "-q", str(work_dir / "sub")], check=True)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, file_path="main.py")

    assert not result["success"], result
    assert "sub" in result["error"][len(REFUSED):], result
    assert _snapshot(work_dir) == before


def test_refusal_names_file_cap(mgr, work_dir, monkeypatch):
    older, _latest = _two_checkpoints(mgr, work_dir)
    monkeypatch.setattr(manager, "_MAX_FILES", 1)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older)

    assert not result["success"], result
    assert "more than 1 files" in result["error"], result
    assert _snapshot(work_dir) == before


def test_refusal_names_damaged_object(mgr, work_dir):
    older, latest = _two_checkpoints(mgr, work_dir)
    ok, sha, err = _run_git(["rev-parse", f"{latest}:main.py"], _store_path(), str(work_dir))
    assert ok, err
    _damage_object(work_dir, sha, b"")

    result = mgr.restore(str(work_dir), older)

    assert not result["success"], result
    # git names the object by its loose path (`8c/1384…`) or its full id.
    assert "store is damaged" in result["error"] and sha[2:] in result["error"], result


def test_damage_only_in_edits_since_latest_checkpoint_refuses(mgr, work_dir):
    # The latest checkpoint reads back whole, but the unsaved edit restores older content whose blob
    # is damaged; ``add -A`` keeps that blob without reading it, so only the undo point names it.
    older, _latest = _two_checkpoints(mgr, work_dir)
    _damage_object(work_dir, f"{older}:main.py", zlib.compress(b"blob 3\x00v9\n"))
    (work_dir / "main.py").write_bytes(b"v1\n")
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older)

    assert not result["success"], result
    assert "store is damaged" in result["error"], result
    assert _snapshot(work_dir) == before


@pytest.mark.parametrize("variable", ["GIT_TRACE", "GIT_TRACE2"])
def test_git_tracing_does_not_block_a_healthy_rollback(mgr, work_dir, monkeypatch, variable):
    older, _latest = _two_checkpoints(mgr, work_dir)
    (work_dir / "main.py").write_bytes(b"v3 unsaved\n")
    before = _snapshot(work_dir)
    monkeypatch.setenv(variable, "1")

    result = mgr.restore(str(work_dir), older)

    assert result["success"], result
    _assert_refused_or_recoverable(mgr, work_dir, before, result)


def _translating_git_env(not_a_repo: Path) -> dict:
    for name in ("de_DE.UTF-8", "de_DE.utf8", "de_AT.utf8", "de_CH.utf8"):
        env = {**os.environ, "LC_ALL": name, "LANGUAGE": "de", "GIT_CEILING_DIRECTORIES": str(not_a_repo.parent)}
        probe = subprocess.run(["git", "-C", str(not_a_repo), "rev-parse", "HEAD"],
                               capture_output=True, text=True, env=env, check=False)
        if probe.stderr and not probe.stderr.startswith(("error:", "fatal:")):
            return {"LC_ALL": name, "LANGUAGE": "de"}
    pytest.skip("no locale in which git translates its messages")


def test_damage_reported_in_a_translated_locale_still_refuses(mgr, work_dir, monkeypatch, tmp_path):
    # git reports an empty object only as an "error:" line with exit 0, and translates that prefix.
    older, latest = _two_checkpoints(mgr, work_dir)
    _damage_object(work_dir, f"{latest}:main.py", b"")
    (tmp_path / "not-a-repo").mkdir()
    for key, value in _translating_git_env(tmp_path / "not-a-repo").items():
        monkeypatch.setenv(key, value)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older)

    assert not result["success"], result
    assert _snapshot(work_dir) == before


@pytest.mark.platforms("posix")
def test_a_slow_check_is_reported_as_a_timeout_not_damage(mgr, work_dir, monkeypatch, tmp_path):
    older, _latest = _two_checkpoints(mgr, work_dir)
    real_git = manager.resolve_usable_git(os.environ)
    slow = tmp_path / "slow-git"
    slow.write_text(f'#!/bin/sh\ncase "$*" in *--verify-objects*) sleep 5;; esac\nexec "{real_git}" "$@"\n')
    slow.chmod(0o755)
    monkeypatch.setattr(manager, "resolve_usable_git", lambda env=None: str(slow))
    monkeypatch.setattr(manager, "_GIT_TIMEOUT", 1)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older)

    assert not result["success"], result
    assert "longer than 2s" in result["error"] and "store is damaged" not in result["error"], result
    assert _snapshot(work_dir) == before


def test_another_session_checkpoints_and_keeps_its_write_while_rollback_reads_the_store(
        mgr, work_dir, monkeypatch):
    """Reading a whole project back takes seconds; the store lock never waits, so holding it then
    made every other session skip its snapshot, and a write that followed was lost to the checkout."""
    older, _latest = _two_checkpoints(mgr, work_dir)
    (work_dir / "main.py").write_bytes(b"v3 unsaved\n")
    other = CheckpointManager(enabled=True, max_snapshots=50)
    seen = []
    real_run_git = manager._run_git

    def run_git(args, *a, **kw):
        if "--verify-objects" in args and not seen:
            other.new_turn()
            seen.append(other.ensure_checkpoint(str(work_dir), "other session"))
            (work_dir / "README.md").write_bytes(b"other session's edit\n")
        return real_run_git(args, *a, **kw)

    monkeypatch.setattr(manager, "_run_git", run_git)
    result = mgr.restore(str(work_dir), older)
    monkeypatch.setattr(manager, "_run_git", real_run_git)

    assert seen == [True], "the other session's checkpoint was skipped"
    assert result["success"], result
    undo = mgr.list_checkpoints(str(work_dir))[0]["hash"]
    assert mgr.restore(str(work_dir), undo)["success"]
    assert (work_dir / "README.md").read_bytes() == b"other session's edit\n"
    assert (work_dir / "main.py").read_bytes() == b"v3 unsaved\n"


def test_latest_checkpoint_collected_during_the_check_falls_back_to_a_full_check(work_dir, monkeypatch):
    # Another session prunes (max 1 snapshot) and gc collects the checkpoint read back before the
    # lock; reading "only what is new since" it would then name a missing commit, not damage.
    mgr = CheckpointManager(enabled=True, max_snapshots=1)
    older = _checkpoint(mgr, work_dir, "older")
    (work_dir / "main.py").write_bytes(b"v2\n")
    tip = _checkpoint(CheckpointManager(enabled=True, max_snapshots=50), work_dir, "latest")
    store = _store_path()
    real_run_git = manager._run_git
    assert real_run_git(["update-ref", "refs/test/rollback-target", older], store, str(work_dir))[0]
    gone = []

    def run_git(args, *a, **kw):
        out = real_run_git(args, *a, **kw)
        if "--verify-objects" in args and not gone:
            (work_dir / "README.md").write_bytes(b"# other session\n")
            mgr.new_turn()
            assert mgr.ensure_checkpoint(str(work_dir), "other session")
            for step in (["reflog", "expire", "--expire=now", "--all"], ["gc", "--prune=now", "--quiet"]):
                assert real_run_git(step, store, str(work_dir))[0]
            gone.append(not real_run_git(["cat-file", "-e", tip], store, str(work_dir),
                                         allowed_returncodes={1, 128})[0])
        return out

    monkeypatch.setattr(manager, "_run_git", run_git)
    result = mgr.restore(str(work_dir), older)

    assert gone == [True]
    assert result["success"], result


def test_rollback_waits_for_a_session_mid_snapshot_instead_of_refusing(mgr, work_dir, monkeypatch):
    # The lock is taken after the latest checkpoint has been read back, seconds later on a large
    # project, when another session is often mid-snapshot; refusing then failed most rollbacks.
    import threading

    from agent.checkpoints.pruning import store_lock

    older, _latest = _two_checkpoints(mgr, work_dir)
    held, release = threading.Event(), threading.Event()

    def other_session():
        with store_lock(manager._resolve_checkpoint_base()):
            held.set()
            release.wait(10)

    real_run_git = manager._run_git
    holder = threading.Thread(target=other_session)

    def run_git(args, *a, **kw):
        if "--verify-objects" in args and not holder.is_alive() and not held.is_set():
            holder.start()
            assert held.wait(10)
            threading.Timer(0.5, release.set).start()
        return real_run_git(args, *a, **kw)

    monkeypatch.setattr(manager, "_run_git", run_git)
    result = mgr.restore(str(work_dir), older)
    holder.join(10)

    assert held.is_set()
    assert result["success"], result


def _listing(mgr, work_dir):
    return [c["hash"] for c in mgr.list_checkpoints(str(work_dir))]


def test_refused_rollback_keeps_the_checkpoint_list(mgr, work_dir):
    """The pre-rollback snapshot moved the ref before the check refused, so it became entry 1 and
    retrying "/rollback 1" restored that snapshot of the current files: success, nothing changed."""
    _older, _latest = _two_checkpoints(mgr, work_dir)
    edit = b"v3 unsaved, its object damaged\n"
    planted = _plant_damaged_file(work_dir, "main.py", edit)  # git finds it by name, never rewrites it
    before, listed = _snapshot(work_dir), _listing(mgr, work_dir)

    result = mgr.restore(str(work_dir), listed[0])

    assert not result["success"] and "store is damaged" in result["error"], result
    assert _snapshot(work_dir) == before
    assert _listing(mgr, work_dir) == listed
    planted.unlink()  # the user repairs the store and retries the same number
    retry = mgr.restore(str(work_dir), _listing(mgr, work_dir)[0])
    assert retry["success"], retry
    assert (work_dir / "main.py").read_bytes() == b"v2\n"


def _counting_slow_git(monkeypatch, tmp_path):
    """A git whose object read-back outlasts a 1 s timeout, and a count of read-backs started."""
    real_git = manager.resolve_usable_git(os.environ)
    slow = tmp_path / "slow-git"
    slow.write_text(f'#!/bin/sh\ncase "$*" in *--verify-objects*) sleep 5;; esac\nexec "{real_git}" "$@"\n')
    slow.chmod(0o755)
    monkeypatch.setattr(manager, "resolve_usable_git", lambda env=None: str(slow))
    monkeypatch.setattr(manager, "_GIT_TIMEOUT", 1)
    reads, real_run_git = [], manager._run_git

    def run_git(args, *a, **kw):
        reads.extend(["read-back"] if "--verify-objects" in args else [])
        return real_run_git(args, *a, **kw)

    monkeypatch.setattr(manager, "_run_git", run_git)
    return reads


def _safe_restore_with_nothing_to_restore(mgr, work_dir):
    older = _checkpoint(mgr, work_dir, "older")
    (work_dir / "main.py").write_bytes(b"v2 by hermes\n")
    mgr.record_agent_write(str(work_dir / "main.py"))
    (work_dir / "main.py").write_bytes(b"v2 then edited by the user\n")
    return {"commit_hash": older, "safe": True}


def _unknown_checkpoint(mgr, work_dir):
    _checkpoint(mgr, work_dir, "c")
    return {"commit_hash": "deadbeef"}


REQUESTS = [
    pytest.param(_unknown_checkpoint, "not found", id="unknown-checkpoint"),
    pytest.param(lambda m, d: {"commit_hash": "not-a-hash"}, "Invalid commit hash", id="bad-hash"),
    pytest.param(lambda m, d: {"commit_hash": _checkpoint(m, d, "c"), "file_path": "../x"}, "traversal",
                 id="traversal"),
    pytest.param(_safe_restore_with_nothing_to_restore, "nothing to restore", id="safe-nothing-to-restore"),
]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("request_for", "answer"), REQUESTS)
def test_a_request_that_cannot_write_gets_its_answer_without_a_read_back(
        mgr, work_dir, monkeypatch, tmp_path, request_for, answer):
    """The whole-project read-back ran first and its timeout answered "try again" to requests that
    no retry can help and that never needed an undo snapshot."""
    kwargs = request_for(mgr, work_dir)
    reads = _counting_slow_git(monkeypatch, tmp_path)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), **kwargs)

    assert answer in (result.get("error") or result.get("reason") or ""), result
    assert reads == [], "no object read-back for a request that cannot overwrite a file"
    assert _snapshot(work_dir) == before


@pytest.mark.platforms("posix")
def test_a_rollback_that_writes_still_reads_back_and_refuses_on_timeout(mgr, work_dir, monkeypatch, tmp_path):
    # Control for the test above: the same slow git, and a request that would overwrite a file.
    older, _latest = _two_checkpoints(mgr, work_dir)
    (work_dir / "main.py").write_bytes(b"v3 unsaved\n")
    reads = _counting_slow_git(monkeypatch, tmp_path)
    before, listed = _snapshot(work_dir), _listing(mgr, work_dir)

    result = mgr.restore(str(work_dir), older)

    assert reads and "longer than 2s" in result["error"], result
    assert _snapshot(work_dir) == before and _listing(mgr, work_dir) == listed


def _during_read_back(monkeypatch, action):
    real_run_git, done = manager._run_git, []

    def run_git(args, *a, **kw):
        out = real_run_git(args, *a, **kw)
        if "--verify-objects" in args and not done:
            done.append(action())
        return out

    monkeypatch.setattr(manager, "_run_git", run_git)
    return done


def _plant_damaged_file(work_dir: Path, name: str, data: bytes) -> Path:
    sha = subprocess.run(["git", "hash-object", "--stdin"], input=data, capture_output=True,
                         check=True).stdout.decode().strip()
    obj = _store_path() / "objects" / sha[:2] / sha[2:]
    obj.parent.mkdir(parents=True, exist_ok=True)  # before the store's first checkpoint too
    obj.write_bytes(b"")
    (work_dir / name).write_bytes(data)
    return obj


def test_history_trimmed_by_another_session_during_the_check_does_not_refuse_a_whole_undo(
        mgr, work_dir, monkeypatch):
    """Pruner.trim rewrites the history without gc: the checkpoint read back before the lock still
    exists but is no longer an ancestor, and ``U ^R0`` then read every retained checkpoint."""
    _plant_damaged_file(work_dir, "old.txt", b"used only by older checkpoints\n")
    _checkpoint(mgr, work_dir, "a")
    (work_dir / "main.py").write_bytes(b"v2\n")
    _checkpoint(mgr, work_dir, "b")
    (work_dir / "old.txt").unlink()
    (work_dir / "main.py").write_bytes(b"v3\n")
    target = _checkpoint(mgr, work_dir, "r0")
    (work_dir / "main.py").write_bytes(b"v4 unsaved\n")
    other = CheckpointManager(enabled=True, max_snapshots=3)

    def trim():
        (work_dir / "g.txt").write_bytes(b"other session\n")
        other.new_turn()
        return other.ensure_checkpoint(str(work_dir), "other session")

    done = _during_read_back(monkeypatch, trim)
    before = _snapshot(work_dir)
    result = mgr.restore(str(work_dir), target)

    assert done == [True] and len(_listing(mgr, work_dir)) == 3
    assert result["success"], result
    assert (work_dir / "main.py").read_bytes() == b"v3\n"
    assert mgr.restore(str(work_dir), _listing(mgr, work_dir)[0])["success"]
    assert _snapshot(work_dir) == {**before, "g.txt": b"other session\n"}  # the edit made mid-check too


def test_another_sessions_checkpoint_during_the_check_does_not_refuse_a_whole_undo(mgr, work_dir, monkeypatch):
    # The checkpoint added in between holds a damaged file deleted since; the undo does not use it.
    older, _latest = _two_checkpoints(mgr, work_dir)
    (work_dir / "main.py").write_bytes(b"v3 unsaved\n")
    other = CheckpointManager(enabled=True, max_snapshots=50)

    def checkpoint_then_delete():
        _plant_damaged_file(work_dir, "mid.txt", b"only in the other session's checkpoint\n")
        other.new_turn()
        taken = other.ensure_checkpoint(str(work_dir), "other session")
        (work_dir / "mid.txt").unlink()
        return taken

    done = _during_read_back(monkeypatch, checkpoint_then_delete)
    before = _snapshot(work_dir)
    result = mgr.restore(str(work_dir), older)

    assert done == [True]
    assert result["success"], result
    _assert_refused_or_recoverable(mgr, work_dir, before, result)
