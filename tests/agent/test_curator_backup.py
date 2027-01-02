"""Tests for agent/curator_backup.py — snapshot + rollback of the skills tree."""

from __future__ import annotations

import errno
import importlib
import io
import json
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def backup_env(monkeypatch, tmp_path):
    """Isolate HERMES_HOME + reload modules so every test starts clean."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "skills").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    # Reload so get_hermes_home picks up the env var fresh.
    from agent import curator_backup
    importlib.reload(curator_backup)
    return {"home": home, "skills": home / "skills", "cb": curator_backup}


def _write_skill(skills_dir: Path, name: str, body: str = "body") -> Path:
    d = skills_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: t\nversion: 1.0\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return d


# ---------------------------------------------------------------------------
# snapshot_skills
# ---------------------------------------------------------------------------









def test_snapshot_uniquifies_when_same_second(backup_env, monkeypatch):
    """Two snapshots in the same wallclock second must not clobber each
    other. The module appends a counter to the second snapshot's id."""
    cb = backup_env["cb"]
    _write_skill(backup_env["skills"], "alpha")
    frozen = "2026-05-01T12-00-00Z"
    monkeypatch.setattr(cb, "_utc_id", lambda now=None: frozen)
    s1 = cb.snapshot_skills(reason="a")
    s2 = cb.snapshot_skills(reason="b")
    assert s1 is not None and s2 is not None
    assert s1.name == frozen
    assert s2.name == f"{frozen}-01"


def test_snapshot_prunes_to_keep_count(backup_env, monkeypatch):
    cb = backup_env["cb"]
    _write_skill(backup_env["skills"], "alpha")
    monkeypatch.setattr(cb, "get_keep", lambda: 3)

    # Create 5 snapshots with monotonically increasing fake ids
    ids = [f"2026-05-0{i}T00-00-00Z" for i in range(1, 6)]
    for i, fid in enumerate(ids):
        monkeypatch.setattr(cb, "_utc_id", lambda now=None, _f=fid: _f)
        cb.snapshot_skills(reason=f"n{i}")

    remaining = sorted(p.name for p in (backup_env["skills"] / ".curator_backups").iterdir())
    # Newest 3 kept (lex order == date order for this id format)
    assert remaining == ids[2:], f"expected newest 3, got {remaining}"


@pytest.mark.platforms("posix")  # directory fsync is a no-op on Windows
def test_snapshot_is_durable_before_older_snapshots_are_pruned(backup_env, monkeypatch):
    """A crash after the prune must not leave the only surviving snapshot with a zero-tailed archive."""
    cb = backup_env["cb"]
    _write_skill(backup_env["skills"], "alpha")
    backups = backup_env["skills"] / ".curator_backups"
    synced: set[int] = set()
    unsynced_at_prune: list[str] = []
    real_fsync, real_prune = os.fsync, cb._prune_old

    def spy_fsync(fd):
        synced.add(os.fstat(fd).st_ino)
        return real_fsync(fd)

    def spy_prune(*args, **kwargs):
        newest = max(p for p in backups.iterdir() if cb._ID_RE.match(p.name))
        for path in (newest, *newest.iterdir(), backups, backup_env["skills"]):
            if path.stat().st_ino not in synced:
                unsynced_at_prune.append(path.name)
        return real_prune(*args, **kwargs)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(cb, "_prune_old", spy_prune)
    snap = cb.snapshot_skills(reason="durable")

    assert snap is not None
    assert unsynced_at_prune == []


def test_failed_snapshot_sync_prunes_nothing(backup_env, monkeypatch):
    cb = backup_env["cb"]
    _write_skill(backup_env["skills"], "alpha")
    monkeypatch.setattr(cb, "get_keep", lambda: 1)
    monkeypatch.setattr(cb, "_utc_id", lambda now=None: "2026-05-01T00-00-00Z")
    previous = cb.snapshot_skills(reason="previous")
    assert previous is not None

    def failing_fsync(fd):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "fsync", failing_fsync)
    monkeypatch.setattr(cb, "_utc_id", lambda now=None: "2026-05-02T00-00-00Z")
    assert cb.snapshot_skills(reason="unsynced") is None
    assert [p.name for p in (backup_env["skills"] / ".curator_backups").iterdir()] == [previous.name]


# ---------------------------------------------------------------------------
# list_backups / _resolve_backup
# ---------------------------------------------------------------------------









# ---------------------------------------------------------------------------
# rollback
# ---------------------------------------------------------------------------



def test_rollback_is_itself_undoable(backup_env):
    """A rollback creates its own safety snapshot before replacing the
    tree, so the user can undo a mistaken rollback. The safety snapshot
    is a real tarball with reason='pre-rollback to <id>' — it's
    listed by list_backups() just like any other snapshot and can be
    restored the same way."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    _write_skill(skills, "v1")
    cb.snapshot_skills(reason="snapshot-of-v1")

    # Overwrite with a new skill state
    import shutil as _sh
    _sh.rmtree(skills / "v1")
    _write_skill(skills, "v2")

    ok, _, _ = cb.rollback()
    assert ok
    assert (skills / "v1").exists()

    # list_backups should show a safety snapshot tagged "pre-rollback to <target-id>"
    rows = cb.list_backups()
    pre_rollback_entries = [r for r in rows if "pre-rollback" in (r.get("reason") or "")]
    assert len(pre_rollback_entries) >= 1, (
        f"expected a pre-rollback safety snapshot in list_backups(), got: "
        f"{[(r.get('id'), r.get('reason')) for r in rows]}"
    )
    # And the transient staging dir must be gone (it's implementation detail)
    backups_dir = skills / ".curator_backups"
    staging_dirs = [p for p in backups_dir.iterdir() if p.name.startswith(".rollback-")]
    assert staging_dirs == [], (
        f"staging dir should be cleaned up on success, got: {staging_dirs}"
    )


def test_rollback_aborts_when_safety_snapshot_fails(backup_env, monkeypatch):
    """Rollback must not replace live skills without an undo snapshot."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    skill_file = _write_skill(skills, "alpha", body="snapshot state") / "SKILL.md"
    target = cb.snapshot_skills(reason="rollback-target")
    assert target is not None

    skill_file.write_text("current state\n", encoding="utf-8")
    current_bytes = skill_file.read_bytes()
    monkeypatch.setattr(cb, "snapshot_skills", lambda *args, **kwargs: None)

    ok, _msg, restored = cb.rollback(target.name)

    assert not ok
    assert restored is None
    assert skill_file.read_bytes() == current_bytes
    assert not list((skills / ".curator_backups").glob(".rollback-*"))


def test_rollback_no_snapshots_returns_error(backup_env):
    cb = backup_env["cb"]
    ok, _msg, restored = cb.rollback()
    assert not ok
    assert restored is None


def test_rollback_rejects_unsafe_tarball(backup_env, monkeypatch):
    """Tarballs with absolute paths or .. components must be refused even
    if someone crafts a malicious snapshot. Defense in depth — normal
    curator snapshots never produce these."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    _write_skill(skills, "alpha")
    cb.snapshot_skills(reason="legit")

    # Hand-craft a malicious tarball replacing the legit one
    rows = cb.list_backups()
    snap_dir = Path(rows[0]["path"])
    mal = snap_dir / "skills.tar.gz"
    mal.unlink()
    with tarfile.open(mal, "w:gz") as tf:
        evil = tempfile.NamedTemporaryFile(delete=False, suffix=".md")
        evil.write(b"evil")
        evil.close()
        tf.add(evil.name, arcname="../../etc/evil.md")
        os.unlink(evil.name)

    ok, msg, _ = cb.rollback()
    assert not ok
    assert "unsafe" in msg.lower() or "refus" in msg.lower() or "extract" in msg.lower()


@pytest.mark.parametrize("name", ["C:/evil.md", "C:evil.md", "//server/share/evil.md", "\\\\evil.md"])
def test_rollback_rejects_windows_anchored_member(backup_env, monkeypatch, name):
    """A drive, UNC or root-anchored member is absolute on Windows, where the no-filter fallback would join it
    outside skills/, so the member check refuses it on every host."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    _write_skill(skills, "alpha")
    cb.snapshot_skills(reason="legit")
    mal = Path(cb.list_backups()[0]["path"]) / "skills.tar.gz"
    mal.unlink()
    with tarfile.open(mal, "w:gz") as tf:
        member = tarfile.TarInfo(name=name)
        member.size = 4
        tf.addfile(member, io.BytesIO(b"evil"))
    _without_tar_filter(monkeypatch)

    ok, msg, _ = cb.rollback()
    assert not ok
    assert "unsafe path" in msg
    assert (skills / "alpha" / "SKILL.md").exists()


def _without_tar_filter(monkeypatch):
    """Make extractall behave like Python 3.11.0-3.11.3, which has no ``filter`` kwarg."""
    real_extractall = tarfile.TarFile.extractall

    def extractall(self, path=".", members=None, *, numeric_owner=False, **kwargs):
        if "filter" in kwargs:
            raise TypeError("extractall() got an unexpected keyword argument 'filter'")
        return real_extractall(self, path, members, numeric_owner=numeric_owner, filter="fully_trusted")

    monkeypatch.setattr(tarfile.TarFile, "extractall", extractall)


@pytest.mark.parametrize("link_type", [tarfile.SYMTYPE, tarfile.LNKTYPE])
def test_rollback_fallback_without_tar_filter_rejects_links(backup_env, monkeypatch, tmp_path, link_type):
    """The no-filter fallback must not write through a link member to outside skills/ (#23794)."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    _write_skill(skills, "alpha")
    cb.snapshot_skills(reason="legit")
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.md"
    victim.write_text("safe", encoding="utf-8")

    mal = Path(cb.list_backups()[0]["path"]) / "skills.tar.gz"
    mal.unlink()
    with tarfile.open(mal, "w:gz") as tf:
        link = tarfile.TarInfo(name="evil")
        link.type = link_type
        link.linkname = str(outside) if link_type == tarfile.SYMTYPE else str(victim)
        tf.addfile(link)
        payload = b"pwned"
        f = tarfile.TarInfo(name="evil/victim.md" if link_type == tarfile.SYMTYPE else "evil")
        f.size = len(payload)
        tf.addfile(f, io.BytesIO(payload))
    _without_tar_filter(monkeypatch)

    ok, msg, _ = cb.rollback()
    assert not ok
    assert "refusing" in msg
    assert victim.read_text(encoding="utf-8") == "safe"
    assert not os.path.lexists(skills / "evil")
    assert (skills / "alpha" / "SKILL.md").exists()


def test_rollback_fallback_without_tar_filter_restores_regular_snapshot(backup_env, monkeypatch):
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    _write_skill(skills, "alpha", body="original")
    cb.snapshot_skills(reason="legit")
    (skills / "alpha" / "SKILL.md").write_text("changed", encoding="utf-8")
    _without_tar_filter(monkeypatch)

    ok, msg, _ = cb.rollback()
    assert ok, msg
    assert "original" in (skills / "alpha" / "SKILL.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Integration with run_curator_review
# ---------------------------------------------------------------------------

def test_real_run_takes_pre_snapshot(backup_env, monkeypatch):
    """A real (non-dry) curator pass must snapshot the tree before calling
    apply_automatic_transitions. This is the safety net #18373 asked for."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    _write_skill(skills, "alpha")

    # Reload curator module against the freshly-env'd hermes_constants
    from agent import curator
    importlib.reload(curator)

    # Stub out LLM review and auto transitions — we only care about the
    # snapshot side-effect.
    monkeypatch.setattr(
        curator, "_run_llm_review",
        lambda p: {"final": "", "summary": "s", "model": "", "provider": "",
                   "tool_calls": [], "error": None},
    )
    monkeypatch.setattr(
        curator, "apply_automatic_transitions",
        lambda now=None: {"checked": 1, "marked_stale": 0, "archived": 0, "reactivated": 0},
    )

    # Only the consolidation pass rewrites content in place, so only it snapshots first.
    curator.run_curator_review(synchronous=True, consolidate=True)
    rows = cb.list_backups()
    assert any(r.get("reason") == "pre-curator-run" for r in rows), (
        f"expected a pre-curator-run snapshot, got {[r.get('reason') for r in rows]}"
    )




# ---------------------------------------------------------------------------
# cron-jobs backup + rollback (the part issue #18671's follow-up adds)
# ---------------------------------------------------------------------------


def _write_cron_jobs(home: Path, jobs: list) -> Path:
    """Write a synthetic cron/jobs.json under HERMES_HOME. Returns the path.
    Mirrors cron.jobs.save_jobs() wrapper shape: `{"jobs": [...], "updated_at": ...}`.
    """
    cron_dir = home / "cron"
    cron_dir.mkdir(parents=True, exist_ok=True)
    path = cron_dir / "jobs.json"
    path.write_text(
        json.dumps({"jobs": jobs, "updated_at": "2026-05-01T00:00:00Z"}, indent=2),
        encoding="utf-8",
    )
    return path


def _reload_cron_jobs(home: Path):
    """Reload cron.jobs so its module-level HERMES_DIR picks up the tmp HOME."""
    if "cron.jobs" in sys.modules:
        import cron.jobs as _cj
        importlib.reload(_cj)
    else:
        import cron.jobs as _cj
    import cron.jobs as cj
    return cj








def test_snapshot_cron_jobs_utf8_bom_counted_and_backup_bomless(backup_env):
    """A UTF-8 BOM on jobs.json (Windows editors) must not break the job
    count, and the snapshot copy is written BOM-less so rollback restores a
    file cron/jobs.load_jobs can read."""
    cb = backup_env["cb"]
    _write_skill(backup_env["skills"], "alpha")
    cron_dir = backup_env["home"] / "cron"
    cron_dir.mkdir()
    payload = json.dumps({"jobs": [{"id": "job-a"}, {"id": "job-b"}]})
    (cron_dir / "jobs.json").write_bytes(b"\xef\xbb\xbf" + payload.encode())

    snap = cb.snapshot_skills(reason="test")
    assert snap is not None

    mf = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
    assert mf["cron_jobs"]["backed_up"] is True
    assert mf["cron_jobs"]["jobs_count"] == 2
    assert "parse_warning" not in mf["cron_jobs"]

    # Backup copy is decoded text — no BOM survives into the snapshot.
    backup_bytes = (snap / cb.CRON_JOBS_FILENAME).read_bytes()
    assert not backup_bytes.startswith(b"\xef\xbb\xbf")
    assert json.loads(backup_bytes) == json.loads(payload)


def test_rollback_restores_cron_skill_links(backup_env):
    """End-to-end: snapshot with job [alpha,beta], curator-style in-place
    rewrite to [umbrella], then rollback → skills restored to [alpha,beta]."""
    cb = backup_env["cb"]
    home = backup_env["home"]
    _write_skill(backup_env["skills"], "alpha")
    _write_skill(backup_env["skills"], "beta")
    _write_skill(backup_env["skills"], "umbrella")

    cj = _reload_cron_jobs(home)
    cj.create_job(name="weekly", prompt="p", schedule="every 7d",
                  skills=["alpha", "beta"])

    snap = cb.snapshot_skills(reason="pre-curator-run")
    assert snap is not None

    # Simulate the curator's in-place cron rewrite after consolidation
    cj.rewrite_skill_refs(
        consolidated={"alpha": "umbrella", "beta": "umbrella"},
        pruned=[],
    )
    live_after_curator = cj.load_jobs()
    assert live_after_curator[0]["skills"] == ["umbrella"]

    # Now roll back
    ok, msg, _ = cb.rollback(backup_id=snap.name)
    assert ok, msg

    live_after_rollback = cj.load_jobs()
    # skills restored; legacy `skill` mirror follows first element
    assert live_after_rollback[0]["skills"] == ["alpha", "beta"]






def test_rollback_leaves_new_jobs_untouched(backup_env):
    """Jobs created AFTER the snapshot must pass through rollback unchanged."""
    cb = backup_env["cb"]
    home = backup_env["home"]
    _write_skill(backup_env["skills"], "alpha")
    _write_cron_jobs(home, [
        {"id": "original", "name": "o", "schedule": "every 1h", "skills": ["alpha"]},
    ])
    snap = cb.snapshot_skills(reason="pre-curator-run")

    cj = _reload_cron_jobs(home)
    jobs = cj.load_jobs()
    jobs.append({"id": "new-after-snapshot", "name": "new",
                 "schedule": "every 15m", "skills": ["brand-new-skill"]})
    cj.save_jobs(jobs)

    ok, _, _ = cb.rollback(backup_id=snap.name)
    assert ok

    live = cj.load_jobs()
    by_id = {j["id"]: j for j in live}
    assert "new-after-snapshot" in by_id
    # New job's fields completely preserved
    assert by_id["new-after-snapshot"]["skills"] == ["brand-new-skill"]
    assert by_id["new-after-snapshot"]["schedule"] == "every 15m"




def test_restore_cron_skill_links_standalone(backup_env):
    """Unit-level test on _restore_cron_skill_links without the full rollback.
    Verifies the report structure carefully."""
    cb = backup_env["cb"]
    home = backup_env["home"]

    # Prime a snapshot dir manually with cron-jobs.json
    backups_dir = home / "skills" / ".curator_backups" / "fake-id"
    backups_dir.mkdir(parents=True)
    (backups_dir / cb.CRON_JOBS_FILENAME).write_text(json.dumps([
        {"id": "job-1", "name": "one", "skills": ["narrow-a", "narrow-b"]},
        {"id": "job-2", "name": "two", "skill": "legacy-single"},
        {"id": "job-gone", "name": "deleted", "skills": ["whatever"]},
    ]), encoding="utf-8")

    # Live jobs: job-1 got rewritten, job-2 unchanged, job-gone deleted
    _write_cron_jobs(home, [
        {"id": "job-1", "name": "one", "skills": ["umbrella"], "schedule": "every 1h"},
        {"id": "job-2", "name": "two", "skill": "legacy-single", "schedule": "every 1h"},
        {"id": "job-new", "name": "new", "skills": ["x"], "schedule": "every 1h"},
    ])
    _reload_cron_jobs(home)

    report = cb._restore_cron_skill_links(backups_dir)
    assert report["attempted"] is True
    assert report["error"] is None
    assert report["unchanged"] == 1  # job-2 matched
    assert len(report["restored"]) == 1  # job-1 got restored
    assert report["restored"][0]["job_id"] == "job-1"
    assert report["restored"][0]["to"]["skills"] == ["narrow-a", "narrow-b"]
    assert len(report["skipped_missing"]) == 1
    assert report["skipped_missing"][0]["job_id"] == "job-gone"


# ---------------------------------------------------------------------------
# A failed extract must leave the skills tree exactly as it was found
# ---------------------------------------------------------------------------

def test_rollback_recovers_cleanly_from_a_partial_extract(backup_env, monkeypatch):
    """An extract that dies part-way must restore the original tree exactly.

    ``shutil.move`` moves *into* an existing directory rather than replacing
    it, so debris from a half-finished extract buried the user's own skill one
    level deeper (``skills/alpha/alpha/``) while rollback still reported
    "state restored".
    """
    cb = backup_env["cb"]
    skills = backup_env["skills"]

    _write_skill(skills, "alpha", body="snapshot copy")
    assert cb.snapshot_skills(reason="before") is not None

    # Diverge from the snapshot so a real restore would be observable.
    _write_skill(skills, "alpha", body="current copy")
    _write_skill(skills, "beta", body="current only")

    real_open = tarfile.open

    class _DiesMidExtract:
        """Writes part of the archive, then fails like a full disk would."""

        def __init__(self, inner):
            self._inner = inner

        def getmembers(self):
            return self._inner.getmembers()

        def extractall(self, path, *args, **kwargs):
            partial = Path(path) / "alpha"
            partial.mkdir(parents=True, exist_ok=True)
            (partial / "SKILL.md").write_text("half written", encoding="utf-8")
            (Path(path) / "gamma").mkdir(parents=True, exist_ok=True)
            raise OSError(28, "No space left on device")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._inner.close()
            return False

    def _open(name, mode="r", *args, **kwargs):
        # Only the rollback's read is intercepted; the pre-rollback safety
        # snapshot opens for write and must keep working.
        handle = real_open(name, mode, *args, **kwargs)
        return _DiesMidExtract(handle) if mode.startswith("r") else handle

    monkeypatch.setattr(cb.tarfile, "open", _open)

    ok, _msg, _ = cb.rollback()
    assert not ok

    assert not (skills / "alpha" / "alpha").exists(), \
        "staged skill was nested, not restored"
    present = sorted(
        p.name for p in skills.iterdir() if p.name not in cb._EXCLUDE_TOP_LEVEL
    )
    assert present == ["alpha", "beta"], f"tree not restored: {present}"
    assert "current copy" in (skills / "alpha" / "SKILL.md").read_text(encoding="utf-8")
    assert "current only" in (skills / "beta" / "SKILL.md").read_text(encoding="utf-8")


def test_snapshot_excludes_git_and_curator_backups_and_hub(backup_env):
    """Tar snapshots must exclude .git, .curator_backups, and .hub (top-level and nested)."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]

    # Top-level excluded structures
    (skills / ".git").mkdir()
    (skills / ".git" / "config").write_text("[core]\nrepositoryformatversion = 0\n", encoding="utf-8")
    (skills / ".hub").mkdir()
    (skills / ".hub" / "lock.json").write_text("{}", encoding="utf-8")

    # Regular skill with nested .git
    _write_skill(skills, "alpha", body="alpha body")
    nested_git = skills / "alpha" / ".git"
    nested_git.mkdir()
    (nested_git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    snap_dir = cb.snapshot_skills(reason="test-exclude-git")
    assert snap_dir is not None

    archive = snap_dir / "skills.tar.gz"
    assert archive.exists()

    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getnames()

    # Ensure no member contains .git, .curator_backups, or .hub
    for name in members:
        parts = Path(name).parts
        assert ".git" not in parts, f".git found in archive: {name}"
        assert ".curator_backups" not in parts, f".curator_backups found in archive: {name}"
        assert ".hub" not in parts, f".hub found in archive: {name}"

    assert "alpha/SKILL.md" in members


def test_snapshot_and_rollback_leave_ledger_and_archive_alone(backup_env):
    """The audit ledger and ``.archive/`` are never rolled into a snapshot (every archive step
    gunzips the newest snapshot in full, and both grow without bound) and never rewound by a
    rollback (an older copy of either loses entries / archived skills)."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    _write_skill(skills, "alpha", body="v1")
    (skills / ".curator_ledger.jsonl").write_text('{"id": "old"}\n', encoding="utf-8")
    (skills / ".archive").mkdir()
    _write_skill(skills / ".archive", "pruned", body="archived body")

    snap_dir = cb.snapshot_skills(reason="snap-v1")
    with tarfile.open(snap_dir / "skills.tar.gz", "r:gz") as tf:
        members = tf.getnames()
    assert "alpha/SKILL.md" in members
    assert not any(Path(n).parts[0] in {".archive", ".curator_ledger.jsonl"} for n in members), members

    # State moves on after the snapshot; rollback restores alpha but must not touch either.
    (skills / ".curator_ledger.jsonl").write_text('{"id": "old"}\n{"id": "new"}\n', encoding="utf-8")
    _write_skill(skills / ".archive", "pruned-later", body="archived later")
    ok, msg, _ = cb.rollback(snap_dir.name)
    assert ok, msg
    assert (skills / ".curator_ledger.jsonl").read_text(encoding="utf-8").count("\n") == 2
    assert (skills / ".archive" / "pruned-later" / "SKILL.md").exists()


def test_snapshot_skips_nested_venv_and_rollback_carries_it_back(backup_env):
    """A regeneratable dir inside a skill (venv, node_modules) is never tarred — one torch venv made
    every snapshot 349 MB (#107539) — and rollback moves the live copy back rather than dropping it.
    A plain FILE named ``venv`` is skill content and stays in."""
    cb, skills = backup_env["cb"], backup_env["skills"]
    _write_skill(skills, "alpha", body="v1")
    (skills / "alpha" / "venv" / "lib").mkdir(parents=True)
    (skills / "alpha" / "venv" / "lib" / "big.so").write_bytes(b"x" * 4096)
    (skills / "alpha" / "scripts").mkdir()
    (skills / "alpha" / "scripts" / "venv").write_text("#!/bin/sh\n", encoding="utf-8")

    snap_dir = cb.snapshot_skills(reason="snap-v1")
    with tarfile.open(snap_dir / "skills.tar.gz", "r:gz") as tf:
        members = set(tf.getnames())
    assert "alpha/scripts/venv" in members
    assert not any(n.startswith("alpha/venv") for n in members), members

    _write_skill(skills, "alpha", body="v2")
    ok, msg, _ = cb.rollback(snap_dir.name)
    assert ok, msg
    assert "v1" in (skills / "alpha" / "SKILL.md").read_text(encoding="utf-8")
    assert (skills / "alpha" / "venv" / "lib" / "big.so").exists(), "live venv carried back after rollback"


def test_rollback_preserves_top_level_git(backup_env):
    """Rollback must preserve repository .git metadata untouched in the skills root."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]

    git_dir = skills / ".git"
    git_dir.mkdir()
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    _write_skill(skills, "alpha", body="v1")

    snap_dir = cb.snapshot_skills(reason="snap-v1")
    assert snap_dir is not None

    # Mutate skills tree and git metadata
    _write_skill(skills, "alpha", body="v2")
    _write_skill(skills, "beta", body="new")
    (git_dir / "HEAD").write_text("ref: refs/heads/feature\n", encoding="utf-8")

    ok, msg, _ = cb.rollback(backup_id=snap_dir.name)
    assert ok, f"rollback failed: {msg}"

    assert (skills / "alpha" / "SKILL.md").read_text(encoding="utf-8").find("v1") != -1
    assert not (skills / "beta").exists()
    assert (git_dir / "HEAD").exists()
    assert (git_dir / "HEAD").read_text(encoding="utf-8") == "ref: refs/heads/feature\n"



def test_rollback_preserves_nested_git_inside_skill(backup_env):
    """A skill that is itself a git checkout keeps its .git across rollback:
    the snapshot excludes it, so rollback must carry it over from the live tree."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]

    _write_skill(skills, "alpha", body="v1")
    nested_git = skills / "alpha" / ".git"
    nested_git.mkdir()
    (nested_git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    snap_dir = cb.snapshot_skills(reason="snap-v1")
    assert snap_dir is not None

    _write_skill(skills, "alpha", body="v2")
    (nested_git / "HEAD").write_text("ref: refs/heads/feature\n", encoding="utf-8")

    ok, msg, _ = cb.rollback(backup_id=snap_dir.name)
    assert ok, f"rollback failed: {msg}"
    assert "v1" in (skills / "alpha" / "SKILL.md").read_text(encoding="utf-8")
    # Live .git state (post-snapshot) is what survives — it was never archived.
    assert (nested_git / "HEAD").read_text(encoding="utf-8") == "ref: refs/heads/feature\n"
    staging = list((skills / ".curator_backups").glob(".rollback-*"))
    assert staging == [], f"staging dir left behind: {staging}"


def test_rollback_preserves_nested_git_file_pointer(backup_env):
    """Submodule / worktree checkouts use a ``.git`` FILE (gitdir: pointer);
    it must be carried across rollback like the dir form."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]

    _write_skill(skills, "alpha", body="v1")
    git_ptr = skills / "alpha" / ".git"
    git_ptr.write_text("gitdir: ../../.git/modules/alpha\n", encoding="utf-8")

    snap_dir = cb.snapshot_skills(reason="snap-v1")
    assert snap_dir is not None
    with tarfile.open(snap_dir / "skills.tar.gz", "r:gz") as tf:
        assert "alpha/.git" not in tf.getnames()

    _write_skill(skills, "alpha", body="v2")
    ok, msg, _ = cb.rollback(backup_id=snap_dir.name)
    assert ok, f"rollback failed: {msg}"
    assert "v1" in (skills / "alpha" / "SKILL.md").read_text(encoding="utf-8")
    assert git_ptr.is_file()
    assert git_ptr.read_text(encoding="utf-8").startswith("gitdir:")


# ---------------------------------------------------------------------------
# Windows directory junctions during snapshot creation (#179811)
# ---------------------------------------------------------------------------


def _mklink_junction(link: Path, target: Path) -> None:
    """Create a real NTFS directory junction using cmd.exe mklink /J."""
    cmd = str(Path(os.environ["SystemRoot"]) / "System32" / "cmd.exe")
    result = subprocess.run(
        [cmd, "/d", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.platforms("windows")
def test_snapshot_skips_top_level_dangling_windows_junction(backup_env, tmp_path, caplog, capsys):
    """A top-level dangling Windows junction must not abort the snapshot; readable skills
    are archived byte-identically and the skipped junction is reported (#179811)."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    demo_file = _write_skill(skills, "demo", body="demo skill content") / "SKILL.md"
    expected_bytes = demo_file.read_bytes()

    target = tmp_path / "target"
    target.mkdir()
    dangling = skills / "dangling"
    _mklink_junction(dangling, target)
    moved = tmp_path / "moved"
    target.rename(moved)

    try:
        with caplog.at_level(logging.WARNING, logger="agent.curator_backup"):
            snap = cb.snapshot_skills(reason="manual")

        assert snap is not None
        archive = snap / "skills.tar.gz"
        assert archive.exists()

        with tarfile.open(archive, "r:gz") as tf:
            names = tf.getnames()
            assert "demo/SKILL.md" in names
            assert "dangling" not in names
            extracted = tf.extractfile("demo/SKILL.md")
            assert extracted is not None
            assert extracted.read() == expected_bytes

        manifest = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["skill_files"] == 1
        assert len(manifest["skipped_junctions"]) == 1
        entry = manifest["skipped_junctions"][0]
        assert entry["path"] == "dangling"
        assert entry["reason"] == "dangling_junction"
        assert "target" in entry and entry["target"].endswith("target")

        warning = cb.format_skipped_junctions_warning(snap)
        assert warning is not None
        assert "dangling" in warning
        assert "not covered by restore" in warning
        assert any("dangling" in rec.message and rec.levelno == logging.WARNING for rec in caplog.records)

        from hermes_cli import curator as curator_cli

        rc = curator_cli._cmd_backup(SimpleNamespace(reason="manual"))
        assert rc == 0
        out = capsys.readouterr().out
        assert "snapshot created" in out
        assert "dangling" in out
        assert "not covered by restore" in out
    finally:
        if os.path.lexists(dangling):
            dangling.rmdir()


@pytest.mark.platforms("windows")
def test_snapshot_skips_nested_dangling_windows_junction(backup_env, tmp_path, caplog):
    """A dangling Windows junction nested inside a skill directory is skipped and reported
    while sibling files in the same skill are still archived (#179811)."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    demo_dir = _write_skill(skills, "demo", body="nested case")
    sibling = demo_dir / "notes.txt"
    sibling.write_text("keep me\n", encoding="utf-8")
    expected_notes = sibling.read_bytes()

    target = tmp_path / "nested_target"
    target.mkdir()
    nested_dangling = demo_dir / "broken_sub"
    _mklink_junction(nested_dangling, target)
    target.rename(tmp_path / "nested_moved")

    try:
        with caplog.at_level(logging.WARNING, logger="agent.curator_backup"):
            snap = cb.snapshot_skills(reason="manual")

        assert snap is not None
        with tarfile.open(snap / "skills.tar.gz", "r:gz") as tf:
            names = tf.getnames()
            assert "demo/SKILL.md" in names
            assert "demo/notes.txt" in names
            assert "demo/broken_sub" not in names
            notes_member = tf.extractfile("demo/notes.txt")
            assert notes_member is not None
            assert notes_member.read() == expected_notes

        manifest = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["skipped_junctions"] == [
            {
                "path": "demo/broken_sub",
                "reason": "dangling_junction",
                "target": manifest["skipped_junctions"][0]["target"],
            }
        ]
        assert any("demo/broken_sub" in rec.message and rec.levelno == logging.WARNING for rec in caplog.records)
    finally:
        if os.path.lexists(nested_dangling):
            nested_dangling.rmdir()


@pytest.mark.platforms("windows")
def test_snapshot_preserves_valid_windows_junction(backup_env, tmp_path):
    """A valid Windows junction whose target exists continues to be archived normally."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    _write_skill(skills, "demo", body="plain skill")

    target = tmp_path / "live_target"
    target.mkdir()
    expected_bytes = b"---\nname: linked\ndescription: t\nversion: 1.0\n---\n\nlinked body\n"
    (target / "SKILL.md").write_bytes(expected_bytes)

    linked = skills / "linked"
    _mklink_junction(linked, target)
    try:
        snap = cb.snapshot_skills(reason="manual")
        assert snap is not None
        with tarfile.open(snap / "skills.tar.gz", "r:gz") as tf:
            names = tf.getnames()
            assert "demo/SKILL.md" in names
            assert "linked/SKILL.md" in names
            extracted = tf.extractfile("linked/SKILL.md")
            assert extracted is not None
            assert extracted.read() == expected_bytes

        manifest = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
        assert "skipped_junctions" not in manifest
        assert cb.format_skipped_junctions_warning(snap) is None
    finally:
        if os.path.lexists(linked):
            linked.rmdir()


def test_snapshot_still_fails_on_unrelated_io_error(backup_env, monkeypatch):
    """Unrelated I/O errors during tar enumeration must still abort the snapshot and clean up."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    _write_skill(skills, "demo", body="good")
    broken_dir = _write_skill(skills, "unreadable", body="blocked")

    real_listdir = os.listdir
    broken_key = os.path.normcase(os.path.abspath(str(broken_dir)))

    def failing_listdir(path="."):
        if os.path.normcase(os.path.abspath(os.fspath(path))) == broken_key:
            raise PermissionError(errno.EACCES, "Access is denied", os.fspath(path))
        return real_listdir(path)

    monkeypatch.setattr(os, "listdir", failing_listdir)

    snap = cb.snapshot_skills(reason="manual")
    assert snap is None
    assert cb.list_backups() == []


@pytest.mark.platforms("windows")
def test_snapshot_does_not_swallow_unrelated_io_error_on_junction(backup_env, tmp_path, monkeypatch):
    """A permission or I/O error on an existing junction must not be misclassified as dangling."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    _write_skill(skills, "demo", body="good")

    target = tmp_path / "live_target"
    target.mkdir()
    linked = skills / "linked"
    _mklink_junction(linked, target)

    real_stat = os.stat
    real_listdir = os.listdir
    linked_key = os.path.normcase(os.path.abspath(str(linked)))

    def failing_stat(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(os.fspath(path))) == linked_key:
            raise PermissionError(errno.EACCES, "Access is denied", os.fspath(path), 5)
        return real_stat(path, *args, **kwargs)

    def failing_listdir(path="."):
        if os.path.normcase(os.path.abspath(os.fspath(path))) == linked_key:
            raise PermissionError(errno.EACCES, "Access is denied", os.fspath(path), 5)
        return real_listdir(path)

    try:
        monkeypatch.setattr(os, "stat", failing_stat)
        monkeypatch.setattr(os, "listdir", failing_listdir)
        snap = cb.snapshot_skills(reason="manual")
        assert snap is None
        assert cb.list_backups() == []
    finally:
        if os.path.lexists(linked):
            linked.rmdir()


@pytest.mark.platforms("windows")
def test_snapshot_skips_untrusted_winerror_448_junction(backup_env, tmp_path, monkeypatch, caplog, capsys):
    """A junction Windows refuses to follow (WinError 448 ERROR_UNTRUSTED_MOUNT_POINT) is skipped
    and reported like a dangling junction instead of aborting the backup (#179811)."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    demo_file = _write_skill(skills, "demo", body="readable skill") / "SKILL.md"
    expected_bytes = demo_file.read_bytes()

    target = tmp_path / "untrusted_target"
    target.mkdir()
    (target / "SKILL.md").write_text("hidden\n", encoding="utf-8")
    untrusted = skills / "untrusted"
    _mklink_junction(untrusted, target)

    real_stat = os.stat
    real_readlink = os.readlink
    untrusted_key = os.path.normcase(os.path.abspath(str(untrusted)))

    def refusing_stat(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(os.fspath(path))) == untrusted_key:
            raise OSError(errno.EINVAL, "An untrusted mount point was encountered", os.fspath(path), 448)
        return real_stat(path, *args, **kwargs)

    def refusing_readlink(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(os.fspath(path))) == untrusted_key:
            raise OSError(errno.EINVAL, "An untrusted mount point was encountered", os.fspath(path), 448)
        return real_readlink(path, *args, **kwargs)

    try:
        monkeypatch.setattr(os, "stat", refusing_stat)
        monkeypatch.setattr(os, "readlink", refusing_readlink)
        with caplog.at_level(logging.WARNING, logger="agent.curator_backup"):
            snap = cb.snapshot_skills(reason="manual")

        assert snap is not None
        with tarfile.open(snap / "skills.tar.gz", "r:gz") as tf:
            names = tf.getnames()
            assert "demo/SKILL.md" in names
            assert "untrusted" not in names
            extracted = tf.extractfile("demo/SKILL.md")
            assert extracted is not None
            assert extracted.read() == expected_bytes

        manifest = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["skipped_junctions"] == [{"path": "untrusted", "reason": "untrusted_junction"}]
        warning = cb.format_skipped_junctions_warning(snap)
        assert warning is not None
        assert "unfollowable junction(s)" in warning
        assert "untrusted" in warning
        assert any(
            "WinError 448" in rec.message and "untrusted" in rec.message and rec.levelno == logging.WARNING
            for rec in caplog.records
        )

        from hermes_cli import curator as curator_cli

        rc = curator_cli._cmd_backup(SimpleNamespace(reason="manual"))
        assert rc == 0
        out = capsys.readouterr().out
        assert "snapshot created" in out
        assert "untrusted" in out
    finally:
        if os.path.lexists(untrusted):
            untrusted.rmdir()


@pytest.mark.platforms("windows")
def test_rollback_preserves_skipped_top_level_and_nested_junctions(backup_env, tmp_path, monkeypatch):
    """Rollback must carry skipped junctions back from staging instead of deleting them,
    both while still dangling, when rolling back to the safety snapshot, and after their
    targets are reconnected (#179811)."""
    from pm.filesystem import is_junction

    cb = backup_env["cb"]
    monkeypatch.setattr(cb, "get_keep", lambda: 5)
    skills = backup_env["skills"]
    demo_dir = _write_skill(skills, "demo", body="v1 body")

    top_target = tmp_path / "top_target"
    top_target.mkdir()
    (top_target / "SKILL.md").write_text("reconnected top\n", encoding="utf-8")
    top_moved = tmp_path / "top_moved"

    sub_target = tmp_path / "sub_target"
    sub_target.mkdir()
    (sub_target / "data.txt").write_text("reconnected sub\n", encoding="utf-8")
    sub_moved = tmp_path / "sub_moved"

    top_j = skills / "top_j"
    sub_j = demo_dir / "sub_j"
    _mklink_junction(top_j, top_target)
    _mklink_junction(sub_j, sub_target)
    top_target.rename(top_moved)
    sub_target.rename(sub_moved)

    try:
        snap1 = cb.snapshot_skills(reason="v1")
        assert snap1 is not None

        _write_skill(skills, "demo", body="v2 body")

        # 1. Rollback while both junctions are still dangling.
        ok, msg, _ = cb.rollback(snap1.name)
        assert ok, msg
        assert "v1 body" in (demo_dir / "SKILL.md").read_text(encoding="utf-8")
        assert is_junction(top_j)
        assert is_junction(sub_j)
        assert not list((skills / ".curator_backups").glob(".rollback-*"))

        # 2. Undo the rollback via the pre-rollback safety snapshot; junctions must survive.
        safety_rows = [r for r in cb.list_backups() if "pre-rollback" in (r.get("reason") or "")]
        assert safety_rows
        ok2, msg2, _ = cb.rollback(safety_rows[0]["id"])
        assert ok2, msg2
        assert "v2 body" in (demo_dir / "SKILL.md").read_text(encoding="utf-8")
        assert is_junction(top_j)
        assert is_junction(sub_j)

        # 3. Reconnect both junction targets, edit demo, and roll back to snap1 (which skipped them).
        top_moved.rename(top_target)
        sub_moved.rename(sub_target)
        _write_skill(skills, "demo", body="v3 body")

        ok3, msg3, _ = cb.rollback(snap1.name)
        assert ok3, msg3
        assert "v1 body" in (demo_dir / "SKILL.md").read_text(encoding="utf-8")
        assert is_junction(top_j)
        assert is_junction(sub_j)
        assert (top_j / "SKILL.md").read_text(encoding="utf-8") == "reconnected top\n"
        assert (sub_j / "data.txt").read_text(encoding="utf-8") == "reconnected sub\n"
    finally:
        for link in (sub_j, top_j):
            if os.path.lexists(link):
                link.rmdir()


@pytest.mark.platforms("windows")
def test_rollback_retains_staging_when_skipped_junction_restore_fails(backup_env, tmp_path, monkeypatch):
    """If moving a skipped junction back out of staging fails, rollback retains the staging dir
    and reports the unrestored junction instead of silently deleting it."""
    cb = backup_env["cb"]
    skills = backup_env["skills"]
    _write_skill(skills, "demo", body="v1")

    target = tmp_path / "target"
    target.mkdir()
    dangling = skills / "dangling"
    _mklink_junction(dangling, target)
    target.rename(tmp_path / "moved")

    try:
        snap1 = cb.snapshot_skills(reason="v1")
        assert snap1 is not None
        _write_skill(skills, "demo", body="v2")

        real_rename = os.rename

        def fail_junction_rename(src, dst, *args, **kwargs):
            if Path(src).name == "dangling" and Path(dst).parent == skills:
                raise PermissionError(errno.EACCES, "injected junction restore failure", os.fspath(src))
            return real_rename(src, dst, *args, **kwargs)

        monkeypatch.setattr(os, "rename", fail_junction_rename)
        ok, msg, restored = cb.rollback(snap1.name)
        assert not ok
        assert restored is None
        assert "could not restore dangling" in msg
        retained = list((skills / ".curator_backups").glob(".rollback-unrestored-*"))
        assert len(retained) == 1
        assert os.path.lexists(retained[0] / "dangling")
    finally:
        if os.path.lexists(dangling):
            dangling.rmdir()
        for kept in (skills / ".curator_backups").glob(".rollback-unrestored-*"):
            if os.path.lexists(kept / "dangling"):
                (kept / "dangling").rmdir()


def test_rollback_ignores_unsafe_skipped_junction_manifest_paths(backup_env):
    """Malformed or path-traversal entries in manifest skipped_junctions must be ignored
    safely without touching paths outside skills/."""
    cb = backup_env["cb"]
    home = backup_env["home"]
    skills = backup_env["skills"]
    _write_skill(skills, "demo", body="v1")

    outside = home / "escape"
    outside.write_text("untouched\n", encoding="utf-8")

    snap1 = cb.snapshot_skills(reason="v1")
    assert snap1 is not None

    manifest_path = snap1 / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["skipped_junctions"] = [
        {"path": "../escape", "reason": "dangling_junction"},
        {"path": "/abs/path", "reason": "dangling_junction"},
        {"path": "C:/evil", "reason": "dangling_junction"},
        {"path": "\\\\server\\share\\x", "reason": "dangling_junction"},
        {"path": "demo/../../escape", "reason": "dangling_junction"},
        {"path": ".git", "reason": "dangling_junction"},
        {"path": "bad\x00name", "reason": "dangling_junction"},
        {"path": "", "reason": "dangling_junction"},
        "not-a-dict",
    ]
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _write_skill(skills, "demo", body="v2")
    ok, msg, _ = cb.rollback(snap1.name)
    assert ok, msg
    assert "v1" in (skills / "demo" / "SKILL.md").read_text(encoding="utf-8")
    assert outside.read_text(encoding="utf-8") == "untouched\n"
    assert not os.path.lexists(skills / "escape")
