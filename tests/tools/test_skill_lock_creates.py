"""Prospective skill-folder locks span the entire batch, including rollback."""

import errno
import hashlib
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from threading import Event

import pytest

from tools import skill_manager_batch as batch
from tools import skill_manager_tool as smt

_NAME = "shared-skill"
_SKILL = "---\nname: shared-skill\ndescription: A shared skill.\n---\n\n# Shared\n\nOriginal step.\n"
_CREATE = {"action": "create", "name": _NAME, "content": _SKILL, "category": "team"}
_PATCH = {"action": "patch", "name": _NAME, "old_string": "Original step.", "new_string": "Other profile's edit."}
_FAIL = {**_PATCH, "old_string": "Not in the file."}


@pytest.fixture
def shared(tmp_path, monkeypatch):
    root, creation = tmp_path / "install", tmp_path / "shared"
    creation.mkdir()
    a, b = (root / "profiles" / name for name in ("a", "b"))
    for home in (a, b):
        (home / "skills").mkdir(parents=True)
        (home / "config.yaml").write_text(
            f"skills:\n  write_approval: false\n  create_dir: {json.dumps(str(creation))}\n",
            encoding="utf-8",
        )
    monkeypatch.setenv("HERMES_HOME", str(a))
    directory = creation / "team" / _NAME
    folder_key = os.path.normcase(os.path.realpath(directory)).encode()
    target_lock = root / "skills" / ".locks" / "targets" / (hashlib.sha256(folder_key).hexdigest() + ".lock")
    name_lock = a / "skills" / ".locks" / (hashlib.sha256(_NAME.encode()).hexdigest() + ".lock")
    return b, directory, target_lock, name_lock


def _call(op, *, atomic):
    try:
        if atomic:
            return json.loads(smt.skill_manage(action="", name="", operations=[op]))
        return json.loads(smt.skill_manage(**op))
    except OSError as exc:
        return {"raised": str(exc)}


@pytest.mark.parametrize("atomic", [False, True], ids=["single", "batch"])
@pytest.mark.parametrize("which", ["target", "name", "nested-name"])
def test_required_skill_lock_failure_is_a_refusal(shared, monkeypatch, atomic, which):
    _, directory, target_lock, name_lock = shared
    directory.mkdir(parents=True)
    md = directory / "SKILL.md"
    md.write_text(_SKILL, encoding="utf-8")
    bad_lock = target_lock if which == "target" else name_lock
    bad_lock.mkdir(parents=True)  # exists, but cannot be opened as a file even by root
    snapshots = []
    real_snapshot = batch._snapshot_skills

    def observed_snapshot(*args):
        snapshots.append(True)
        return real_snapshot(*args)

    monkeypatch.setattr(batch, "_snapshot_skills", observed_snapshot)
    if which == "nested-name":
        outer_dir = directory.parents[1] / "outer"
        outer_dir.mkdir()
        (outer_dir / "SKILL.md").write_text(_SKILL.replace(_NAME, "outer"), encoding="utf-8")
    outer = smt._skill_mutation_lock("outer") if which == "nested-name" else nullcontext()
    with outer:
        result = _call(_PATCH, atomic=atomic)
    assert result.get("success") is False and "lock" in result.get("error", "").lower(), result
    assert not snapshots
    assert md.read_text(encoding="utf-8") == _SKILL
    bad_lock.rmdir()
    # An earlier acquisition was released on refusal, and acquisition works again.
    assert _call(_PATCH, atomic=atomic)["success"] is True


@pytest.mark.parametrize("action, atomic", [
    ("patch", False), ("create", False), ("write_file", False), ("remove_file", False),
    ("delete", False), ("delete", True),
], ids=["patch", "create", "write-file", "remove-file", "delete", "sole-batch-delete"])
def test_unusable_catalog_lock_refuses_mutation(shared, action, atomic):
    _, directory, _, _ = shared
    catalog_lock = smt.provenance.lock_path()
    catalog_lock.mkdir(parents=True)  # a directory cannot be opened as a lock file, even by root
    md = directory / "SKILL.md"
    supporting = directory / "references" / "note.md"
    if action != "create":
        supporting.parent.mkdir(parents=True)
        md.write_text(_SKILL, encoding="utf-8")
        supporting.write_text("original", encoding="utf-8")
    op = {"action": action, "name": _NAME}
    if action == "create":
        op = _CREATE
    elif action == "patch":
        op = _PATCH
    elif action in {"write_file", "remove_file"}:
        op["file_path"] = "references/note.md"
        if action == "write_file":
            op["file_content"] = "replacement"
    result = _call(op, atomic=atomic)
    assert result.get("success") is False and "catalog lock" in result.get("error", "").lower(), (
        result, f"skill directory exists: {directory.exists()}")
    if action == "create":
        assert not directory.exists()
    else:
        assert md.read_text(encoding="utf-8") == _SKILL
        assert supporting.read_text(encoding="utf-8") == "original"
    catalog_lock.rmdir()
    assert _call(op, atomic=atomic)["success"] is True


def test_catalog_lock_refusal_keeps_a_preexisting_empty_skill_folder(shared):
    _, directory, _, _ = shared
    directory.mkdir(parents=True)
    smt.provenance.lock_path().mkdir(parents=True)
    result = _call(_CREATE, atomic=False)
    assert result.get("success") is False and "catalog lock" in result.get("error", "").lower(), result
    assert directory.is_dir() and not any(directory.iterdir())


def test_catalog_lock_failure_during_restore_reports_skipped_restore(shared, monkeypatch):
    _, directory, _, _ = shared
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(_SKILL, encoding="utf-8")
    file_lock = smt.skill_file_lock
    catalog_path = smt.provenance.lock_path()
    calls = 0

    def lock_until_scan(path):
        nonlocal calls
        if path == catalog_path:
            calls += 1
            if calls == 2:
                raise OSError(errno.ENOLCK, "lock unavailable during restore")
        return file_lock(path)

    monkeypatch.setattr(smt, "skill_file_lock", lock_until_scan)
    monkeypatch.setattr(smt, "_security_scan_skill", lambda *_: "scan blocked")
    result = _call(_PATCH, atomic=False)
    assert result.get("success") is False and "catalog lock" in result.get("error", "").lower(), result
    assert "Skipped restore" in result["error"] and "scan blocked" in result["error"]


def test_prospective_category_lock_failure_precedes_batch_snapshot(shared, monkeypatch):
    _, directory, target_lock, _ = shared
    target_lock.mkdir(parents=True)
    snapshots = []
    real_snapshot = batch._snapshot_skills

    def observed_snapshot(*args):
        snapshots.append(True)
        return real_snapshot(*args)

    monkeypatch.setattr(batch, "_snapshot_skills", observed_snapshot)
    result = _call(_CREATE, atomic=True)
    assert result.get("success") is False and "lock" in result.get("error", "").lower(), result
    assert not snapshots
    assert not directory.exists()


# The competing process first tries the native nonblocking lock independently of the code under
# test. On a free lock it commits the edit before rollback is allowed to continue. Otherwise it
# signals contention and calls the real patch while the batch is still finishing.
_COMPETE = """
import errno, json, os, sys
from pathlib import Path
from tools.skill_manager_tool import skill_manage

lock, signal, op = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
lock.parent.mkdir(parents=True, exist_ok=True)
with lock.open('a+b', buffering=0) as fd:
    if os.name == 'nt':
        import msvcrt
        if fd.seek(0, os.SEEK_END) == 0:
            fd.write(b' ')
        fd.seek(0)
        acquire = lambda: msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        acquire = lambda: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        acquire()
        busy = False
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise
        busy = True
if busy:
    signal.touch()
print(skill_manage(**op), flush=True)
"""


def _start_race(home, code, *args):
    return subprocess.Popen(
        [sys.executable, "-c", code, *args],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "HERMES_HOME": str(home)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def _compete(shared, tmp_path, op):
    other, _, target_lock, _ = shared
    signal = tmp_path / "contended"
    return _start_race(other, _COMPETE, str(target_lock), str(signal), json.dumps(op)), signal


def _wait_for_contender(proc, signal):
    for _ in range(1500):
        if signal.exists() or proc.poll() is not None:
            break
        Event().wait(0.02)
    assert signal.exists() or proc.poll() is not None, "contender neither reported contention nor exited"
    return signal.exists()


@pytest.mark.platforms("posix")
def test_competing_create_waits_for_batch_before_its_snapshot(shared, tmp_path, monkeypatch):
    _, directory, _, _ = shared
    real_snapshot = batch._snapshot_skills
    proc = None
    busy = False

    def snapshot_with_competing_create(*args):
        nonlocal proc, busy
        proc, signal = _compete(shared, tmp_path, _CREATE)
        busy = _wait_for_contender(proc, signal)
        return real_snapshot(*args)

    monkeypatch.setattr(batch, "_snapshot_skills", snapshot_with_competing_create)
    try:
        result = _call(_CREATE, atomic=True)
        assert proc is not None
        out, err = proc.communicate(timeout=30)
        assert proc.returncode == 0, err
        rival = json.loads(out)
        assert busy, f"competing create did not wait for the batch: batch={result}; rival={rival}"
        assert result.get("success") is True, result
        assert rival.get("success") is False and "already exists" in rival.get("error", ""), rival
        assert (directory / "SKILL.md").read_text(encoding="utf-8") == _SKILL
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=30)


def _create_and_rollback_with_contender(shared, tmp_path, monkeypatch):
    _, directory, _, _ = shared
    real_rollback = batch._rollback
    contenders = []
    seen = []

    def rollback_with_competing_patch(*args):
        assert (directory / "SKILL.md").is_file(), "batch did not create the skill before failing"
        proc, signal = _compete(shared, tmp_path, _PATCH)
        contenders.append(proc)
        seen.append(_wait_for_contender(proc, signal))
        return real_rollback(*args)

    monkeypatch.setattr(batch, "_rollback", rollback_with_competing_patch)
    try:
        failed = json.loads(smt.skill_manage(action="", name="", operations=[_CREATE, _FAIL]))
        assert failed.get("failed_index") == 1 and "rolled back" in failed["error"], failed
        assert len(contenders) == 1
        proc = contenders[0]
        out, err = proc.communicate(timeout=30)
        assert proc.returncode == 0, err
        edit = json.loads(out)
        assert seen == [True], f"edit completed while the created folder was exposed: {edit}"
        assert edit.get("success") is False and "not found" in edit.get("error", "").lower(), edit
        assert not directory.exists()
    finally:
        for proc in contenders:
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=30)


@pytest.mark.platforms("posix")
def test_other_profile_cannot_edit_a_create_awaiting_rollback(shared, tmp_path, monkeypatch):
    _create_and_rollback_with_contender(shared, tmp_path, monkeypatch)


@pytest.mark.platforms("windows")
def test_other_profile_cannot_edit_a_create_awaiting_rollback_on_windows(shared, tmp_path, monkeypatch):
    _create_and_rollback_with_contender(shared, tmp_path, monkeypatch)


_MISSED_TARGET = """
import json, sys
from pathlib import Path
from threading import Event
from tools import skill_manager_locks as locks, skill_manager_tool as smt

ready, release = Path(sys.argv[1]), Path(sys.argv[2])
find = locks._skill_target_lock_path

def pause_at_first_lookup(name, *args):
    found = find(name, *args)
    if not ready.exists():
        ready.touch()
        for _ in range(1500):
            if release.exists():
                break
            Event().wait(0.02)
        assert release.exists(), 'creator did not reach rollback'
    return found

locks._skill_target_lock_path = pause_at_first_lookup
print(smt.skill_manage(**json.loads(sys.argv[3])), flush=True)
"""


def test_edit_that_missed_the_skill_during_lock_planning_cannot_commit(shared, tmp_path, monkeypatch):
    other, directory, _, _ = shared
    ready, release = tmp_path / "ready", tmp_path / "release"
    proc = _start_race(other, _MISSED_TARGET, str(ready), str(release), json.dumps(_PATCH))
    real_rollback = batch._rollback
    edit = None

    def rollback_after_edit(*args):
        nonlocal edit
        assert (directory / "SKILL.md").is_file()
        release.touch()
        out, err = proc.communicate(timeout=30)
        assert proc.returncode == 0, err
        edit = json.loads(out)
        return real_rollback(*args)

    try:
        assert _wait_for_contender(proc, ready)
        monkeypatch.setattr(batch, "_rollback", rollback_after_edit)
        failed = json.loads(smt.skill_manage(action="", name="", operations=[_CREATE, _FAIL]))
        assert failed.get("failed_index") == 1 and "rolled back" in failed["error"], failed
        assert edit is not None
        assert edit.get("success") is False and "lock" in edit.get("error", "").lower(), edit
        assert not directory.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=30)
