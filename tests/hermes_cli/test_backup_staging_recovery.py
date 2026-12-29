"""Interrupted full backups must recover without consuming user files or active stages.

Salvage follow-up to #112365. Exercise real child-process death on each native
host and the public full-backup paths, rather than inferring liveness from PIDs.
"""

from __future__ import annotations

import contextlib
import errno
import os
import signal
import sqlite3
import subprocess
import sys
import textwrap
import threading
import zipfile
from argparse import Namespace
from pathlib import Path

import psutil
import pytest

from hermes_cli import backup
from tests.fixtures.storage_holder import store_copy_seam
from tests.waiting import wait_until


def _patch_db_copies(monkeypatch, copy) -> None:
    """Route every WAL-safe database copy a full backup makes through *copy*: a store file snapshots through the
    store admin's copy, any other database through ``backup._safe_copy_db``."""
    monkeypatch.setattr(backup, "_safe_copy_db", copy)
    monkeypatch.setattr(*store_copy_seam(), lambda src, dst, **_kwargs: copy(src, dst))


def _home(path: Path) -> Path:
    path.mkdir()
    (path / "config.yaml").write_bytes(b"model: {}\n")
    with sqlite3.connect(path / "state.db") as conn:
        conn.execute("CREATE TABLE messages (text TEXT)")
        conn.execute("INSERT INTO messages VALUES ('keep me')")
    return path


def _child(home: Path, output: Path) -> tuple[subprocess.Popen[str], Path]:
    script = """
        import importlib
        import sys
        from pathlib import Path
        from argparse import Namespace
        from hermes_cli import backup

        def pause_copy(src, dst, **_kwargs):
            dst.write_bytes(b'\\0' * 4096)
            print('READY ' + str(dst), flush=True)
            sys.stdin.read(1)
            return False

        backup._safe_copy_db = pause_copy
        setattr(importlib.import_module(sys.argv[3]), sys.argv[4], pause_copy)
        backup._run_backup_locked(Namespace(output=sys.argv[2]), Path(sys.argv[1]))
    """
    store_copy_module, store_copy_name = store_copy_seam()
    env = {**os.environ, "HERMES_HOME": str(home)}
    proc: subprocess.Popen[str] = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(script), str(home), str(output),
         store_copy_module.__name__, store_copy_name],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    stdout = proc.stdout
    assert stdout is not None
    ready = threading.Event()
    snapshots = []

    def read_ready():
        for line in stdout:
            if line.startswith("READY "):
                snapshots.append(Path(line.strip()[6:]))
                ready.set()
                return

    reader = threading.Thread(target=read_ready, daemon=True)
    reader.start()
    # A hang bound, not a delay: a cold child on a CPU-starved Windows runner took over 30 s.
    if not ready.wait(120):
        proc.kill()
        _, stderr = proc.communicate(timeout=30)
        reader.join(timeout=30)
        pytest.fail(f"backup child did not reach staging: {stderr}")
    reader.join(timeout=30)
    return proc, snapshots[0]


def _kill(proc: subprocess.Popen[str]) -> None:
    """Kill the backup child AND its descendants, and reap them all.

    A Windows venv ``python.exe`` is a launcher whose child is the real interpreter, so killing
    ``proc`` alone left the backup running: it then read EOF on stdin and unwound normally,
    deleting the stage (and its ``owner.lock``) this test is about to inspect as abandoned."""
    targets = []
    with contextlib.suppress(psutil.Error):
        launcher = psutil.Process(proc.pid)
        targets = [*launcher.children(recursive=True), launcher]
    for target in targets:
        with contextlib.suppress(psutil.Error):
            target.kill()
    psutil.wait_procs(targets, timeout=30)
    proc.communicate(timeout=30)


def _lease_released(stage: Path) -> bool:
    from hermes_cli import backup_staging

    with (stage / "owner.lock").open("r+b") as lease:
        try:
            backup_staging._lock(lease)
        except OSError:
            return False
        lease.seek(0)
        # Unlock before close: a lock left for close() is freed just as lazily.
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lease.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lease.fileno(), fcntl.LOCK_UN)
    return True


def _await_lease_release(stage: Path) -> None:
    """Windows frees a killed process's byte-range locks asynchronously (LockFileEx docs), so
    a reaper started the moment the child is reaped can still see it as a live owner."""
    wait_until(lambda: _lease_released(stage), timeout=30, what=f"killed child's lock on {stage}")


@pytest.mark.platforms("windows", "posix")
@pytest.mark.parametrize("automatic", [False, True])
def test_killed_backup_recovers_and_preserves_live_peer(
    tmp_path, monkeypatch, automatic
):
    home = _home(tmp_path / "home")
    output = home / "backup.zip"
    user_files = {"tmp-user.db": b"user-owned", ".notes.partial": b"notes"}
    # Generic legacy tmp DBs cannot safely be reclaimed, so keep this valid and
    # verify its rows survive both cleanup and the next archive.
    with sqlite3.connect(home / "tmp-user.db") as conn:
        conn.execute("CREATE TABLE data (value TEXT)")
        conn.execute("INSERT INTO data VALUES ('user-owned')")
    user_files["tmp-user.db"] = (home / "tmp-user.db").read_bytes()
    (home / ".notes.partial").write_bytes(user_files[".notes.partial"])
    child, active_snapshot = _child(home, output)
    try:
        assert active_snapshot.read_bytes() == b"\0" * 4096
        # Reclaim from a different process/home while the original is active.
        from hermes_cli.backup_staging import reclaim_backup_staging

        reclaim_backup_staging(home)
        assert active_snapshot.read_bytes() == b"\0" * 4096
    finally:
        _kill(child)
    _await_lease_release(active_snapshot.parent)
    # Retry into the default excluded backups directory instead of the old root
    # output. The walk must still reclaim the abandoned root stages.
    retry_dir = home / "backups"
    retry_dir.mkdir(exist_ok=True)
    output = retry_dir / "recovered.zip"
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    if automatic:
        assert backup._write_full_zip_backup(output, home) == output
    else:
        assert backup._run_backup_locked(Namespace(output=str(output)), home)
    assert not any(p.name.startswith(".hermes-backup-stage-") for p in home.iterdir())
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert "state.db" in archive.namelist()
        assert not any(".hermes-backup-stage-" in n for n in archive.namelist())
    for name, content in user_files.items():
        assert (home / name).read_bytes() == content


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(
    "signum", [signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)]
)
def test_termination_unwinds_staging_without_publishing(tmp_path, signum):
    home = _home(tmp_path / "home")
    output = home / "backup.zip"
    output.write_bytes(b"previous backup")
    child, _ = _child(home, output)
    try:
        child.send_signal(signum)
        child.communicate(timeout=30)
        assert child.returncode == 128 + signum
        assert output.read_bytes() == b"previous backup"
        assert not any(
            p.name.startswith(".hermes-backup-stage-") for p in home.iterdir()
        )
    finally:
        _kill(child)


def test_failed_snapshot_cleans_staging_but_keeps_failure(tmp_path, monkeypatch):
    home = _home(tmp_path / "home")
    output = home / "backup.zip"

    def fail(src, dst):
        dst.write_bytes(b"incomplete")
        return False

    _patch_db_copies(monkeypatch, fail)
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    assert not backup._run_backup_locked(Namespace(output=str(output)), home)
    assert not any(p.name.startswith(".hermes-backup-stage-") for p in home.iterdir())
    with zipfile.ZipFile(output) as archive:
        assert "state.db" not in archive.namelist()
        assert archive.read("config.yaml") == b"model: {}\n"


def test_stage_stays_on_output_filesystem_and_snapshot_preserves_wal(
    tmp_path, monkeypatch
):
    home = _home(tmp_path / "home")
    output_dir = tmp_path / "external"
    output_dir.mkdir()
    output = output_dir / "backup.zip"
    safe_copy = backup._safe_copy_db

    def copy_on_output(src, dst):
        assert dst.parent.parent == output_dir
        return safe_copy(src, dst)

    _patch_db_copies(monkeypatch, copy_on_output)
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("INSERT INTO messages VALUES ('in WAL')")
        conn.commit()
        with zipfile.ZipFile(output, "w") as archive:
            assert backup._zip_sqlite_snapshot(
                archive, home / "state.db", Path("state.db"), output
            )
        with zipfile.ZipFile(output) as archive:
            restored = tmp_path / "restored.db"
            restored.write_bytes(archive.read("state.db"))
        with sqlite3.connect(restored) as snapshot:
            assert snapshot.execute("SELECT text FROM messages").fetchall() == [
                ("keep me",),
                ("in WAL",),
            ]
            assert snapshot.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert list(output_dir.iterdir()) == [output]


def test_recovery_leaves_unknown_directories_and_unexpected_user_files(tmp_path):
    from hermes_cli.backup_staging import reclaim_backup_staging, staged_backup_file

    lookalike = tmp_path / (".hermes-backup-stage-" + "0" * 32)
    lookalike.mkdir()
    (lookalike / "snapshot.db").write_bytes(b"user file")
    # A user's extra file in even a genuine owned directory prevents all deletion.
    with staged_backup_file(tmp_path, "snapshot.db") as staged:
        staged.write_bytes(b"snapshot")
        notes = staged.parent / "user-notes.txt"
        notes.write_bytes(b"keep these")
    reclaim_backup_staging(tmp_path)
    assert staged.read_bytes() == b"snapshot"
    assert notes.read_bytes() == b"keep these"
    assert (lookalike / "snapshot.db").read_bytes() == b"user file"
    listed = {
        str(rel) for _, rel in backup._iter_backup_files(tmp_path, tmp_path / "out.zip")
    }
    assert str(Path(lookalike.name) / "snapshot.db") in listed
    assert str(Path(staged.parent.name) / "user-notes.txt") in listed


@pytest.mark.platforms("posix")
def test_recovery_does_not_follow_staging_or_payload_symlinks(tmp_path):
    from hermes_cli.backup_staging import reclaim_backup_staging, staged_backup_file

    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "snapshot.db"
    secret.write_bytes(b"keep me")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    linked_dir = output_dir / (".hermes-backup-stage-" + "1" * 32)
    linked_dir.symlink_to(outside, target_is_directory=True)
    with staged_backup_file(output_dir, "snapshot.db") as staged:
        staged.symlink_to(secret)
    reclaim_backup_staging(output_dir)
    assert staged.is_symlink()
    assert linked_dir.is_symlink()
    assert secret.read_bytes() == b"keep me"


def test_nested_signal_guard_unwinds_and_restores_default():
    from hermes_cli.termination_guard import unwind_on_termination

    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with pytest.raises(SystemExit, match=str(128 + signal.SIGTERM)):
            with unwind_on_termination(), unwind_on_termination():
                signal.raise_signal(signal.SIGTERM)
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        with unwind_on_termination():
            assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_signal_guard_preserves_embedding_handlers_and_worker_threads():
    from hermes_cli.termination_guard import unwind_on_termination

    previous = signal.getsignal(signal.SIGTERM)

    def custom(signum, frame):
        return None

    signal.signal(signal.SIGTERM, custom)
    try:
        with unwind_on_termination():
            assert signal.getsignal(signal.SIGTERM) is custom
        errors = []

        def worker():
            try:
                with unwind_on_termination():
                    assert signal.getsignal(signal.SIGTERM) is custom
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert not errors
        assert signal.getsignal(signal.SIGTERM) is custom
    finally:
        signal.signal(signal.SIGTERM, previous)


@pytest.mark.platforms("windows", "posix")
@pytest.mark.parametrize("automatic", [False, True])
def test_backup_completes_when_output_filesystem_refuses_locks(
    tmp_path, monkeypatch, caplog, automatic
):
    from hermes_cli import backup_staging

    home = _home(tmp_path / "home")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    output = output_dir / "backup.zip"

    def refuse_lock(lease):
        raise OSError(errno.ENOLCK, "output filesystem has no lock support")

    monkeypatch.setattr(backup_staging, "_lock", refuse_lock)
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    monkeypatch.setattr(backup, "get_default_hermes_root", lambda: home)
    if automatic:
        assert backup._write_full_zip_backup(output, home) == output
    else:
        assert backup.run_backup(Namespace(output=str(output)))
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        restored = tmp_path / "restored.db"
        restored.write_bytes(archive.read("state.db"))
    with sqlite3.connect(restored) as snapshot:
        assert snapshot.execute("SELECT text FROM messages").fetchall() == [
            ("keep me",)
        ]
    assert "Continuing without a recovery marker" in caplog.text
    assert list(output_dir.iterdir()) == [output]


@pytest.mark.platforms("windows", "posix")
def test_unlocked_stage_is_preserved_after_lock_support_returns(tmp_path, monkeypatch):
    from hermes_cli import backup_staging

    real_lock = backup_staging._lock

    def refuse_lock(lease):
        raise OSError(errno.ENOLCK, "locks unavailable")

    monkeypatch.setattr(backup_staging, "_lock", refuse_lock)
    with backup_staging.staged_backup_file(tmp_path, "snapshot.db") as staged:
        staged.write_bytes(b"active backup")
        assert not backup_staging.is_backup_staging(staged.parent)
        monkeypatch.setattr(backup_staging, "_lock", real_lock)
        backup_staging.reclaim_backup_staging(tmp_path)
        assert staged.read_bytes() == b"active backup"
    assert not staged.parent.exists()


@pytest.mark.platforms("windows", "posix")
@pytest.mark.parametrize("automatic", [False, True])
def test_retry_elsewhere_reclaims_default_backup_stages_but_preserves_live_ones(
    tmp_path, monkeypatch, automatic
):
    home = _home(tmp_path / "home")
    backup_dir = home / "backups"
    backup_dir.mkdir()
    lookalike = backup_dir / (".hermes-backup-stage-" + "0" * 32)
    lookalike.mkdir()
    user_file = lookalike / "snapshot.db"
    user_file.write_bytes(b"user data")
    child, snapshot = _child(home, backup_dir / "interrupted.zip")
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    output = tmp_path / "elsewhere.zip"

    def run():
        if automatic:
            assert backup._write_full_zip_backup(output, home) == output
        else:
            assert backup._run_backup_locked(Namespace(output=str(output)), home)

    try:
        run()
        assert snapshot.read_bytes() == b"\0" * 4096
    finally:
        _kill(child)
    _await_lease_release(snapshot.parent)
    run()
    assert not snapshot.parent.exists()
    assert set(backup_dir.glob(".hermes-backup-stage-*")) == {lookalike}
    assert user_file.read_bytes() == b"user data"
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert "state.db" in archive.namelist()


@pytest.mark.platforms("posix")
def test_default_backup_cleanup_does_not_follow_a_linked_output_folder(
    tmp_path, monkeypatch
):
    home = _home(tmp_path / "home")
    outside = tmp_path / "outside"
    outside.mkdir()
    (home / "backups").symlink_to(outside, target_is_directory=True)
    child, snapshot = _child(home, outside / "interrupted.zip")
    _kill(child)
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    output = tmp_path / "backup.zip"
    assert backup._write_full_zip_backup(output, home) == output
    assert snapshot.read_bytes() == b"\0" * 4096


@pytest.mark.platforms("windows", "posix")
@pytest.mark.parametrize("automatic", [False, True])
def test_failed_legacy_snapshot_names_possible_residue_without_deleting_it(
    tmp_path, monkeypatch, caplog, automatic
):
    home = _home(tmp_path / "home")
    legacy = home / "tmpabc123.db"
    legacy.write_bytes(b"unfinished legacy snapshot")
    output = tmp_path / "backup.zip"
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    if automatic:
        assert backup._write_full_zip_backup(output, home) is None
    else:
        assert not backup._run_backup_locked(Namespace(output=str(output)), home)
    assert legacy.read_bytes() == b"unfinished legacy snapshot"
    assert "Possible leftover from an interrupted backup" in caplog.text
    assert str(legacy) in caplog.text
    assert "Inspect this file before removing it" in caplog.text


@pytest.mark.platforms("windows", "posix")
def test_legacy_zip_partial_is_reported_and_preserved(tmp_path, monkeypatch, caplog):
    home = _home(tmp_path / "home")
    legacy = home / ".backup.zip.123-456.partial"
    legacy.write_bytes(b"legacy partial")
    notes = home / ".notes.partial"
    notes.write_bytes(b"user notes")
    output = tmp_path / "backup.zip"
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    assert backup._write_full_zip_backup(output, home) == output
    assert str(legacy) in caplog.text
    assert str(notes) not in caplog.text
    assert legacy.read_bytes() == b"legacy partial"
    with zipfile.ZipFile(output) as archive:
        assert archive.read(legacy.name) == b"legacy partial"
        assert archive.read(notes.name) == b"user notes"


@pytest.mark.platforms("windows", "posix")
def test_lease_open_failure_removes_the_new_empty_stage(tmp_path, monkeypatch):
    from hermes_cli import backup_staging

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    real_open = Path.open

    def refuse_lease(path, *args, **kwargs):
        if path.name == "owner.lock":
            raise OSError(errno.EMFILE, "too many open files")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", refuse_lease)
    with pytest.raises(OSError, match="too many open files"):
        with backup_staging.staged_backup_file(output_dir, "snapshot.db"):
            pytest.fail("lease creation should fail")
    assert list(output_dir.iterdir()) == []


@pytest.mark.platforms("posix")
def test_termination_immediately_after_mkdir_removes_the_empty_stage(
    tmp_path, monkeypatch
):
    from hermes_cli import backup_staging

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    real_mkdir = Path.mkdir

    def terminate_after_mkdir(path, *args, **kwargs):
        real_mkdir(path, *args, **kwargs)
        if path.name.startswith(".hermes-backup-stage-"):
            signal.raise_signal(signal.SIGTERM)

    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    monkeypatch.setattr(Path, "mkdir", terminate_after_mkdir)
    try:
        with pytest.raises(SystemExit, match=str(128 + signal.SIGTERM)):
            with backup_staging.staged_backup_file(output_dir, "snapshot.db"):
                pytest.fail("termination should unwind directory creation")
        assert list(output_dir.iterdir()) == []
    finally:
        signal.signal(signal.SIGTERM, previous)


@pytest.mark.platforms("windows", "posix")
def test_failed_stage_creation_preserves_the_existing_path(tmp_path, monkeypatch):
    from hermes_cli import backup_staging

    token = "0" * 32
    existing = tmp_path / (".hermes-backup-stage-" + token)
    existing.mkdir()
    user_file = existing / "notes.txt"
    user_file.write_bytes(b"keep me")
    monkeypatch.setattr(backup_staging.uuid, "uuid4", lambda: Namespace(hex=token))
    with pytest.raises(FileExistsError):
        with backup_staging.staged_backup_file(tmp_path, "snapshot.db"):
            pytest.fail("stage creation should fail")
    assert user_file.read_bytes() == b"keep me"


def _unmarked_stage(directory: Path) -> Path:
    """What a hard kill leaves when the run could not lock its stage: a lease with no marker."""
    stage = directory / (".hermes-backup-stage-" + "a" * 32)
    stage.mkdir()
    (stage / "owner.lock").write_bytes(b" ")
    (stage / "archive.partial").write_bytes(b"stale partial archive")
    return stage


def _run(automatic: bool, output: Path, home: Path) -> None:
    if automatic:
        assert backup._write_full_zip_backup(output, home) == output
    else:
        assert backup._run_backup_locked(Namespace(output=str(output)), home)


@pytest.mark.platforms("windows", "posix")
@pytest.mark.parametrize("automatic", [False, True])
def test_unmarked_stage_in_the_home_is_named_and_kept_out_of_the_archive(
    tmp_path, monkeypatch, caplog, automatic
):
    home = _home(tmp_path / "home")
    stage = _unmarked_stage(home)
    # A folder that only shares the name is the user's: it has no lease, so it is still archived.
    lookalike = home / (".hermes-backup-stage-" + "0" * 32)
    lookalike.mkdir()
    (lookalike / "archive.partial").write_bytes(b"user data")
    output = tmp_path / "backup.zip"
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    _run(automatic, output, home)
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
    assert not any(stage.name in name for name in names)
    assert f"{lookalike.name}/archive.partial" in names
    assert (stage / "archive.partial").read_bytes() == b"stale partial archive"
    assert str(stage) in caplog.text
    assert str(lookalike) not in caplog.text


@pytest.mark.platforms("windows", "posix")
def test_a_running_backups_own_unlocked_stage_is_not_reported(tmp_path, monkeypatch, caplog):
    from hermes_cli import backup_staging

    def refuse_lock(lease):
        raise OSError(errno.ENOLCK, "locks unavailable")

    monkeypatch.setattr(backup_staging, "_lock", refuse_lock)
    with backup_staging.staged_backup_file(tmp_path, "snapshot.db") as staged:
        staged.write_bytes(b"active backup")
        caplog.clear()
        assert backup_staging.prune_backup_staging(tmp_path, [staged.parent.name]) == []
        assert "leftover" not in caplog.text
        assert staged.read_bytes() == b"active backup"


@pytest.mark.platforms("windows", "posix")
@pytest.mark.parametrize("automatic", [False, True])
def test_complete_legacy_snapshot_in_the_home_is_named(tmp_path, monkeypatch, caplog, automatic):
    home = _home(tmp_path / "home")
    legacy = home / "tmpold123.db"
    with sqlite3.connect(legacy) as conn:
        conn.execute("CREATE TABLE data (value TEXT)")
    output = tmp_path / "backup.zip"
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    _run(automatic, output, home)
    assert "Possible leftover from an interrupted backup" in caplog.text
    assert str(legacy) in caplog.text
    with zipfile.ZipFile(output) as archive:
        assert legacy.name in archive.namelist()


@pytest.mark.platforms("windows", "posix")
@pytest.mark.parametrize("automatic", [False, True])
def test_leftovers_outside_the_walk_are_named_and_preserved(
    tmp_path, monkeypatch, caplog, automatic
):
    home = _home(tmp_path / "home")
    (home / "backups").mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    leftovers = [
        home / "backups" / "tmpabc123.db",
        home / "backups" / ".old.zip.123-456.partial",
        output_dir / "tmpdef456.db",
        _unmarked_stage(home / "backups"),
        _unmarked_stage(output_dir),
    ]
    for path in leftovers[:3]:
        path.write_bytes(b"legacy residue")
    bystander = output_dir / "notes.db"
    bystander.write_bytes(b"user file")
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    _run(automatic, output_dir / "backup.zip", home)
    for path in leftovers:
        assert str(path) in caplog.text
        assert path.exists()
    assert str(bystander) not in caplog.text
    assert caplog.text.count(str(leftovers[0])) == 1


@pytest.mark.platforms("windows", "posix")
def test_manual_backup_shows_leftovers_in_the_terminal(tmp_path, monkeypatch, capsys):
    home = _home(tmp_path / "home")
    legacy = home / "tmpabc123.db"
    legacy.write_bytes(b"unfinished legacy snapshot")
    stage = _unmarked_stage(home)
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    monkeypatch.setattr(backup, "get_default_hermes_root", lambda: home)
    assert not backup.run_backup(Namespace(output=str(tmp_path / "backup.zip")))
    shown = capsys.readouterr().out
    assert "SQLite safe copy failed" in shown
    assert str(legacy) in shown
    assert str(stage) in shown
    assert "Inspect" in shown


@pytest.mark.platforms("windows", "posix")
@pytest.mark.parametrize("automatic", [False, True])
def test_retry_elsewhere_reclaims_a_named_profiles_backup_stages(
    tmp_path, monkeypatch, automatic
):
    home = _home(tmp_path / "home")
    profile_backups = home / "profiles" / "work" / "backups"
    profile_backups.mkdir(parents=True)
    (profile_backups.parent / "config.yaml").write_bytes(b"model: {}\n")
    # Only a real backups folder directly under a profile is swept, never one reached by a link.
    stray = home / "profiles" / "notes.txt"
    stray.write_bytes(b"not a profile")
    child, snapshot = _child(home, profile_backups / "interrupted.zip")
    _kill(child)
    assert snapshot.read_bytes() == b"\0" * 4096
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    _run(automatic, tmp_path / "elsewhere.zip", home)
    assert not snapshot.parent.exists()
    assert stray.read_bytes() == b"not a profile"


def _windows_dacl_protected(path: Path) -> bool:
    import win32security

    descriptor = win32security.GetFileSecurity(str(path), win32security.DACL_SECURITY_INFORMATION)
    control, _revision = descriptor.GetSecurityDescriptorControl()
    return bool(control & win32security.SE_DACL_PROTECTED)


@pytest.mark.platforms("windows")
def test_windows_local_stage_dir_stays_private(tmp_path):
    """Local Windows staging keeps a protected DACL and a real owner.lock."""
    from hermes_cli.backup_staging import is_backup_staging, staged_backup_file

    with staged_backup_file(tmp_path, "snapshot.db") as staged:
        stage = staged.parent
        lease = stage / "owner.lock"
        assert lease.is_file()
        assert is_backup_staging(stage)
        assert _windows_dacl_protected(stage)
        staged.write_bytes(b"snapshot")
        assert staged.read_bytes() == b"snapshot"

    assert not stage.exists()
    assert not any(p.name.startswith(".hermes-backup-stage-") for p in tmp_path.iterdir())


@pytest.mark.platforms("windows")
def test_windows_network_destination_decision(tmp_path, monkeypatch):
    """UNC paths and mapped remote drives inherit; a local drive stays private.

    CI may not mount a real share, so the mapped-drive arm patches only the
    drive-type lookup.
    """
    from hermes_cli import backup_staging

    assert backup_staging.windows_network_destination(Path(r"\\server\share\backups"))
    assert backup_staging.windows_network_destination(Path(r"\\?\UNC\server\share\backups"))
    assert not backup_staging.windows_network_destination(tmp_path)

    monkeypatch.setattr(backup_staging, "_windows_drive_type", lambda root: 4)
    assert backup_staging.windows_network_destination(tmp_path)
    monkeypatch.setattr(backup_staging, "_windows_drive_type", lambda root: 3)
    assert not backup_staging.windows_network_destination(tmp_path)


@pytest.mark.platforms("windows")
def test_windows_network_stage_dir_inherits_parent_acl(tmp_path, monkeypatch):
    """A mapped-network staging dir inherits the parent ACL and still locks."""
    from hermes_cli import backup_staging

    monkeypatch.setattr(backup_staging, "_windows_drive_type", lambda root: 4)
    with backup_staging.staged_backup_file(tmp_path, "snapshot.db") as staged:
        stage = staged.parent
        assert (stage / "owner.lock").is_file()
        assert backup_staging.is_backup_staging(stage)
        assert not _windows_dacl_protected(stage)
        staged.write_bytes(b"snapshot")
        assert staged.read_bytes() == b"snapshot"

    assert not stage.exists()


@pytest.mark.platforms("posix")
def test_posix_stage_dir_keeps_owner_only_mode(tmp_path):
    """POSIX staging directories stay owner-only (mode 0o700)."""
    from hermes_cli.backup_staging import staged_backup_file

    old_umask = os.umask(0o022)
    try:
        with staged_backup_file(tmp_path, "snapshot.db") as staged:
            stage = staged.parent
            assert stage.stat().st_mode & 0o777 == 0o700
            assert (stage / "owner.lock").is_file()
            staged.write_bytes(b"snapshot")
        assert not stage.exists()
    finally:
        os.umask(old_umask)
