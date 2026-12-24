"""Durable capture of a lost WAL generation (#105670 follow-up).

After ``DeletedWalGenerationError`` the retired frames survive only in an unlinked inode this process
keeps open, and the prescribed remediation ("stop the writers, then reopen") lets the kernel drop it.
These tests lose the sidecars for real and check that the exact generation is captured next to the
database at the first halt (or at ``close()``), located by inode rather than by pathname, and that a
transaction committed only in the retired WAL is recoverable from the capture alone, including after
the writer process has exited.
"""

import hashlib
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

from hermes_constants import mark_named_profile_deleted
from persistence.sqlite._state.dbfile import (
    RETIRED_GENERATION_MANIFEST, RetiredGenerationCaptureError, capture_retired_wal_generation,
)
from persistence.sqlite import _holder
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._registry import release_or_close
from persistence.sqlite._state.errors import DeletedWalGenerationError
from persistence.sqlite.conversation._store.messages import append_message
from tests.persistence_sqlite.core._wal_generation import (
    gateway_writer, integrity_ok_conn, lose_sidecars, make_db, pin_wal, require_wal, write_second_generation,
)

FD_DIRECTORY = "/proc/self/fd" if sys.platform.startswith("linux") else "/dev/fd"
not_windows = pytest.mark.platforms("posix")  # a held sidecar cannot be unlinked on Windows


@pytest.fixture
def force_wal(monkeypatch):
    pin_wal(monkeypatch)


def _descriptor_for(identity: tuple) -> int:
    for name in os.listdir(FD_DIRECTORY):
        try:
            fd = int(name)
            st = os.fstat(fd)
        except (ValueError, OSError):
            continue
        if (st.st_dev, st.st_ino) == identity:
            return fd
    pytest.fail("the owning SQLite connection discarded its WAL inode")


def _descriptor_contents(fd: int) -> bytes:
    return os.pread(fd, os.fstat(fd).st_size, 0)


def _wal_only_sentinel(db: StoreHolder, session_id: str) -> str:
    """Checkpoint history, then commit one row that lives only in the WAL."""
    db._conn.execute("PRAGMA wal_autocheckpoint=0")
    db._try_wal_checkpoint()
    sentinel = "committed only in the retired WAL " + "x" * 3000
    append_message(db, session_id, role="assistant", content=sentinel)
    return sentinel


def _manifest(artifact: Path) -> dict:
    return json.loads((artifact / RETIRED_GENERATION_MANIFEST).read_text(encoding="utf-8"))


def _recover(artifact: Path, name: str, workdir: Path) -> sqlite3.Connection:
    """Open the captured image + WAL as a fresh database, nothing else from the original path."""
    workdir.mkdir()
    shutil.copyfile(artifact / name, workdir / name)
    shutil.copyfile(artifact / (name + "-wal"), workdir / (name + "-wal"))
    return sqlite3.connect(str(workdir / name))


def _count(conn: sqlite3.Connection, content_like: str) -> int:
    return conn.execute("SELECT COUNT(*) FROM messages WHERE content LIKE ?", (content_like,)).fetchone()[0]


# ── Capture at the first halt ───────────────────────────────────────────────────────────────────────


@not_windows
@pytest.mark.parametrize("rename", [False, True], ids=["unlink", "rename"])
def test_halt_captures_the_exact_retired_generation(tmp_path, force_wal, rename):
    path = tmp_path / "state.db"
    db = make_db(path, "gw-0", "seed")
    require_wal(db)
    sentinel = _wal_only_sentinel(db, "gw-0")
    identity = db._db_sidecar_identity["-wal"]
    lose_sidecars(path, rename=rename)
    original = _descriptor_contents(_descriptor_for(identity))

    with pytest.raises(DeletedWalGenerationError):
        append_message(db, "gw-0", role="user", content="after the loss")

    artifact = db._retired_generation_capture
    assert artifact is not None and artifact.is_dir() and artifact.parent == tmp_path
    manifest = _manifest(artifact)
    assert manifest["trigger"] == "halt"
    assert tuple(manifest["wal"]["identity"]) == identity
    captured = (artifact / "state.db-wal").read_bytes()
    assert captured == original and captured
    assert manifest["wal"]["sha256"] == hashlib.sha256(captured).hexdigest()
    assert manifest["main"]["mode"] == "copied" and manifest["main"]["header"]["valid"]
    assert (artifact / "state.db").stat().st_size == manifest["main"]["bytes"]

    recovered = _recover(artifact, "state.db", tmp_path / "recovered")
    try:
        assert _count(recovered, sentinel) == 1
        assert integrity_ok_conn(recovered)
    finally:
        recovered.close()

    db.close()
    assert db._conn is None
    assert db._retired_generation_capture == artifact  # captured once, not again at close


@not_windows
def test_close_captures_when_the_loss_is_first_seen_at_close(tmp_path, force_wal):
    path = tmp_path / "state.db"
    db = make_db(path, "gw-0", "seed")
    require_wal(db)
    sentinel = _wal_only_sentinel(db, "gw-0")
    lose_sidecars(path, rename=False)

    db.close()  # no write in between: close() itself must notice the loss and capture

    artifact = db._retired_generation_capture
    assert artifact is not None and _manifest(artifact)["trigger"] == "close"
    assert db._conn is None
    recovered = _recover(artifact, "state.db", tmp_path / "recovered")
    try:
        assert _count(recovered, sentinel) == 1
    finally:
        recovered.close()


@not_windows
def test_close_refuses_to_settle_without_a_capture(tmp_path, force_wal, monkeypatch):
    path = tmp_path / "state.db"
    db = make_db(path, "gw-0", "seed")
    require_wal(db)
    sentinel = _wal_only_sentinel(db, "gw-0")
    lose_sidecars(path, rename=False)

    def refuse(*args, **kwargs):
        raise RetiredGenerationCaptureError("no space left on device")

    monkeypatch.setattr(_holder, "capture_retired_wal_generation", refuse)
    with pytest.raises(RetiredGenerationCaptureError, match="no space left"):
        db.close()
    assert db._conn is not None, "shutdown must not settle while the retired generation is uncaptured"
    assert db._retired_generation_capture is None

    monkeypatch.undo()
    db.close()
    artifact = db._retired_generation_capture
    assert artifact is not None and db._conn is None
    recovered = _recover(artifact, "state.db", tmp_path / "recovered")
    try:
        assert _count(recovered, sentinel) == 1
    finally:
        recovered.close()


@not_windows
def test_failed_capture_still_pins_the_handle_and_surfaces_through_the_registry(tmp_path, force_wal, monkeypatch, caplog):
    """Production closes go through the registry's release_or_close, which swallows close()
    errors. A failed capture must still (a) log above DEBUG and (b) on runtimes without setconfig take
    the retention pin, so an interpreter exit before the retry cannot checkpoint the stale frames."""
    path = tmp_path / "state.db"
    db = make_db(path, "gw-0", "seed")
    require_wal(db)
    _wal_only_sentinel(db, "gw-0")
    lose_sidecars(path, rename=False)
    pins = []
    if db._retire_connection is not None:
        monkeypatch.setattr(db, "_retire_connection", pins.append)

    def refuse(*args, **kwargs):
        raise RetiredGenerationCaptureError("no space left on device")

    monkeypatch.setattr(_holder, "capture_retired_wal_generation", refuse)
    with caplog.at_level("ERROR"):
        release_or_close(db)  # must not raise
    assert db._conn is not None
    assert "no space left on device" in caplog.text
    if db._retire_connection is not None:  # no setconfig: the pin must already be taken
        assert pins == [db._conn]
        monkeypatch.undo()
        monkeypatch.setattr(db, "_retire_connection", pins.append)
        db.close()  # retry succeeds and must not pin a second time
        assert pins == [pins[0]]
    else:
        monkeypatch.undo()
        db.close()
    assert db._conn is None and db._retired_generation_capture is not None


@not_windows
def test_capture_selects_the_recorded_inode_not_the_pathname(tmp_path, force_wal):
    """A second deleted WAL under the same pathname belongs to another owner: it must be neither
    captured as ours nor touched."""
    path = tmp_path / "state.db"
    db = make_db(path, "gw-0", "seed")
    wal = require_wal(db)
    sentinel = _wal_only_sentinel(db, "gw-0")
    identity = db._db_sidecar_identity["-wal"]
    lose_sidecars(path, rename=False)
    original = _descriptor_contents(_descriptor_for(identity))

    other = sqlite3.connect(str(tmp_path / "other.db"))
    try:
        other.execute("PRAGMA journal_mode=WAL")
        other.execute("CREATE TABLE independent (content TEXT)")
        other.execute("INSERT INTO independent VALUES ('another owner committed this')")
        other.commit()
        Path(str(tmp_path / "other.db") + "-wal").rename(wal)  # same pathname as our lost WAL
        other_identity = (wal.stat().st_dev, wal.stat().st_ino)
        wal.unlink()
        assert other_identity != identity
        other_before = _descriptor_contents(_descriptor_for(other_identity))

        with pytest.raises(DeletedWalGenerationError):
            append_message(db, "gw-0", role="user", content="after the loss")

        artifact = db._retired_generation_capture
        assert (artifact / "state.db-wal").read_bytes() == original
        assert tuple(_manifest(artifact)["wal"]["identity"]) == identity
        assert _descriptor_contents(_descriptor_for(other_identity)) == other_before
        recovered = _recover(artifact, "state.db", tmp_path / "recovered")
        try:
            assert _count(recovered, sentinel) == 1
        finally:
            recovered.close()
        db.close()
    finally:
        other.close()


def test_capture_refuses_to_guess_by_pathname(tmp_path, force_wal):
    path = tmp_path / "state.db"
    db = make_db(path, "gw-0", "seed")
    try:
        with pytest.raises(RetiredGenerationCaptureError, match="pathname"):
            capture_retired_wal_generation(path, sidecar_identity={}, trigger="test")
        with pytest.raises(RetiredGenerationCaptureError, match="no longer holds"):
            capture_retired_wal_generation(path, sidecar_identity={"-wal": (1, 1)}, trigger="test")
        assert not list(tmp_path.glob("state.db.retired-wal-*"))
    finally:
        db.close()


@not_windows
def test_capture_does_not_recreate_missing_database_parent(tmp_path, force_wal):
    home = tmp_path / "profile"
    home.mkdir()
    path = home / "state.db"
    db = make_db(path, "gw-0", "seed")
    try:
        require_wal(db)
        identity = db._db_sidecar_identity["-wal"]
        moved = tmp_path / "archived-profile"
        home.rename(moved)
        try:
            with pytest.raises(RetiredGenerationCaptureError, match="could not write"):
                capture_retired_wal_generation(
                    path, sidecar_identity={"-wal": identity}, trigger="unserve")
            assert not home.exists()
        finally:
            moved.rename(home)
    finally:
        db.close()


@not_windows
def test_capture_does_not_write_into_tombstoned_profile_home(tmp_path, force_wal):
    root = tmp_path / "hermes"
    root.mkdir()
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    home = root / "profiles" / "profile"
    home.mkdir(parents=True)
    path = home / "state.db"
    db = make_db(path, "gw-0", "seed")
    try:
        require_wal(db)
        identity = db._db_sidecar_identity["-wal"]
        mark_named_profile_deleted(home)
        with pytest.raises(RetiredGenerationCaptureError, match="could not write"):
            capture_retired_wal_generation(
                path, sidecar_identity={"-wal": identity}, trigger="unserve")
        assert home.exists()
        assert not list(home.glob("state.db.retired-wal-*"))
    finally:
        db.close()


@not_windows
def test_close_retry_never_resurrects_a_removed_profile_home(tmp_path, force_wal):
    """Production sequence reported on 0.22.6: close attempt #1 runs while the tombstone is already
    written but the home still exists — the capture fails, the handle stays pinned, and the retry
    only happens at a later shutdown, after the lifecycle has removed the home entirely. Pre-guard,
    the retry's ``staging.mkdir(parents=True)`` resurrected the home and left an empty, marker-less
    profile directory behind. Both attempts must refuse without creating anything, and the home
    must stay absent."""
    root = tmp_path / "hermes"
    root.mkdir()
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    home = root / "profiles" / "profile"
    home.mkdir(parents=True)
    path = home / "state.db"
    db = make_db(path, "gw-0", "seed")
    try:
        require_wal(db)
        _wal_only_sentinel(db, "gw-0")
        mark_named_profile_deleted(home)
        lose_sidecars(path, rename=False)

        # Attempt #1: tombstoned-but-present home — refused, handle stays open, nothing written.
        with pytest.raises(RetiredGenerationCaptureError, match="could not write"):
            db.close()
        assert db._conn is not None
        assert home.exists()
        assert not list(home.glob("state.db.retired-wal-*"))

        # The lifecycle then removes the home; the later retry must not mkdir it back into existence.
        shutil.rmtree(home)
        with pytest.raises(RetiredGenerationCaptureError, match="could not write"):
            db.close()
        assert db._conn is not None
        assert not home.exists()
        assert not list(path.parent.glob("state.db.retired-wal-*"))
        assert not list(path.parent.glob("*.partial"))
    finally:
        # The capture can never succeed now, so close() would keep refusing to settle; release the
        # raw connection the way close() itself does once the generation is settled.
        conn, db._conn = getattr(db, "_conn", None), None
        if conn is not None:
            db._close_connection_quietly(conn)


@not_windows
def test_registry_release_or_close_never_resurrects_a_removed_profile_home(tmp_path, force_wal, caplog):
    """Production closes reach the guard through the registry's ``release_or_close``, not a bare
    ``close()``. Attempt #1 is the registry final release (``_teardown`` -> ``_close_quietly``); because
    that release drops the generation, attempt #2 — the retry at a later shutdown, after the lifecycle
    has removed the home entirely — goes through the non-shared fallback close. The settle refusal must
    be surfaced, not raised, on both attempts, and neither may recreate the removed profile home.
    (Registry-level probe for this sequence independently verified by chhxbchhxb.)"""
    from persistence.sqlite import _registry
    from persistence.sqlite.conversation._store.sessions import create_session

    root = tmp_path / "hermes"
    root.mkdir()
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    home = root / "profiles" / "profile"
    home.mkdir(parents=True)
    path = home / "state.db"
    db = _registry.acquire(path)
    try:
        create_session(db, "reg-0", "cli")
        require_wal(db)
        _wal_only_sentinel(db, "reg-0")
        mark_named_profile_deleted(home)
        lose_sidecars(path, rename=False)

        # Attempt #1: tombstoned-but-present home via the registry final release.
        with caplog.at_level("ERROR"):
            release_or_close(db)  # must not raise
        assert db._conn is not None, "final release must pin the handle while the capture is owed"
        assert db._retired_generation_capture is None
        assert home.exists()
        assert not list(home.glob("state.db.retired-wal-*"))
        with _registry._lock:
            assert path.resolve() not in _registry._generations, "final release must drop the generation"
            assert id(db) not in _registry._retired, "a dropped generation must not linger as retired"

        # The lifecycle then removes the home; the later retry goes through the fallback close and
        # must not mkdir the home back into existence.
        shutil.rmtree(home)
        with caplog.at_level("ERROR"):
            release_or_close(db)
        assert db._conn is not None
        assert not home.exists(), "a registry close must not recreate the tombstoned profile home"
        assert not list(home.parent.glob("**/*retired-wal*"))
        assert not list(home.parent.glob("**/*.partial"))

        settle = [record.getMessage() for record in caplog.records if "did not settle at close" in record.getMessage()]
        assert len(settle) == 2, settle
        assert all("Named profile home does not exist" in message for message in settle)
    finally:
        conn, db._conn = getattr(db, "_conn", None), None
        if conn is not None:
            db._close_connection_quietly(conn)


# ── Recoverable after the writer process has exited ──────────────────────────────────────────────────
#
# The gateway writer A runs in its OWN process, seeds + checkpoints history, leaves rows only in its WAL
# and then serves stdin commands. The parent takes A's sidecars away, drives one refused write (halt +
# capture), mints and checkpoints a newer generation through the path from THIS process, then has A
# close and exit normally. The retired rows must be recoverable from the capture alone afterwards.


def _assert_retired_rows_recoverable_after_exit(tmp_path, *, rename):
    with gateway_writer(tmp_path) as gw:
        path = gw.path
        gw.next_event("ready")
        lose_sidecars(path, rename=rename)

        gw.send("write")
        refused = gw.next_event("write")
        assert refused["refused"] is True
        artifact = Path(refused["artifact"])
        assert artifact.is_dir() and _manifest(artifact)["trigger"] == "halt"

        expected = write_second_generation(path, n_rows=400)

        gw.send("close")
        assert gw.next_event("closed")["error"] is None
        gw.send("quit")
        assert gw.wait_exit(timeout=20) == 0, gw.stderr_text()

    # The writer is gone and its unlinked WAL inode with it. Recovery must come from the capture alone.
    recovered = _recover(artifact, "state.db", tmp_path / "recovered")
    try:
        assert _count(recovered, "uncheckpointed %") == 4, "retired WAL-only rows lost across process exit"
        assert integrity_ok_conn(recovered), "captured image + WAL do not form a consistent database"
    finally:
        recovered.close()

    # The newer generation at the path is untouched too: setconfig switched SQLite's close-time
    # checkpoint off, or the handle was retired unclosed where it could not be.
    live = sqlite3.connect(str(path))
    try:
        assert integrity_ok_conn(live) and live.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == expected
    finally:
        live.close()


@pytest.mark.platforms("linux")
def test_retired_rows_recoverable_after_process_exit(tmp_path):
    _assert_retired_rows_recoverable_after_exit(tmp_path, rename=False)


@pytest.mark.platforms("macos")
def test_retired_rows_recoverable_after_process_exit_with_renamed_sidecars(tmp_path):
    _assert_retired_rows_recoverable_after_exit(tmp_path, rename=True)
