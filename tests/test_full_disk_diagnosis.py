"""A full disk is named as a full disk.

SQLite does not say "disk full" when it cannot open a WAL store on a full filesystem: APFS answers
``disk I/O error`` (the ``-shm`` file cannot grow) and HFS+ ``unable to open database file``. Read by
their text, those sent users to ``doctor --fix``, ``sessions repair`` or a network-drive hint. The
write probe is what tells them apart, so the first test runs it against a real full volume.
"""

import os
import sqlite3
import subprocess
from contextlib import closing

import pytest

import storage_user_copy
from storage_space import no_space_at
from storage_user_copy import describe_storage_failure, format_session_db_unavailable


@pytest.fixture(params=["APFS", "HFS+"])
def full_home(request, tmp_path, monkeypatch):
    """A Hermes home on a tiny volume with no room left: ``(home, filler)``; delete ``filler`` to free it."""
    image, home = tmp_path / "home.dmg", tmp_path / "home"
    subprocess.run(["hdiutil", "create", "-size", "8m", "-fs", request.param, "-volname", "home", str(image)],
                   check=True, capture_output=True)
    subprocess.run(["hdiutil", "attach", str(image), "-mountpoint", str(home), "-nobrowse"],
                   check=True, capture_output=True)
    try:
        with closing(sqlite3.connect(home / "state.db")) as store:
            store.execute("PRAGMA journal_mode=WAL")
            store.execute("CREATE TABLE sessions (id TEXT)")
            store.commit()
        filler = home / "filler"
        with open(filler, "wb", buffering=0) as handle:
            for chunk in (1 << 20, 4096, 512):
                with pytest.raises(OSError):
                    while True:
                        handle.write(os.urandom(chunk))
        monkeypatch.setenv("HERMES_HOME", str(home))
        yield home, filler
    finally:
        subprocess.run(["hdiutil", "detach", str(home), "-force"], capture_output=True, check=False)


@pytest.mark.platforms("macos")
def test_a_store_that_cannot_open_on_a_full_disk_is_described_as_a_full_disk(full_home):
    home, filler = full_home
    # Closed on purpose: SQLite tracks locks per (device, inode), and the next volume reuses both.
    with closing(sqlite3.connect(home / "state.db")) as store, pytest.raises(sqlite3.Error) as failure:
        store.execute("SELECT count(*) FROM sessions")
    error = str(failure.value)
    assert "full" not in error  # the premise: SQLite's own text never names the cause

    assert no_space_at(home) and not [p for p in home.iterdir() if p.name.startswith(".space-probe")]
    assert describe_storage_failure(failure.value).code == "disk_full"
    storage_user_copy.set_last_init_error(error)
    try:
        notice = format_session_db_unavailable()
    finally:
        storage_user_copy.set_last_init_error(None)
    assert "the disk is full" in notice and "network drive" not in notice and "doctor" not in notice

    filler.unlink()  # the same error text on a disk with room is not a full disk
    assert not no_space_at(home) and describe_storage_failure(error).code != "disk_full"


@pytest.mark.parametrize("text", ["disk I/O error", "unable to open database file"])
def test_an_unexplained_open_failure_is_a_full_disk_only_when_the_home_has_no_room(text, monkeypatch):
    assert describe_storage_failure(text).code in {"storage_readonly", "storage_unavailable"}
    monkeypatch.setattr(storage_user_copy, "no_space_at", lambda _home: True)
    assert describe_storage_failure(text).code == "disk_full"
    # A failure with its own cause is never relabelled.
    assert describe_storage_failure("database is locked").code == "storage_locked"
    assert describe_storage_failure("database disk image is malformed").code == "storage_corrupt"
