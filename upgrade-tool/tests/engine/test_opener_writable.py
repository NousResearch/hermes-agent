"""HomeView.opener_writable: the platform-neutral 'can this account's own opener write it' fact."""

import os
import sqlite3
import subprocess
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from test_datum_verification import apply_to

from hermes_upgrade.engine.home import View, discover, readonly_views

WINDOWS = os.name == "nt"


def sqlite_refuses(path: Path) -> bool:
    """Whether a plain read/write SQLite connection on the actual path cannot write."""
    try:
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute("CREATE TABLE opener_probe(x)")
            db.execute("DROP TABLE opener_probe")
    except sqlite3.OperationalError:
        return True
    return False


def store(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE kept(x)")
    return path


def fact(root: Path, rel: str) -> bool | None:
    with readonly_views(discover(root)) as (view,):
        return view.opener_writable(rel)


@contextmanager
def denied_write(path: Path):
    """Windows only: an explicit deny-write ACE for this process's own account (no read-only attribute).

    Only the data rights (write/append data, i.e. add file/subdirectory on a directory, and the
    attribute writes): icacls' generic (W) also denies SYNCHRONIZE and READ_CONTROL, which would
    block reads and the security-descriptor query as well.
    """
    from hermes_upgrade.passes.machine import _sid

    account = f"*{_sid()}"
    rights = "(WD,AD)" if path.is_dir() else "(WD,AD,WEA,WA)"
    subprocess.run(["icacls", str(path), "/deny", f"{account}:{rights}"], check=True, capture_output=True)
    try:
        yield
    finally:
        subprocess.run(["icacls", str(path), "/remove:d", account], check=True, capture_output=True)


def test_existing_writable_file_and_directory(tmp_path):
    store(tmp_path / "cron/notepad.db")
    assert fact(tmp_path, "cron/notepad.db") is True
    assert fact(tmp_path, "cron") is True
    assert fact(tmp_path, "") is True
    assert not sqlite_refuses(tmp_path / "cron/notepad.db")


def test_missing_entry_has_no_fact(tmp_path):
    assert fact(tmp_path, "cron/notepad.db") is None
    assert fact(tmp_path, "cron") is None


@pytest.mark.parametrize("mode", [0o400, 0o444, 0o555])
def test_read_only_file_is_refused_on_every_platform(tmp_path, mode):
    # On Windows a mode without the write bit is the read-only attribute; EntryInfo.mode is None there.
    path = store(tmp_path / "cron/notepad.db")
    path.chmod(mode)
    if not sqlite_refuses(path):
        pytest.skip("process can write a read-only file")
    with readonly_views(discover(tmp_path)) as (view,):
        assert (view.info("cron/notepad.db").mode is None) is WINDOWS
        assert view.opener_writable("cron/notepad.db") is False
    assert fact(tmp_path, "cron") is True


@pytest.mark.skipif(not WINDOWS, reason="Windows ACL")
def test_acl_denied_write_is_refused_without_read_only_attribute(tmp_path):
    path = store(tmp_path / "cron/notepad.db")
    before = path.read_bytes(), path.stat().st_mtime_ns
    with denied_write(path):
        assert path.read_bytes() == before[0]  # Still readable: only the write rights are denied.
        assert sqlite_refuses(path)
        assert fact(tmp_path, "cron/notepad.db") is False
        assert fact(tmp_path, "cron") is True
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert fact(tmp_path, "cron/notepad.db") is True


@pytest.mark.skipif(not WINDOWS, reason="Windows ACL")
def test_acl_denied_directory_is_refused(tmp_path):
    path = store(tmp_path / "cron/notepad.db")
    with denied_write(path.parent):
        assert sorted(p.name for p in path.parent.iterdir()) == ["notepad.db"]
        assert sqlite_refuses(path)
        assert fact(tmp_path, "cron") is False
        assert fact(tmp_path, "cron/notepad.db") is True
    assert fact(tmp_path, "cron") is True


@pytest.mark.skipif(WINDOWS, reason="POSIX mode bits")
@pytest.mark.parametrize(("mode", "file"), [(0o200, True), (0o600, True), (0o400, False), (0o500, False)])
def test_posix_owner_file_bits_decide(tmp_path, mode, file):
    if os.geteuid() == 0:
        pytest.skip("root")
    path = store(tmp_path / "cron/notepad.db")
    path.chmod(mode)
    assert fact(tmp_path, "cron/notepad.db") is file


@pytest.mark.skipif(WINDOWS, reason="POSIX mode bits")
@pytest.mark.parametrize(
    ("mode", "directory"), [(0o300, True), (0o700, True), (0o500, False), (0o200, False)]
)
def test_posix_owner_directory_bits_decide(tmp_path, mode, directory):
    if os.geteuid() == 0:
        pytest.skip("root")
    (tmp_path / "cron").mkdir()
    (tmp_path / "cron").chmod(mode)
    try:
        assert fact(tmp_path, "cron") is directory
    finally:
        (tmp_path / "cron").chmod(0o755)


def test_fact_does_not_depend_on_entry_info_mode(tmp_path, monkeypatch):
    # Windows reports EntryInfo.mode=None; an unknown mode must never read as writable anywhere.
    path = store(tmp_path / "cron/notepad.db")
    path.chmod(0o444)
    if not sqlite_refuses(path):
        pytest.skip("process can write a read-only file")
    original = View.info

    def without_mode(view, rel="", **kwargs):
        info = original(view, rel, **kwargs)
        return info and replace(info, mode=None, owned_by_effective_user=None)

    monkeypatch.setattr(View, "info", without_mode)
    assert fact(tmp_path, "cron/notepad.db") is False
    assert fact(tmp_path, "cron") is True


@pytest.mark.parametrize("read_only", [False, True])
def test_staged_copy_is_not_the_originals_access(tmp_path, read_only):
    path = tmp_path / "data.txt"
    path.write_text("original\n", encoding="utf-8")
    if read_only:
        path.chmod(0o444)
    seen = []

    def apply(c):
        staged = c.home.writable("data.txt")
        assert staged != path
        seen.append(c.home.opener_writable("data.txt"))

    try:
        apply_to(tmp_path, apply)
    finally:
        path.chmod(0o644)
    assert seen == [not read_only]
