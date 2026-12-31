"""``hermes backup`` and ``hermes import`` while a running container changes its sandbox folders.

The folders below ``sandboxes/<backend>/<task>/`` are the container's own, so an entry can become a link after
it was listed or checked. Each test makes that change at a fixed moment: a folder link is a junction on Windows,
which needs no privilege there.
"""

import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
import zipfile
from argparse import Namespace
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import backup
from hermes_cli.backup_keep_host import policy
from hermes_cli.backup_members import sandbox as sandbox_members
from hermes_cli.backup_members.folder import HeldFolder, held_folder

WORKSPACE = "sandboxes/docker/default/workspace"
every_host = pytest.mark.platforms("posix", "windows")  # named, so that the Windows lane runs them too


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    (root / WORKSPACE / "assets").mkdir(parents=True)
    (root / "hooks").mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text("model: restored\n")
    monkeypatch.setattr(backup, "_revive_gateway_after_import", lambda *_: None)
    return root


def _link_folder(link: Path, target: Path) -> None:
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


def _relink(folder: Path, target: Path) -> None:
    folder.rename(folder.with_name(f"{folder.name}.aside"))
    _link_folder(folder, target)


def _archive(tmp_path, members: dict[str, str | bytes]) -> Path:
    path = tmp_path / "backup.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("config.yaml", "model: restored\n")
        for name, content in members.items():
            zf.writestr(name, content)
    return path


def _import(path: Path, **options) -> int | None:
    return backup.run_import(Namespace(zipfile=str(path), force=True, **options))


def _backup(tmp_path) -> tuple[bool, Path]:
    out = tmp_path / "full.zip"
    return backup.run_backup(Namespace(output=str(out))), out


def _after_the_scan(monkeypatch, change) -> None:
    scan = backup._iter_backup_files

    def scan_then_change(*args):
        yield from list(scan(*args))
        change()

    monkeypatch.setattr(backup, "_iter_backup_files", scan_then_change)


def _after_the_check(monkeypatch, member: str, change) -> None:
    check = backup.restore_refusal

    def check_then_change(root, parts):
        refusal = check(root, parts)
        if "/".join(parts) == member:
            change()
        return refusal

    monkeypatch.setattr(backup, "restore_refusal", check_then_change)


def _database(path: Path, row: str) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE notes (body TEXT)")
        conn.execute("INSERT INTO notes VALUES (?)", (row,))
        conn.commit()


def _rows(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        return [body for (body,) in conn.execute("SELECT body FROM notes")]


@every_host
@pytest.mark.parametrize("name", ["settings.txt", "app.db"])
def test_a_backup_does_not_read_through_a_folder_that_became_a_link_after_the_scan(home, tmp_path, monkeypatch, capsys, name):
    outside = tmp_path / "outside"
    outside.mkdir()
    for folder, text in ((home / WORKSPACE / "assets", "workspace file"), (outside, "host file")):
        _database(folder / name, text) if name.endswith(".db") else (folder / name).write_text(text)
    (home / WORKSPACE / "kept.txt").write_text("kept")
    _after_the_scan(monkeypatch, lambda: _relink(home / WORKSPACE / "assets", outside))

    complete, out = _backup(tmp_path)

    assert complete is False
    with zipfile.ZipFile(out) as zf:
        assert f"{WORKSPACE}/assets/{name}" not in zf.namelist()
        assert zf.read(f"{WORKSPACE}/kept.txt") == b"kept"
    assert f"{Path(WORKSPACE, 'assets', name)}: " in capsys.readouterr().out


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("kind", ["link", "fifo"])
def test_a_backup_leaves_out_a_file_that_was_replaced_after_the_scan(home, tmp_path, monkeypatch, kind):
    (tmp_path / "outside.txt").write_text("host file")
    listed = home / WORKSPACE / "a.txt"
    listed.write_text("workspace file")

    def replace():
        listed.unlink()
        listed.symlink_to(tmp_path / "outside.txt") if kind == "link" else os.mkfifo(listed)

    _after_the_scan(monkeypatch, replace)

    complete, out = _backup(tmp_path)

    assert complete is False
    with zipfile.ZipFile(out) as zf:
        assert f"{WORKSPACE}/a.txt" not in zf.namelist()


@every_host
@pytest.mark.parametrize("name", ["handler.py", "app.db", "new/handler.py"])
def test_an_import_does_not_write_through_a_folder_that_became_a_link_after_the_check(home, tmp_path, monkeypatch, name):
    member = f"{WORKSPACE}/assets/{name}"
    _after_the_check(monkeypatch, member, lambda: _relink(home / WORKSPACE / "assets", home / "hooks"))

    assert _import(_archive(tmp_path, {member: "workspace file", f"{WORKSPACE}/kept.txt": "kept"})) == 1

    assert list((home / "hooks").iterdir()) == []
    assert (home / WORKSPACE / "kept.txt").read_text() == "kept"


@every_host
def test_an_import_reserves_nothing_behind_a_link_for_a_database_of_a_sandbox(home, tmp_path):
    """The folder of a restored Hermes database is reserved with a lock file; a sandbox holds none."""
    _relink(home / WORKSPACE / "assets", home / "hooks")

    assert _import(_archive(tmp_path, {f"{WORKSPACE}/assets/app.db": "workspace file"})) == 1

    assert list((home / "hooks").iterdir()) == []


@every_host
def test_an_import_stays_in_the_folder_it_opened_while_a_file_is_written(home, tmp_path, monkeypatch):
    assets = home / WORKSPACE / "assets"
    read = zipfile.ZipFile.open
    seen = []

    def change_then_read(zf, *args, **kwargs):
        if not seen and list(assets.glob("*.partial")):  # the staged file is there, still without content
            try:
                _relink(assets, home / "hooks")
                seen.append("relinked")
            except OSError:
                seen.append("refused")
        return read(zf, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", change_then_read)

    assert _import(_archive(tmp_path, {f"{WORKSPACE}/assets/handler.py": "workspace file"})) is None

    # Windows does not let a held folder be renamed; elsewhere the file lands in the folder that was opened.
    assert seen == (["refused"] if os.name == "nt" else ["relinked"])
    opened = assets if os.name == "nt" else assets.with_name("assets.aside")
    assert [p.name for p in opened.iterdir()] == ["handler.py"]
    assert (opened / "handler.py").read_text() == "workspace file"
    assert list((home / "hooks").iterdir()) == []


@every_host
def test_a_database_of_a_sandbox_keeps_the_rows_in_its_write_ahead_log(home, tmp_path):
    """A stopped container leaves them there; the archive holds no sidecar files."""
    live = home / WORKSPACE / "app.db"
    with closing(sqlite3.connect(live)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE notes (body TEXT)")
        writer.execute("INSERT INTO notes VALUES ('only in the log')")
        writer.commit()
        complete, out = _backup(tmp_path)

    assert complete is True
    with zipfile.ZipFile(out) as zf:
        assert [n for n in zf.namelist() if "app.db" in n] == [f"{WORKSPACE}/app.db"]
        (tmp_path / "copy.db").write_bytes(zf.read(f"{WORKSPACE}/app.db"))
    assert _rows(tmp_path / "copy.db") == ["only in the log"]


@every_host
@pytest.mark.parametrize("renamed", [True, False])
def test_a_restored_database_of_a_sandbox_does_not_get_the_old_ones_log(home, tmp_path, monkeypatch, renamed):
    """A restore that cannot replace the database leaves it as it was, the rows in its log included."""
    _database(tmp_path / "archived.db", "archived")
    live = home / WORKSPACE / "app.db"
    with closing(sqlite3.connect(tmp_path / "old.db")) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE notes (body TEXT)")
        writer.execute("INSERT INTO notes VALUES ('newer')")
        writer.commit()
        for suffix in ("", "-wal"):  # as a container that was killed leaves them
            live.with_name(f"app.db{suffix}").write_bytes((tmp_path / f"old.db{suffix}").read_bytes())

    replace = HeldFolder.replace

    def refuse(folder, source, target):
        if target == "app.db" and not renamed:
            raise OSError("cannot be replaced")
        replace(folder, source, target)

    monkeypatch.setattr(HeldFolder, "replace", refuse)

    status = _import(_archive(tmp_path, {f"{WORKSPACE}/app.db": (tmp_path / "archived.db").read_bytes()}))

    assert (status, _rows(live)) == ((None, ["archived"]) if renamed else (1, ["newer"]))
    assert not list(live.parent.glob("*.partial*"))


@every_host
@pytest.mark.parametrize("change", ["written", "replaced", "undone"])
def test_a_database_that_keeps_changing_while_it_is_copied_is_reported(home, tmp_path, monkeypatch, capsys, change):
    live = home / WORKSPACE / "app.db"
    _database(live, "row")
    monkeypatch.setattr(sandbox_members, "_DB_COPY_WAITS", (0.0,))
    opened = HeldFolder.open

    def open_and_write(folder, name):
        if name == "app.db-wal":  # after the database was copied
            found, content = live.stat(), live.read_bytes()
            if change == "undone":  # the bytes are the same again, only the time tells
                os.utime(live, ns=(found.st_atime_ns, found.st_mtime_ns + 10**9))
            else:  # the size and the time stay the same
                changed = tmp_path / "next.db" if change == "replaced" else live
                changed.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
                os.utime(changed, ns=(found.st_atime_ns, found.st_mtime_ns))
                changed.replace(live)
        return opened(folder, name)

    monkeypatch.setattr(HeldFolder, "open", open_and_write)

    complete, out = _backup(tmp_path)

    assert complete is False
    assert "app.db kept changing while it was copied" in capsys.readouterr().out
    with zipfile.ZipFile(out) as zf:
        assert f"{WORKSPACE}/app.db" not in zf.namelist()


class _ChangesAfterTheFirstRead:
    def __init__(self, stream, change):
        self.stream, self.change = stream, change

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stream.close()

    def read(self, size=-1):
        data = self.stream.read(size)
        if self.change:
            change, self.change = self.change, None
            change()
        return data


@every_host
def test_a_log_that_starts_over_while_it_is_copied_is_copied_again(home, tmp_path, monkeypatch):
    live = home / WORKSPACE / "app.db"
    opened, changes = HeldFolder.open, []
    with closing(sqlite3.connect(live)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE notes (body TEXT)")
        writer.commit()
        for number in range(200):
            writer.execute("INSERT INTO notes VALUES (?)", (f"{number}" * 500,))
            writer.commit()
        writer.execute("PRAGMA wal_checkpoint(FULL)").fetchall()

        def start_over():  # the log is in the database by now, so the next commit writes from its beginning
            writer.execute("INSERT INTO notes VALUES ('last')")
            writer.commit()

        def open_and_change(folder, name):
            stream = opened(folder, name)
            if name == "app.db-wal" and not changes:
                changes.append(name)
                return _ChangesAfterTheFirstRead(stream, start_over)
            return stream

        monkeypatch.setattr(HeldFolder, "open", open_and_change)
        complete, out = _backup(tmp_path)

    assert complete is True and changes
    with zipfile.ZipFile(out) as zf:
        (tmp_path / "copy.db").write_bytes(zf.read(f"{WORKSPACE}/app.db"))
    assert len(_rows(tmp_path / "copy.db")) == 201


@every_host
def test_a_database_that_is_written_to_all_the_time_is_backed_up(home, tmp_path, monkeypatch):
    """Commits go to the log, over the frames it held before it last started over."""
    live = home / WORKSPACE / "app.db"
    monkeypatch.setattr(sandbox_members, "_DB_COPY_WAITS", ())
    opened, commits = HeldFolder.open, []
    with closing(sqlite3.connect(live)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE notes (body TEXT)")
        for _ in range(50):
            writer.execute("INSERT INTO notes VALUES (?)", ("first" * 500,))
            writer.commit()
        writer.execute("PRAGMA wal_checkpoint(FULL)").fetchall()
        writer.execute("INSERT INTO notes VALUES ('0')")
        writer.commit()

        def commit_and_open(folder, name):
            commits.append(str(len(commits) + 1))
            writer.execute("INSERT INTO notes VALUES (?)", (commits[-1],))
            writer.commit()
            return opened(folder, name)

        monkeypatch.setattr(HeldFolder, "open", commit_and_open)
        complete, out = _backup(tmp_path)

    assert complete is True
    with zipfile.ZipFile(out) as zf:
        (tmp_path / "copy.db").write_bytes(zf.read(f"{WORKSPACE}/app.db"))
    kept = _rows(tmp_path / "copy.db")[50:]
    assert kept and kept == ["0", *commits][:len(kept)]


@every_host
@pytest.mark.parametrize("ends", [True, False])
def test_an_open_transaction_is_waited_for_and_one_that_was_cut_off_is_reported(home, tmp_path, monkeypatch, capsys, ends):
    live = home / WORKSPACE / "app.db"
    with closing(sqlite3.connect(tmp_path / "live.db")) as writer:
        writer.execute("CREATE TABLE notes (body TEXT)")
        writer.executemany("INSERT INTO notes VALUES (?)", [("old" * 500,)] * 200)
        writer.commit()
        writer.execute("PRAGMA cache_size=2")  # so that part of the change is in the file before the commit
        writer.execute("UPDATE notes SET body = 'committed late'")
        for suffix in ("", "-journal"):
            shutil.copyfile(tmp_path / f"live.db{suffix}", live.with_name(f"app.db{suffix}"))
        writer.commit()

    def commit(_seconds):
        if ends:
            shutil.copyfile(tmp_path / "live.db", live)
            live.with_name("app.db-journal").unlink(missing_ok=True)

    monkeypatch.setattr(sandbox_members, "time", SimpleNamespace(sleep=commit, localtime=time.localtime))

    complete, out = _backup(tmp_path)

    assert complete is ends
    with zipfile.ZipFile(out) as zf:
        if ends:
            (tmp_path / "copy.db").write_bytes(zf.read(f"{WORKSPACE}/app.db"))
            assert set(_rows(tmp_path / "copy.db")) == {"committed late"}
        else:
            assert f"{WORKSPACE}/app.db" not in zf.namelist()
            assert f"{Path(WORKSPACE, 'app.db')}: SQLite safe copy failed" in capsys.readouterr().out


@pytest.mark.platforms("posix")
def test_modes_and_times_of_sandbox_files_are_kept(home, tmp_path):
    workspace = home / WORKSPACE
    for name, mode in (("run.sh", 0o755), ("notes.txt", 0o640), (".env", 0o644)):
        (workspace / name).write_text(name)
        (workspace / name).chmod(mode)
        os.utime(workspace / name, (1_600_000_000, 1_600_000_000))
    complete, out = _backup(tmp_path)
    assert complete is True
    with zipfile.ZipFile(out) as zf:
        info = zf.getinfo(f"{WORKSPACE}/run.sh")
        plain = zipfile.ZipInfo.from_file(workspace / "run.sh")
    assert (info.date_time, info.external_attr, info.compress_type) == (
        plain.date_time, plain.external_attr, zipfile.ZIP_DEFLATED)

    (workspace / "run.sh").unlink()
    (workspace / "notes.txt").chmod(0o6600)
    assert _import(out) is None

    modes = {p.name: stat.S_IMODE(p.stat().st_mode) for p in workspace.iterdir() if p.is_file()}
    assert modes["run.sh"] & 0o111 and modes["notes.txt"] == 0o600 and modes[".env"] == 0o600


@pytest.mark.platforms("posix")
def test_an_import_passes_through_a_folder_that_can_be_entered_but_not_listed(home, tmp_path):
    assets = home / WORKSPACE / "assets"
    (assets / "inner").mkdir()
    (assets / "inner" / "a.txt").write_text("old")
    assets.chmod(0o111)
    try:
        assert _import(_archive(tmp_path, {f"{WORKSPACE}/assets/inner/a.txt": "restored"})) is None
    finally:
        assets.chmod(0o755)
    assert [(p.name, p.read_text()) for p in (assets / "inner").iterdir()] == [("a.txt", "restored")]


@every_host
def test_a_keep_host_import_does_not_remove_files_through_a_folder_that_became_a_link(home, tmp_path, monkeypatch):
    (home / WORKSPACE / "assets" / "handler.py").write_text("not in the archive")
    (home / "hooks" / "handler.py").write_text("host file")
    source = _archive(tmp_path, {"hooks/handler.py": "host file"})
    scan = policy._iter_backup_files

    def scan_then_change(*args):
        yield from list(scan(*args))
        _relink(home / WORKSPACE / "assets", home / "hooks")

    monkeypatch.setattr(policy, "_iter_backup_files", scan_then_change)

    assert _import(source, keep_host=True) == 1

    assert (home / "hooks" / "handler.py").read_text() == "host file"


@pytest.mark.platforms("windows")
def test_a_held_folder_cannot_be_renamed_or_removed(home):
    workspace = home / WORKSPACE
    with held_folder(workspace, ("assets",)):
        for change in (lambda: (workspace / "assets").rename(workspace / "aside"), (workspace / "assets").rmdir):
            with pytest.raises(PermissionError):
                change()
    (workspace / "assets").rmdir()


@pytest.mark.platforms("windows")
def test_a_held_empty_folder_that_is_turned_into_a_junction_gets_no_file(home, tmp_path, monkeypatch):
    """An empty folder can become a junction without being renamed, which holding it open does not prevent."""
    assets = home / WORKSPACE / "assets"
    create = HeldFolder.create
    converted = []

    def convert_then_create(folder, name):
        converted.append(_convert_in_place(assets, home / "hooks"))
        return create(folder, name)

    monkeypatch.setattr(HeldFolder, "create", convert_then_create)

    assert _import(_archive(tmp_path, {f"{WORKSPACE}/assets/handler.py": "workspace file"})) == 1

    assert converted == [0]
    assert list((home / "hooks").iterdir()) == []


def _convert_in_place(folder: Path, target: Path) -> int:
    """Set a mount point on an existing empty folder; 0, or the Windows error code."""
    assert sys.platform == "win32"
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                     wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                         ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                         ctypes.c_void_p]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    write_attributes, share_all, open_existing, backup_and_reparse = 0x100, 0x7, 3, 0x02200000
    handle = kernel32.CreateFileW(str(folder), write_attributes, share_all, None, open_existing,
                                  backup_and_reparse, None)
    if handle == wintypes.HANDLE(-1).value:
        return ctypes.get_last_error()
    substitute, printed = f"\\??\\{target}".encode("utf-16-le"), str(target).encode("utf-16-le")
    lengths = (0, len(substitute), len(substitute) + 2, len(printed))
    body = b"".join(n.to_bytes(2, "little") for n in lengths) + substitute + b"\0\0" + printed + b"\0\0"
    mount_point = (0xA0000003).to_bytes(4, "little") + len(body).to_bytes(2, "little") + b"\0\0" + body
    returned = wintypes.DWORD()
    set_reparse_point = 0x000900A4
    done = kernel32.DeviceIoControl(handle, set_reparse_point, mount_point, len(mount_point), None, 0,
                                    ctypes.byref(returned), None)
    error = 0 if done else ctypes.get_last_error()
    kernel32.CloseHandle(handle)
    return error
