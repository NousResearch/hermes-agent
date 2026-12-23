"""HomeView.unlinkable: whether this account could natively unlink the entry itself.

Every filesystem case is compared with ``Path.unlink`` on a control entry with the same permissions.
"""

import errno
import os
import socket
import stat
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_datum_verification import apply_to

from hermes_upgrade.engine import home as home_module
from hermes_upgrade.engine.home import discover, readonly_views

WINDOWS = os.name == "nt"
KINDS = ("file", "file-link", "dir-link", "dangling-link")


def fact(root: Path, rel: str) -> bool | None:
    with readonly_views(discover(root)) as (view,):
        return view.unlinkable(rel)


def make(path: Path, kind: str) -> Path:
    if kind == "file":
        path.write_text("x", encoding="utf-8")
        return path
    target = path.with_name(path.name + ".target")
    if kind == "file-link":
        target.write_text("kept", encoding="utf-8")
    elif kind == "dir-link":
        target.mkdir()
    try:
        path.symlink_to(target.name, target_is_directory=kind == "dir-link")
    except OSError as error:  # a standard Windows account lacks the symlink privilege
        pytest.skip(f"no symlinks here: {error}")
    return path


def native(path: Path) -> bool:
    try:
        path.unlink()
    except OSError:
        return False
    return True


def restore_enabled() -> bool:
    """An enabled SeRestorePrivilege (an elevated service session) overrides every deny ACE."""
    text = subprocess.check_output(["whoami", "/priv"], text=True)
    return any("SeRestorePrivilege" in line and "Enabled" in line for line in text.splitlines())


@contextmanager
def denied(path: Path, right: str, *, link: bool = False):
    """Windows only: one deny ACE for this process's own account, on a link itself with /L."""
    from hermes_upgrade.passes.machine import _sid

    account, extra = f"*{_sid()}", ["/L"] if link else []
    subprocess.run(["icacls", str(path), "/deny", f"{account}:({right})", *extra], check=True,
                   capture_output=True)
    try:
        yield
    finally:
        if path.exists(follow_symlinks=False):
            subprocess.run(["icacls", str(path), "/remove:d", account, *extra], check=True,
                           capture_output=True)


@pytest.mark.parametrize("kind", KINDS)
def test_plain_entry_is_unlinkable_and_untouched(tmp_path, kind):
    make(tmp_path / "entry", kind)
    control = make(tmp_path / "control", kind)
    before = sorted(p.name for p in tmp_path.iterdir())
    assert fact(tmp_path, "entry") is True
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert native(control)


def test_absent_entry_and_directory(tmp_path):
    (tmp_path / "dir").mkdir()
    (tmp_path / "file").write_text("x", encoding="utf-8")
    assert fact(tmp_path, "missing") is None
    assert fact(tmp_path, "missing/child") is None
    assert fact(tmp_path, "file/child") is None
    assert fact(tmp_path, "dir") is False


def test_read_only_file_follows_the_native_unlink(tmp_path):
    entry, control = make(tmp_path / "entry", "file"), make(tmp_path / "control", "file")
    for path in (entry, control):
        path.chmod(0o444)  # On Windows the read-only attribute.
    try:
        assert fact(tmp_path, "entry") is native(control) is (not WINDOWS)
    finally:
        for path in (entry, control):
            if path.exists():
                path.chmod(0o644)


@pytest.mark.skipif(not WINDOWS, reason="Windows attributes")
@pytest.mark.parametrize("kind", ("file-link", "dir-link"))
def test_read_only_link_follows_the_native_unlink(tmp_path, kind):
    entry, control = make(tmp_path / "entry", kind), make(tmp_path / "control", kind)
    for path in (entry, control):
        subprocess.run(["attrib", "+R", str(path), "/L"], check=True, capture_output=True)
    try:
        assert fact(tmp_path, "entry") is native(control)
    finally:
        for path in (entry, control):
            if path.is_symlink():
                subprocess.run(["attrib", "-R", str(path), "/L"], check=True, capture_output=True)


# DE = DELETE on the entry, DC = FILE_DELETE_CHILD on its directory, WD = file data write.
@pytest.mark.skipif(not WINDOWS, reason="Windows ACL")
@pytest.mark.parametrize(("on_entry", "on_directory", "expected"), [
    ("WD", None, True),
    ("DE", None, True),  # The directory still grants FILE_DELETE_CHILD.
    (None, "DC", True),  # The entry still grants DELETE.
    ("DE", "DC", False),
    ("WD", "DC", True),
])
@pytest.mark.parametrize("kind", ("file", "file-link", "dir-link"))
def test_acl_follows_the_native_unlink(tmp_path, kind, on_entry, on_directory, expected):
    expected = expected or restore_enabled()
    folder = tmp_path / "folder"
    folder.mkdir()
    entry, control = make(folder / "entry", kind), make(folder / "control", kind)
    with ExitStack() as stack:
        if on_directory:
            stack.enter_context(denied(folder, on_directory))
        if on_entry:
            for path in (entry, control):
                stack.enter_context(denied(path, on_entry, link=kind != "file"))
        if kind == "file" and on_entry == "WD":
            with readonly_views(discover(tmp_path)) as (view,):
                assert view.opener_writable("folder/entry") is False  # A different question.
        assert fact(tmp_path, "folder/entry") is expected
        assert entry.is_symlink() or entry.exists()
        assert native(control) is expected


@pytest.mark.skipif(not WINDOWS, reason="Windows sharing modes")
def test_open_handle_without_delete_sharing_refuses(tmp_path):
    entry, control = make(tmp_path / "entry", "file"), make(tmp_path / "control", "file")
    with entry.open("rb"), control.open("rb"):  # The C runtime does not share deletion.
        assert fact(tmp_path, "entry") is native(control) is False
    assert fact(tmp_path, "entry") is True


@pytest.mark.skipif(WINDOWS, reason="POSIX directory permissions")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode", (0o700, 0o300, 0o500, 0o600, 0o000))
def test_posix_directory_decides(tmp_path, kind, mode):
    folder = tmp_path / "folder"
    folder.mkdir()
    make(folder / "entry", kind)
    control = make(folder / "control", kind)
    folder.chmod(mode)
    try:
        # The host's own answer: also for root, whose privilege overrides the mode.
        assert fact(tmp_path, "folder/entry") is native(control)
    finally:
        folder.chmod(0o755)


@pytest.mark.skipif(WINDOWS, reason="POSIX ownership")
@pytest.mark.parametrize(("sticky", "user", "expected"), [
    (True, "owner", True), (True, "other", False), (False, "other", True),
])
def test_posix_sticky_directory_needs_ownership(tmp_path, monkeypatch, sticky, user, expected):
    folder = tmp_path / "folder"
    folder.mkdir()
    make(folder / "entry", "file")
    folder.chmod(0o1777 if sticky else 0o777)
    if user != "owner":
        monkeypatch.setattr(home_module.os, "geteuid", lambda: 54321)
    assert fact(tmp_path, "folder/entry") is expected


@pytest.mark.skipif(WINDOWS, reason="POSIX ownership")
@pytest.mark.parametrize(("entry_uid", "directory_uid", "expected"), [
    (7, 8, False), (54321, 8, True), (7, 54321, True),
])
def test_posix_sticky_owner_of_entry_or_directory(tmp_path, monkeypatch, entry_uid, directory_uid, expected):
    monkeypatch.setattr(home_module.os, "geteuid", lambda: 54321)
    monkeypatch.setattr(home_module.os, "access", lambda *a, **k: True)
    monkeypatch.setattr(home_module.os, "supports_effective_ids", {home_module.os.access})
    holder = SimpleNamespace(st_mode=stat.S_IFDIR | 0o1777, st_uid=directory_uid)
    path = SimpleNamespace(parent=SimpleNamespace(stat=lambda: holder), name="entry")
    assert home_module._posix_unlinkable(SimpleNamespace(st_uid=entry_uid, st_gid=7), path, None) is expected


def proc(tmp_path, monkeypatch, *, mounts: bytes | None):
    """Replace the mount table; None leaves it out."""
    folder = tmp_path / "proc"
    folder.mkdir()
    if mounts is not None:
        (folder / "mountinfo").write_bytes(mounts)
    monkeypatch.setattr(home_module, "_PROC", folder)


ROOT_MOUNT = b"21 1 0:19 / / rw - btrfs /dev/x rw\n"


# GW-01-UNLINK-STICKY: only ownership proves the removal, whatever the process is privileged to do.
@pytest.mark.skipif(WINDOWS, reason="POSIX ownership")
@pytest.mark.parametrize("capabilities", (b"0000000000000008", b"000001ffffffffff", b"0000000000000000"))
@pytest.mark.parametrize("euid", (0, 54321))
def test_no_capability_overrides_the_sticky_rule(tmp_path, monkeypatch, capabilities, euid):
    home = tmp_path / "home"
    home.mkdir()
    make(home / "entry", "file")
    home.chmod(0o1777)
    if home.stat().st_uid == euid:
        pytest.skip("the entry is this user's own")
    proc(tmp_path, monkeypatch, mounts=ROOT_MOUNT)
    (tmp_path / "proc" / "status").write_bytes(b"CapPrm:\t%b\nCapEff:\t%b\n" % (capabilities, capabilities))
    monkeypatch.setattr(home_module.os, "geteuid", lambda: euid)
    assert fact(home, "entry") is False


# GW-01-UNLINK-STICKY-UNMAPPED: Linux shows an unmapped owner as the overflow ID, also to a process
# whose own ID is unmapped, so that ID is never proof; nor is any ID while the overflow ID is unknown.
@pytest.mark.skipif(WINDOWS, reason="POSIX ownership")
@pytest.mark.parametrize(("overflow", "expected"), [
    (b"65534\n", True), (b"54321\n", False), (b"?\n", False), (b"", False), (None, False),
])
@pytest.mark.parametrize("owned", ("entry", "folder"))
def test_overflow_owner_is_never_owned(tmp_path, monkeypatch, overflow, expected, owned):
    monkeypatch.setattr(home_module.sys, "platform", "linux")
    source = tmp_path / "overflowuid"
    if overflow is not None:
        source.write_bytes(overflow)
    monkeypatch.setattr(home_module, "_OVERFLOW_UID", source)
    proc(tmp_path, monkeypatch, mounts=ROOT_MOUNT)
    monkeypatch.setattr(home_module.os, "geteuid", lambda: 54321)
    monkeypatch.setattr(home_module.os, "access", lambda *a, **k: True)
    monkeypatch.setattr(home_module.os, "supports_effective_ids", {home_module.os.access})
    uids = {"entry": 7, "folder": 7, owned: 54321}
    # Without the sticky bit no owner is asked, but the entry's own IDs must be proved mapped.
    plain = expected or (owned == "folder" and overflow == b"54321\n")
    for mode, answer in ((0o1777, expected), (0o777, plain)):
        holder = SimpleNamespace(st_mode=stat.S_IFDIR | mode, st_uid=uids["folder"])
        path = SimpleNamespace(parent=SimpleNamespace(stat=lambda holder=holder: holder), name="entry")
        entry = SimpleNamespace(st_uid=uids["entry"], st_gid=7)
        assert home_module._posix_unlinkable(entry, path, None) is answer


# GW-01-UNLINK-IDMAP: Linux refuses to remove an entry whose owner or group the mount does not map,
# in any directory the user owns.
@pytest.mark.skipif(WINDOWS, reason="POSIX ownership")
@pytest.mark.parametrize("mode", (0o755, 0o1777))
@pytest.mark.parametrize(("uid", "gid", "group", "expected"), [
    (54321, 7, b"65534\n", True), (65534, 7, b"65534\n", False), (54321, 65534, b"65534\n", False),
    (65534, 65534, b"65534\n", False), (54321, 7, b"?", False), (54321, 7, None, False),
])
def test_an_unmapped_owner_or_group_is_no_proof(tmp_path, monkeypatch, mode, uid, gid, group, expected):
    monkeypatch.setattr(home_module.sys, "platform", "linux")
    for name, attribute, value in (("uid", "_OVERFLOW_UID", b"65534\n"), ("gid", "_OVERFLOW_GID", group)):
        if value is not None:
            (tmp_path / name).write_bytes(value)
        monkeypatch.setattr(home_module, attribute, tmp_path / name)
    proc(tmp_path, monkeypatch, mounts=ROOT_MOUNT)
    monkeypatch.setattr(home_module.os, "geteuid", lambda: 54321)
    monkeypatch.setattr(home_module.os, "access", lambda *a, **k: True)
    monkeypatch.setattr(home_module.os, "supports_effective_ids", {home_module.os.access})
    holder = SimpleNamespace(st_mode=stat.S_IFDIR | mode, st_uid=54321)
    path = SimpleNamespace(parent=SimpleNamespace(stat=lambda: holder), name="entry")
    assert home_module._posix_unlinkable(SimpleNamespace(st_uid=uid, st_gid=gid), path, None) is expected


# GW-01-UNLINK-MOUNT: the mount table decides; an unreadable or malformed one is no proof.
@pytest.mark.skipif(WINDOWS, reason="POSIX mounts")
@pytest.mark.parametrize(("name", "mounts", "expected"), [
    ("entry", ROOT_MOUNT, True),
    ("entry", ROOT_MOUNT + b"22 21 0:19 /s /a/entry rw shared:1 - btrfs /dev/x rw\n", False),
    ("entry", ROOT_MOUNT + b"22 21 0:19 /s /a/ENTRY rw - btrfs /dev/x rw\n", False),
    ("entry", ROOT_MOUNT + b"22 21 0:19 /entry /a/other rw - btrfs /dev/x rw\n", True),
    ("entry", ROOT_MOUNT + b"22 21 0:19 /s /entry/other rw - btrfs /dev/x rw\n", True),
    ("an entry", ROOT_MOUNT + b"22 21 0:19 /s /a/an\\040entry rw - btrfs /dev/x rw\n", False),
    ("entry", b"", False), ("entry", ROOT_MOUNT + b"22 21\n", False), ("entry", None, False),
])
def test_mount_table_decides(tmp_path, monkeypatch, name, mounts, expected):
    monkeypatch.setattr(home_module.sys, "platform", "linux")
    home = tmp_path / "home"
    home.mkdir()
    make(home / name, "file")
    proc(tmp_path, monkeypatch, mounts=mounts)
    assert fact(home, name) is expected


@pytest.mark.skipif(WINDOWS, reason="POSIX mounts")
def test_macos_mounts_directories_only(tmp_path, monkeypatch):
    monkeypatch.setattr(home_module.sys, "platform", "darwin")
    home = tmp_path / "home"
    home.mkdir()
    make(home / "entry", "file")
    proc(tmp_path, monkeypatch, mounts=None)
    assert fact(home, "entry") is True


@pytest.mark.skipif(WINDOWS, reason="POSIX entry kinds")
@pytest.mark.parametrize("kind", ("fifo", "socket"))
def test_other_kinds_are_not_proved(tmp_path, monkeypatch, kind):
    if kind == "fifo":
        os.mkfifo(tmp_path / "entry")
        assert fact(tmp_path, "entry") is False
        return
    monkeypatch.chdir(tmp_path)  # Socket addresses are short.
    with socket.socket(socket.AF_UNIX) as server:
        server.bind("entry")
        assert fact(tmp_path, "entry") is False


@pytest.mark.parametrize("error", (errno.EACCES, errno.EIO, errno.ELOOP))
@pytest.mark.parametrize("on", ("entry", "folder"))
def test_unreadable_facts_are_no_proof(tmp_path, monkeypatch, error, on):
    if on == "folder" and WINDOWS:
        pytest.skip("Windows does not inspect the directory")
    folder = tmp_path / "folder"
    folder.mkdir()
    entry = make(folder / "entry", "file")
    name, failing = ("lstat", entry) if on == "entry" else ("stat", folder)
    real = getattr(Path, name)

    def broken(self, *args, **kwargs):
        if self == failing:
            raise OSError(error, os.strerror(error))
        return real(self, *args, **kwargs)

    with readonly_views(discover(tmp_path)) as (view,):
        monkeypatch.setattr(Path, name, broken)
        assert view.unlinkable("folder/entry") is False


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="BSD file flags")
@pytest.mark.parametrize("on", ("entry", "folder"))
def test_immutable_flag_follows_the_native_unlink(tmp_path, on):
    folder = tmp_path / "folder"
    folder.mkdir()
    entry, control = make(folder / "entry", "file"), make(folder / "control", "file")
    flagged = (folder,) if on == "folder" else (entry, control)
    for path in flagged:
        os.chflags(path, stat.UF_IMMUTABLE)
    try:
        assert fact(tmp_path, "folder/entry") is native(control) is False
    finally:
        for path in flagged:
            os.chflags(path, 0)


def test_overlay_judges_the_original(tmp_path):
    (tmp_path / "old").write_text("x", encoding="utf-8")
    (tmp_path / "gone").write_text("x", encoding="utf-8")
    seen = {}

    def apply(c):
        c.home.write_bytes("old", b"y")
        c.home.write_bytes("new", b"y")
        c.home.remove("gone")
        seen.update({rel: c.home.unlinkable(rel) for rel in ("old", "new", "gone")})

    apply_to(tmp_path, apply)
    assert seen == {"old": True, "new": None, "gone": None}


@pytest.mark.skipif(WINDOWS, reason="POSIX mode bits")
def test_pending_mode_does_not_lift_the_sticky_rule(tmp_path, monkeypatch):
    folder = tmp_path / "folder"
    folder.mkdir()
    entry = make(folder / "entry", "file")
    folder.chmod(0o1777)
    monkeypatch.setattr(home_module.os, "geteuid", lambda: 54321)
    # The commit deletes before it changes modes.
    assert home_module._posix_unlinkable(entry.lstat(), entry, 0o777) is False


@pytest.mark.skipif(WINDOWS, reason="POSIX mode bits")
def test_pending_directory_mode_can_only_refuse(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root")
    for name, mode in (("closing", 0o755), ("opening", 0o555)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "entry").write_text("x", encoding="utf-8")
        (tmp_path / name).chmod(mode)
    seen = {}

    def apply(c):
        c.home.chmod("closing", 0o500)
        c.home.chmod("opening", 0o700)  # The commit deletes before it changes modes.
        seen.update({rel: c.home.unlinkable(f"{rel}/entry") for rel in ("closing", "opening")})

    try:
        apply_to(tmp_path, apply)
    finally:
        for name in ("closing", "opening"):
            (tmp_path / name).chmod(0o755)
    assert seen == {"closing": False, "opening": False}
