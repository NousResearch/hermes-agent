"""Engine seams for the desktop/model/checkpoint fix round: ``rmdir`` and ``permits``.

``rmdir`` publishes only an empty real directory (``os.rmdir``), including entries ``iterdir`` hides;
emptiness is checked when staged, before the commit intent and at publication. ``permits`` answers
whether the release's own operation on the ORIGINAL entries is allowed to this process.
"""

import errno
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, supports
from test_datum_verification import apply_to

from hermes_upgrade.engine import access, txn
from hermes_upgrade.engine.home import View, discover, readonly_views
from hermes_upgrade.engine.runner import MigrationRolledBackError, finalize, recover, rollback


def unprivileged() -> None:
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("POSIX permission bits do not restrict this account")


def test_rmdir_removes_an_empty_directory_and_rolls_back(tmp_path):
    (tmp_path / "gone").mkdir()
    apply_to(tmp_path, lambda c: c.home.rmdir("gone"))
    assert not (tmp_path / "gone").exists()
    rollback(discover(tmp_path), reporter=Reporter())
    assert (tmp_path / "gone").is_dir()


@pytest.mark.parametrize("child", ["visible", ".hermes-upgrade-note", ".upgrade"])
def test_rmdir_refuses_any_child_also_hidden_ones(tmp_path, child):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / child).write_text("user text")

    def apply(c):
        assert c.home.permits("rmdir", "d") is False
        with pytest.raises(OSError) as raised:
            c.home.rmdir("d")
        assert raised.value.errno == errno.ENOTEMPTY

    apply_to(tmp_path, apply)
    assert (tmp_path / "d" / child).read_text() == "user text"


def test_rmdir_after_moving_every_child_out(tmp_path):
    (tmp_path / "d" / "x").mkdir(parents=True)

    def apply(c):
        assert c.home.permits("rmdir", "d") is False
        c.home.move("d/x", "x")
        assert c.home.permits("rmdir", "d") is True
        c.home.rmdir("d")

    apply_to(tmp_path, apply)
    assert (tmp_path / "x").is_dir() and not (tmp_path / "d").exists()


@pytest.mark.parametrize("kind", ["file", "link"])
def test_rmdir_refuses_a_non_directory(tmp_path, kind):
    if kind == "file":
        (tmp_path / "e").write_text("")
    else:
        (tmp_path / "target").mkdir()
        try:
            (tmp_path / "e").symlink_to("target", target_is_directory=True)
        except OSError:
            pytest.skip("symbolic links are not available to this account")

    def apply(c):
        assert c.home.permits("rmdir", "e") is False
        with pytest.raises(NotADirectoryError):
            c.home.rmdir("e")

    apply_to(tmp_path, apply)


def test_child_appearing_before_intent_fails_verification(tmp_path):
    (tmp_path / "d").mkdir()

    def apply(c):
        c.home.rmdir("d")
        (tmp_path / "d" / ".hermes-upgrade-late").write_text("late")  # outside the overlay

    with pytest.raises(MigrationRolledBackError, match="not an empty directory: d"):
        apply_to(tmp_path, apply)
    assert (tmp_path / "d" / ".hermes-upgrade-late").exists()


def _commit_with_late_child(tmp_path, monkeypatch) -> None:
    """Insert a child into ``d`` exactly at the publication boundary (the removal itself)."""
    d = tmp_path / "d"
    d.mkdir()
    real_rmdir, real_replace = os.rmdir, txn.replace

    def arrive():
        (d / "late").write_text("late")

    def rmdir(path, *args, **kwargs):
        if Path(path) == d:
            arrive()
        return real_rmdir(path, *args, **kwargs)

    def replace(src, dst):
        if Path(src) == d:
            arrive()  # the earlier engine renamed the directory away here
        return real_replace(src, dst)

    monkeypatch.setattr(os, "rmdir", rmdir)
    monkeypatch.setattr(txn, "replace", replace)
    apply_to(tmp_path, lambda c: c.home.rmdir("d"))


def test_child_appearing_at_publication_is_never_removed(tmp_path, monkeypatch):
    # DP1 (review-desktop-fix): the child arrives after every check, at the removal itself. The
    # removal is os.rmdir, which refuses atomically; the directory stays as the release leaves it.
    _commit_with_late_child(tmp_path, monkeypatch)
    monkeypatch.undo()
    assert (tmp_path / "d" / "late").read_text() == "late"
    rollback(discover(tmp_path), reporter=Reporter())
    assert (tmp_path / "d" / "late").read_text() == "late"


def test_child_appearing_at_publication_survives_finalize(tmp_path, monkeypatch):
    _commit_with_late_child(tmp_path, monkeypatch)
    monkeypatch.undo()
    finalize(discover(tmp_path))
    assert (tmp_path / "d" / "late").read_text() == "late"
    assert not [p for p in (tmp_path / ".upgrade").rglob("*") if p.is_file() and "backup" in p.parts]


def test_rmdir_rollback_recreates_mode_and_times(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    modes = supports(tmp_path, "modes")
    if modes:
        d.chmod(0o751)
    os.utime(d, ns=(1_600_000_000_123_456_789, 1_600_000_001_987_654_321))
    before = d.stat()
    apply_to(tmp_path, lambda c: c.home.rmdir("d"))
    assert not d.exists()
    rollback(discover(tmp_path), reporter=Reporter())
    after = d.stat()
    assert d.is_dir() and not any(d.iterdir())
    assert after.st_mtime_ns == before.st_mtime_ns
    if modes:
        assert stat.S_IMODE(after.st_mode) == 0o751


def test_rmdir_of_an_unreadable_empty_directory(tmp_path):
    # Native rmdir needs no read access to the directory itself; neither do commit and rollback.
    unprivileged()
    d = tmp_path / "d"
    d.mkdir(mode=0o300)
    d.chmod(0o300)
    apply_to(tmp_path, lambda c: c.home.rmdir("d"))
    assert not d.exists()
    rollback(discover(tmp_path), reporter=Reporter())
    assert stat.S_IMODE(d.stat().st_mode) == 0o300
    d.chmod(0o700)


def test_rmdir_of_an_unreadable_directory_with_a_child_leaves_it(tmp_path):
    # Emptiness of an unlistable directory is unknown at staging; os.rmdir refuses it at publication
    # and the directory stays (nothing fingerprinted, no recovery), as the native call leaves it.
    unprivileged()
    d = tmp_path / "d"
    d.mkdir()
    (d / "child").write_text("kept")
    d.chmod(0o300)
    try:
        def apply(c):
            assert c.home.permits("rmdir", "d") is None
            c.home.rmdir("d")

        apply_to(tmp_path, apply)
        rollback(discover(tmp_path), reporter=Reporter())
    finally:
        d.chmod(0o700)
    assert (d / "child").read_text() == "kept"


@pytest.mark.parametrize("cut", ["before-rmdir", "after-rmdir", "op-hook"])
@pytest.mark.parametrize("then", ["recover", "recover-rollback"])
def test_rmdir_crash_cuts(tmp_path, cut, then):
    d = tmp_path / "d"
    d.mkdir()
    os.utime(d, ns=(1_600_000_000_000_000_000, 1_600_000_002_000_000_000))
    mtime = d.stat().st_mtime_ns
    crash(tmp_path, "commit", cut)
    installation = discover(tmp_path)
    if then == "recover":
        outcome = recover(installation, reporter=Reporter())
        assert outcome and outcome.outcome == "completed"
        assert not d.exists()
        rollback(installation, reporter=Reporter())
    else:
        outcome = recover(installation, rollback=True, reporter=Reporter())
        assert outcome and outcome.outcome == "rolled-back"
    assert d.is_dir() and not any(d.iterdir()) and d.stat().st_mtime_ns == mtime
    finalize(installation)
    assert d.is_dir()


@pytest.mark.parametrize("cut", ["before-utime", "after-utime"])
def test_rmdir_undo_crash_cuts(tmp_path, cut):
    d = tmp_path / "d"
    d.mkdir()
    modes = supports(tmp_path, "modes")
    if modes:
        d.chmod(0o705)
    os.utime(d, ns=(1_600_000_000_000_000_000, 1_600_000_002_000_000_000))
    apply_to(tmp_path, lambda c: c.home.rmdir("d"))
    crash(tmp_path, "undo", cut)
    assert recover(discover(tmp_path), reporter=Reporter())
    assert d.is_dir() and d.stat().st_mtime_ns == 1_600_000_002_000_000_000
    if modes:
        assert stat.S_IMODE(d.stat().st_mode) == 0o705
    assert recover(discover(tmp_path), reporter=Reporter()) is None


def crash(root: Path, command: str, cut: str) -> None:
    env = {**os.environ}
    if cut == "op-hook":
        env["HERMES_UPGRADE_CRASH_IN_OP"] = "0"
    result = subprocess.run([sys.executable, __file__, str(root), command, cut], capture_output=True,
                            text=True, timeout=60, env=env)
    assert result.returncode == 70, result.stderr


def test_permits_on_posix_modes(tmp_path):
    unprivileged()
    (tmp_path / "ro").mkdir()
    (tmp_path / "ro" / "f").write_text("x")
    (tmp_path / "rw").mkdir()
    (tmp_path / "rw" / "f").write_text("x")
    (tmp_path / "rw" / "g").write_text("x")
    (tmp_path / "rw" / "g").chmod(0o444)
    (tmp_path / "ro").chmod(0o500)
    try:
        with readonly_views(discover(tmp_path)) as views:
            home = views[0]
            assert home.permits("write", "ro/f") is True  # in place: the file's own access decides
            assert home.permits("replace", "ro/f") is False  # a replacement needs the directory
            assert home.permits("remove", "ro/f") is False
            assert home.permits("create", "ro/new") is False
            assert home.permits("create", "ro/new/deeper") is False
            assert home.permits("move", "rw/f", "ro/f2") is False
            assert home.permits("move", "ro/f", "rw/f2") is False
            assert home.permits("move", "rw/f", "rw/f2") is True
            assert home.permits("write", "rw/g") is False  # read-only file
            assert home.permits("replace", "rw/g") is True
            assert home.permits("create", "rw/new/deeper") is True
            assert home.permits("create", "rw/f/below") is False  # a file in the way
            assert home.permits("write", "missing") is None
    finally:
        (tmp_path / "ro").chmod(0o700)


def test_permits_sticky_directory(tmp_path):
    unprivileged()
    sticky = tmp_path / "sticky"
    sticky.mkdir()
    (sticky / "mine").write_text("x")
    sticky.chmod(0o1777)
    with readonly_views(discover(tmp_path)) as views:
        assert views[0].permits("remove", "sticky/mine") is True  # the owner of the entry may
    assert access.allowed(Path("/tmp"), "attach") in (True, False)


def test_permits_never_takes_the_stage_as_original_access(tmp_path):
    unprivileged()
    (tmp_path / "ro").mkdir()
    (tmp_path / "ro" / "f").write_text("x")
    (tmp_path / "ro").chmod(0o500)
    try:
        def apply(c):
            c.home.mkdir("fresh")
            assert c.home.permits("create", "fresh/inside") is True  # the transaction makes it
            c.home.write_text("fresh/inside", "y")
            assert c.home.permits("replace", "ro/f") is False  # the original's directory still decides

        apply_to(tmp_path, apply)
    finally:
        (tmp_path / "ro").chmod(0o700)


def test_permits_without_an_overlay_reads_the_original(tmp_path):
    (tmp_path / "d").mkdir()
    view = View(discover(tmp_path).homes[0], tmp_path / ".upgrade")
    assert view.permits("rmdir", "d") in (True, None)
    assert view.permits("create", "d/x") in (True, None)


# --- third fix round DP1b (review-desktop-fix2/REVIEW.md): the metadata a removal must give back ---


def _xattrs_supported(root: Path) -> bool:
    if not hasattr(os, "setxattr"):
        return False
    probe = root / ".xattr-probe"
    probe.mkdir()
    try:
        os.setxattr(probe, "user.probe", b"1")
    except OSError:
        return False
    finally:
        probe.rmdir()
    return True


def _run(root: Path, apply):
    from test_datum_verification import migration

    from hermes_upgrade.engine.runner import run

    return run(discover(root), [migration(apply)], reporter=Reporter(), evidence=None)


def test_rmdir_rollback_recreates_extended_attributes(tmp_path):
    # The reviewer's witness: a user xattr (and an exact value) survives removal and rollback; an
    # attribute the new directory inherits but the old one lacked is not left behind.
    if not _xattrs_supported(tmp_path):
        pytest.skip("user extended attributes are not available here")
    d = tmp_path / "d"
    d.mkdir()
    os.setxattr(d, "user.migration_note", b"baseline metadata\x00\xff")
    os.setxattr(d, "user.empty", b"")
    os.utime(d, ns=(1_600_000_000_000_000_000, 1_600_000_003_000_000_000))
    apply_to(tmp_path, lambda c: c.home.rmdir("d"))
    assert not d.exists()
    rollback(discover(tmp_path), reporter=Reporter())
    assert sorted(os.listxattr(d)) == ["user.empty", "user.migration_note"]
    assert os.getxattr(d, "user.migration_note") == b"baseline metadata\x00\xff"
    assert os.getxattr(d, "user.empty") == b""
    assert d.stat().st_mtime_ns == 1_600_000_003_000_000_000


def test_rmdir_rollback_restores_group_and_set_group_id(tmp_path):
    unprivileged()
    other = sorted(set(os.getgroups()) - {os.getegid()})
    if not other:
        pytest.skip("this account has no supplementary group")
    d = tmp_path / "d"
    d.mkdir()
    os.chown(d, -1, other[0])
    d.chmod(0o2750)
    apply_to(tmp_path, lambda c: c.home.rmdir("d"))
    assert not d.exists()
    rollback(discover(tmp_path), reporter=Reporter())
    st = d.stat()
    assert (st.st_uid, st.st_gid) == (os.geteuid(), other[0])
    assert stat.S_IMODE(st.st_mode) == 0o2750


@pytest.mark.parametrize("shape", ["group", "owner", "namespace"])
def test_uncapturable_metadata_keeps_the_directory_with_one_notice(tmp_path, monkeypatch, shape):
    # Coordinator ruling DP1b: metadata rollback cannot give back refuses the removal BEFORE the
    # intent: the directory stays, exactly one notice names it, nothing is staged or journaled.
    unprivileged()
    from hermes_upgrade.engine import dirmeta

    d = tmp_path / "d"
    d.mkdir()
    st = d.stat()
    if shape == "group":  # e.g. a directory a container made with a group this account lacks
        monkeypatch.setattr(dirmeta, "_ids", lambda: (st.st_uid, {st.st_gid + 1}))
    elif shape == "owner":
        monkeypatch.setattr(dirmeta, "_ids", lambda: (st.st_uid + 1, {st.st_gid}))
    else:
        monkeypatch.setattr(dirmeta.os, "listxattr", lambda *a, **k: ["security.selinux"])

    def apply(c):
        c.home.rmdir("d")
        c.home.rmdir("d")  # asked twice: still one notice
        assert c.home.is_dir("d")

    result = _run(tmp_path, apply)
    monkeypatch.undo()
    assert d.is_dir() and d.stat().st_ino == st.st_ino
    kept = [o for o in result.owed if o.kind == "directory-kept"]
    assert len(kept) == 1 and kept[0].message.startswith("d: left in place;"), result.owed
    intents = [r for r in map(json.loads,
                              (tmp_path / ".upgrade" / "journal.jsonl").read_text().splitlines())
               if r["type"] == "COMMIT_INTENT"]
    assert all(not r["data"]["operations"] for r in intents)


def test_metadata_turning_uncapturable_at_publication_leaves_the_directory(tmp_path, monkeypatch):
    # Captured fine when staged; at publication the record can no longer be made: the removal is
    # refused there (os.rmdir semantics, no record, journaled refused), nothing to roll back.
    from hermes_upgrade.engine import dirmeta

    d = tmp_path / "d"
    d.mkdir()
    real, calls = dirmeta.capture, [0]

    def capture(path):
        calls[0] += 1
        return (None, "owner") if calls[0] > 1 else real(path)

    monkeypatch.setattr(dirmeta, "capture", capture)
    apply_to(tmp_path, lambda c: c.home.rmdir("d"))
    monkeypatch.undo()
    assert calls[0] == 2 and d.is_dir()
    done = [r for r in map(json.loads,
                           (tmp_path / ".upgrade" / "journal.jsonl").read_text().splitlines())
            if r["type"] == "OP_DONE"]
    assert [r["data"].get("refused") for r in done] == [True]
    rollback(discover(tmp_path), reporter=Reporter())
    assert d.is_dir()


def test_windows_capture_bounds(tmp_path):
    # The Windows side of dirmeta.capture with replaced OS backends (the real calls run in the
    # Windows evidence): an owner other than a new directory's, a named stream or an attribute
    # outside the settable ones refuses; otherwise attributes and the DACL are recorded.
    from types import SimpleNamespace

    from hermes_upgrade.engine import dirmeta, winacl

    class Native(dirmeta.Native):
        def __init__(self, owner="S-1-5-21-1", streams=False):
            self._owner, self._streams = owner, streams

        def owner(self, path):
            return self._owner

        def default_owner(self):
            return "S-1-5-21-1"

        def has_streams(self, path):
            return self._streams

    class Acl(winacl.Backend):
        def read(self, path):
            return "D:P(A;OICI;FA;;;S-1-5-21-1)"

    winacl.use(Acl())
    try:
        def cap(native, attributes=0x10 | 0x2):
            dirmeta.use(native)
            return dirmeta._capture_windows(tmp_path, SimpleNamespace(st_file_attributes=attributes), {})

        assert cap(Native()) == ({"attributes": 0x2, "dacl": "D:P(A;OICI;FA;;;S-1-5-21-1)"}, None)
        assert cap(Native(owner="S-1-5-32-544")) == (None, "owner")
        assert cap(Native(streams=True)) == (None, "named data streams")
        assert cap(Native(), attributes=0x10 | 0x800) == (None, "file attributes")  # compressed
    finally:
        dirmeta.use(None)
        winacl.use(None)


@pytest.mark.skipif(os.name != "nt", reason="Windows DACL, attributes and streams")
def test_rmdir_rollback_restores_windows_dacl_and_attributes(tmp_path):
    from hermes_upgrade.engine import dirmeta, winacl

    d = tmp_path / "d"
    d.mkdir()
    acl = winacl.backend()
    explicit = winacl.granted(acl.read(str(d)), "S-1-5-32-545", True)  # BUILTIN\Users, explicit
    acl.write(str(d), explicit)
    dirmeta.windows().set_attributes(str(d), 0x2)  # hidden
    before = acl.read(str(d))
    assert "S-1-5-32-545" in before or ";BU)" in before
    apply_to(tmp_path, lambda c: c.home.rmdir("d"))
    assert not d.exists()
    rollback(discover(tmp_path), reporter=Reporter())
    assert acl.read(str(d)) == before
    assert d.lstat().st_file_attributes & 0x2


@pytest.mark.skipif(os.name != "nt", reason="NTFS named data streams")
def test_windows_named_stream_keeps_the_directory(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    with open(str(d) + ":note", "w", encoding="utf-8") as stream:  # noqa: PTH123 -- an NTFS stream
        stream.write("kept")
    result = _run(tmp_path, lambda c: c.home.rmdir("d"))
    assert d.is_dir()
    assert [o.kind for o in result.owed] == ["directory-kept"]


if __name__ == "__main__":
    root, command, cut = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    real_rmdir, real_utime = os.rmdir, os.utime

    def cut_rmdir(path, *args, **kwargs):
        if Path(path) == root / "d":
            if cut == "before-rmdir":
                os._exit(70)
            real_rmdir(path, *args, **kwargs)
            if cut == "after-rmdir":
                os._exit(70)
            return None
        return real_rmdir(path, *args, **kwargs)

    def cut_utime(path, *args, **kwargs):
        if Path(path) == root / "d" and cut == "before-utime":
            os._exit(70)
        real_utime(path, *args, **kwargs)
        if Path(path) == root / "d" and cut == "after-utime":
            os._exit(70)

    os.rmdir, os.utime = cut_rmdir, cut_utime
    if command == "commit":
        apply_to(root, lambda c: c.home.rmdir("d"))
    else:
        rollback(discover(root), reporter=Reporter())
    sys.exit(3)  # the cut was never reached
