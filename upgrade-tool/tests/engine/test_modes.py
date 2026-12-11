import os
import stat

import pytest
from driver import Reporter, require, supports
from test_datum_verification import apply_to

from hermes_upgrade.engine.api import ReadOnlyViewError
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.journal import InstallationJournal
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.runner import rollback, status


def mode(p):
    return stat.S_IMODE(p.stat().st_mode)


def test_chmod_boundary(tmp_path):
    with readonly_views(discover(tmp_path)) as (h,), pytest.raises(ReadOnlyViewError):
        h.chmod("", 0o700)

    def apply(c):
        for bad in ("../x", ".upgrade", "sub/.hermes-upgrade-xyz"):
            with pytest.raises(ValueError):
                c.home.chmod(bad, 0o600)
        with pytest.raises(FileNotFoundError):
            c.home.chmod("missing", 0o600)
        c.home.chmod("", 0o700)

    apply_to(tmp_path, apply)
    if os.name == "nt":
        assert not InstallationJournal(tmp_path).records[-2]["data"]["operations"]


def test_mode_only(tmp_path):
    require(tmp_path, "modes")
    root = tmp_path / "home"
    root.mkdir()
    root.chmod(0o755)
    links = supports(tmp_path, "symlinks")
    f = tmp_path / "store" if links else root / "alias"
    f.touch()
    f.chmod(0o644)
    if links:
        (root / "alias").symlink_to(f)
    ino = f.stat().st_ino

    def apply(c):
        h = c.home
        h.chmod("alias", 0o600)
        h.chmod("", 0o700)
        assert h.info("alias").mode == 0o600 and h.info().mode == 0o700
        if links:
            assert h.info("alias", follow_symlinks=False).kind == "symlink"
        assert mode(f) == 0o644 and mode(root) == 0o755
        assert list(h.iterdir()) == ["alias"]

    apply_to(root, apply)
    assert mode(f) == 0o600 and mode(root) == 0o700 and f.stat().st_ino == ino
    assert status(discover(root)).baseline_size == 0
    apply_to(root, lambda c: c.home.chmod("alias", 0o640))
    f.chmod(0o600)
    with pytest.raises(ChangedPathError):
        rollback(discover(root), reporter=Reporter())
    f.rename(tmp_path / "saved")
    f.touch()
    f.chmod(0o640)
    with pytest.raises(ChangedPathError):
        rollback(discover(root), reporter=Reporter())
    rollback(discover(root), reporter=Reporter(), force=True)
    assert mode(f) == 0o644 and mode(root) == 0o755


@pytest.mark.parametrize("before", [False, True])
def test_combined(tmp_path, before):
    modes = supports(tmp_path, "modes")
    d = tmp_path / "dir"
    d.mkdir()
    if modes:
        d.chmod(0o755)
    for name in ("rewrite", "remove", "move"):
        (d / name).write_bytes(b"old")
        if modes:
            (d / name).chmod(0o644)

    def apply(c):
        h = c.home
        h.chmod("dir", 0o700)
        if before:
            h.chmod("dir/rewrite", 0o640)
        stage = h.writable("dir/rewrite")
        stage.write_bytes(b"new")
        if not before:
            h.chmod("dir/rewrite", 0o640)
        if modes:
            assert mode(stage) == 0o640
        h.chmod("dir/remove", 0o600)
        h.remove("dir/remove")
        h.chmod("dir/move", 0o600)
        h.move("dir/move", "dir/moved")
        h.mkdir("dir/new")
        h.chmod("dir/new", 0o750)
        if modes:
            assert h.info("dir/moved").mode == 0o600
            assert h.info("dir/new").mode == 0o750
        assert list(h.iterdir("dir")) == ["dir/moved", "dir/new", "dir/rewrite"]

    apply_to(tmp_path, apply)
    ops = next(a["data"]["operations"] for a in InstallationJournal(tmp_path).records
               if a["type"] == "COMMIT_INTENT")
    assert [a["kind"] for a in ops if a["rel"] == "dir/rewrite"] == ["REPLACE"]
    assert (d / "new").is_dir() and not (d / "remove").exists()
    assert (d / "moved").read_bytes() == b"old" and (d / "rewrite").read_bytes() == b"new"
    if modes:
        assert mode(d) == 0o700 and mode(d / "new") == 0o750
        assert mode(d / "moved") == 0o600 and mode(d / "rewrite") == 0o640
    apply_to(tmp_path, lambda c: c.home.write_bytes("dir/moved", b"replaced"))
    rollback(discover(tmp_path), reporter=Reporter())
    assert {p.name for p in d.iterdir()} == {"rewrite", "remove", "move"}
    assert all(p.read_bytes() == b"old" for p in d.iterdir())
    if modes:
        assert mode(d) == 0o755 and all(mode(p) == 0o644 for p in d.iterdir())


@pytest.mark.parametrize("name", ["implicit", "implicit/file"])
def test_created_identity(tmp_path, name):
    def apply(c):
        c.home.create("implicit/file")
        c.home.chmod("implicit/file", 0o640)
        c.home.chmod("implicit", 0o750)

    apply_to(tmp_path, apply)
    path = tmp_path / name
    saved = tmp_path / "saved"
    path.rename(saved)
    if saved.is_dir():
        path.mkdir()
        (saved / "file").rename(path / "file")
    else:
        path.touch()
    if supports(tmp_path, 'modes'):
        # Same bytes and mode: only the chmod target's identity has changed.
        path.chmod(mode(saved))
    else:
        # No chmod operation on Windows; content fingerprints still protect undo.
        (tmp_path / 'implicit/file').write_bytes(b'changed')
    with pytest.raises(ChangedPathError):
        rollback(discover(tmp_path), reporter=Reporter())


def test_baseline_before_rewrite(tmp_path):
    modes = supports(tmp_path, 'modes')
    p = tmp_path / "store"
    p.write_bytes(b"original")
    if modes:
        p.chmod(0o644)
    apply_to(tmp_path, lambda c: c.home.chmod("store", 0o600))
    for data in (b"first", b"second"):
        apply_to(tmp_path, lambda c, data=data: c.home.write_bytes("store", data))
        apply_to(tmp_path, lambda c: c.home.chmod("store", 0o640))
    rollback(discover(tmp_path), reporter=Reporter())
    assert p.read_bytes() == b"original"
    if modes:
        assert mode(p) == 0o644


@pytest.mark.parametrize("mask", [0, 0o077, 0o777])
def test_defaults(tmp_path, mask):
    modes = supports(tmp_path, 'modes')

    def apply(c):
        h = c.home
        h.store("cron/executions.db").executescript("pragma journal_mode=wal; create table t(x);")
        h.create("other/file").write_bytes(b"x")
        h.mkdir("explicit", mode=0o751)
        custom = h.create("explicit/custom")
        if modes:
            custom.chmod(0o640)
            assert h.info("cron").mode == 0o700
        h.chmod("cron", 0o750)
        if modes:
            assert h.info("cron").mode == 0o750

    old = os.umask(mask) if modes else None
    try:
        apply_to(tmp_path, apply)
    finally:
        if old is not None:
            os.umask(old)
    assert (tmp_path / 'cron/executions.db').is_file()
    assert (tmp_path / 'other/file').read_bytes() == b'x'
    assert (tmp_path / 'explicit/custom').is_file()
    if modes:
        assert mode(tmp_path / "cron") == 0o750 and mode(tmp_path / "cron/executions.db") == 0o600
        assert mode(tmp_path / "other") == 0o700 and mode(tmp_path / "other/file") == 0o600
        assert mode(tmp_path / "explicit") == 0o751 and mode(tmp_path / "explicit/custom") == 0o640
    rollback(discover(tmp_path), reporter=Reporter())
    assert list(tmp_path.iterdir()) == [tmp_path / ".upgrade"]
