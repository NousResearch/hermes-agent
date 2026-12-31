"""Who can read the blobs of the skill ledger: file and directory modes, shared homes, linked
stores, and root working in another account's home."""

import hashlib
import os
import stat
from types import SimpleNamespace

import pytest


@pytest.fixture
def home(tmp_path, monkeypatch):
    from tools import skill_ledger

    home = tmp_path / "home"
    (home / "skills").mkdir(parents=True)
    home.chmod(0o700)
    monkeypatch.setattr(skill_ledger, "get_hermes_home", lambda: home)
    return home


@pytest.fixture
def shared_umask(monkeypatch):
    """The usual 0022 umask on a host that is neither managed nor a container."""
    import hermes_constants

    for name in ("HERMES_MANAGED", "HERMES_CONTAINER", "HERMES_SKIP_CHMOD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(hermes_constants, "_detect_container", lambda: False)
    previous = os.umask(0o022)
    yield
    os.umask(previous)


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.platforms("posix")
def test_stored_blob_is_not_world_readable(home, shared_umask):
    """A blob can hold a live credential (a skill file may embed one), so it is
    created 0600 inside a 0700 directory. `write_bytes` applies the process
    umask at create time, which under the default 0022 leaves the blob 0644 —
    readable by every local account."""
    from tools import skill_ledger

    d = (home / "skills") / "secret-src"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "token: PVEAPIToken=root@pam!x=secret", encoding="utf-8"
    )

    skill_ledger.snapshot_paths(d)

    blobs = list(skill_ledger.blobs_dir().iterdir())
    assert len(blobs) == 1
    blob_mode = _mode(blobs[0])
    assert blob_mode == 0o600, f"blob mode {oct(blob_mode)} is not 0600"
    assert not (blob_mode & stat.S_IROTH), "blob is readable by other users"

    dir_mode = _mode(skill_ledger.blobs_dir())
    assert dir_mode == 0o700, f"blobs dir mode {oct(dir_mode)} is not 0700"


@pytest.mark.platforms("posix")
def test_next_blob_closes_a_store_written_before(home, shared_umask):
    """Blobs an older release wrote keep their 0644 mode, so the directory is what
    closes them off: the next stored blob tightens an existing 0755 store."""
    from tools import skill_ledger

    store = skill_ledger.blobs_dir()
    store.mkdir(parents=True)
    os.chmod(store, 0o755)
    (store / ("0" * 64)).write_bytes(b"written by an older release")

    skill_ledger._store_blob(b"new")

    assert _mode(store) == 0o700


@pytest.mark.platforms("posix")
def test_blob_keeps_inherited_modes_where_the_home_is_shared(home, shared_umask, monkeypatch):
    """Containers and managed installs share the home across accounts on purpose
    (another UID must read a blob to roll back), so there the umask still decides."""
    from tools import skill_ledger

    monkeypatch.setenv("HERMES_SKIP_CHMOD", "1")
    digest = skill_ledger._store_blob(b"shared")

    assert _mode(skill_ledger.blobs_dir()) == 0o755
    assert _mode(skill_ledger.blobs_dir() / digest) == 0o644


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("marked, shared", [("root", True), ("profile", True), (None, False)])
def test_named_profile_follows_the_managed_root(home, shared_umask, monkeypatch, marked, shared):
    """NixOS marks only the root home, and an interactive shell has no HERMES_MANAGED. The gateway
    account must still read what `hermes -p coder` stores there."""
    from tools import skill_ledger

    root = home
    (root / "config.yaml").touch()
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    if marked:
        ({"root": root, "profile": profile}[marked] / ".managed").write_text("nixos", encoding="utf-8")
    monkeypatch.setattr(skill_ledger, "get_hermes_home", lambda: profile)

    digest = skill_ledger._store_blob(b"shared")

    assert (_mode(skill_ledger.blobs_dir()), _mode(skill_ledger.blobs_dir() / digest)) == (
        (0o755, 0o644) if shared else (0o700, 0o600))


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("linked", ["blobs", ".curator_backups"])
def test_linked_store_keeps_the_mode_of_its_target(home, shared_umask, tmp_path, linked):
    """A store moved elsewhere through a link can be a directory other accounts use."""
    from tools import skill_ledger

    store = skill_ledger.blobs_dir()
    outside = tmp_path / "outside"
    target = outside if linked == "blobs" else outside / "blobs"
    target.mkdir(parents=True)
    target.chmod(0o775)
    link = store if linked == "blobs" else store.parent
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(outside)

    digest = skill_ledger._store_blob(b"linked")

    assert _mode(target) == 0o775
    assert _mode(target / digest) == 0o600
    assert skill_ledger.read_blob(digest) == b"linked"


@pytest.fixture
def as_root(home, monkeypatch):
    """Root working in *home*, which belongs to another account. Records what is given away as
    ``{inode: (uid, gid)}``; directories added to ``foreign`` look like root's."""
    owner = (home.stat().st_uid or 1234, home.stat().st_gid)
    if owner[0] == 1234:
        os.chown(home, *owner)  # the tests run as root
    state = SimpleNamespace(owner=owner, given={}, foreign=set())
    fstat = os.fstat

    def fake_fstat(fd):
        st = fstat(fd)
        uid = 0 if st.st_ino in state.foreign else owner[0]
        return os.stat_result((*st[:4], uid, *st[5:]))

    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "fstat", fake_fstat)
    monkeypatch.setattr(os, "fchown", lambda fd, uid, gid: state.given.update({fstat(fd).st_ino: (uid, gid)}))
    return state


def _ino(path):
    return path.stat().st_ino


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("existing", [False, True])
def test_root_leaves_the_store_to_the_owner_of_the_home(home, shared_umask, as_root, existing):
    """`sudo hermes` on a user's home: the user must still read the blob to roll back."""
    from tools import skill_ledger

    blobs = skill_ledger.blobs_dir()
    if existing:
        blobs.mkdir(parents=True)
        as_root.foreign.add(_ino(blobs))  # an older release made it as root

    digest = skill_ledger._store_blob(b"stored by root")

    assert as_root.given == {_ino(blobs): as_root.owner, _ino(blobs / digest): as_root.owner}
    assert (_mode(blobs), _mode(blobs / digest)) == (0o700, 0o600)
    assert skill_ledger.read_blob(digest) == b"stored by root"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("linked", ["blobs", ".curator_backups"])
@pytest.mark.parametrize("theirs", [True, False])
def test_root_gives_a_blob_away_only_in_a_directory_of_the_owner(home, shared_umask, as_root, tmp_path, linked, theirs):
    """Behind a link to a directory the user cannot write to they must not get a file of their own;
    there the blob stays root's and readable. A link to a directory of theirs is an ordinary store."""
    from tools import skill_ledger

    store, outside = skill_ledger.blobs_dir(), tmp_path / "outside"
    target = outside if linked == "blobs" else outside / "blobs"
    target.mkdir(parents=True)
    target.chmod(0o775)
    if not theirs:
        as_root.foreign.update({_ino(outside), _ino(target)})
    link = store if linked == "blobs" else store.parent
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(outside)

    digest = skill_ledger._store_blob(b"stored by root")

    assert as_root.given == ({_ino(target / digest): as_root.owner} if theirs else {})
    assert (_mode(target), _mode(target / digest)) == (0o775, 0o600 if theirs else 0o644)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("theirs", [True, False])
def test_root_creates_the_store_behind_a_link(home, shared_umask, as_root, tmp_path, monkeypatch, theirs):
    """`.curator_backups` links to a directory without `blobs`: root creates it, so its owner says
    nothing. The directory it was created in decides."""
    from tools import skill_ledger

    outside = tmp_path / "outside"
    outside.mkdir()
    if not theirs:
        as_root.foreign.add(_ino(outside))
    (home / ".curator_backups").symlink_to(outside)
    mkdir = os.mkdir

    def mkdir_as_root(name, mode=0o777, *, dir_fd=None):
        mkdir(name, mode, dir_fd=dir_fd)
        as_root.foreign.add(os.stat(name, dir_fd=dir_fd).st_ino)

    monkeypatch.setattr(os, "mkdir", mkdir_as_root)
    digest = skill_ledger._store_blob(b"stored by root")

    blobs = outside / "blobs"
    assert as_root.given == ({_ino(blobs): as_root.owner, _ino(blobs / digest): as_root.owner} if theirs else {})
    assert (_mode(blobs), _mode(blobs / digest)) == ((0o700, 0o600) if theirs else (0o755, 0o644))


@pytest.mark.platforms("posix")
def test_link_swapped_in_after_the_check_gets_nothing(home, shared_umask, as_root, tmp_path, monkeypatch):
    from tools import skill_ledger

    store, outside, moved = skill_ledger.blobs_dir(), tmp_path / "outside", tmp_path / "moved"
    outside.mkdir()
    open_store = skill_ledger._open_blobs_dir_for

    def swap_after(*args):
        opened = open_store(*args)
        store.rename(moved)
        store.symlink_to(outside)
        return opened

    monkeypatch.setattr(skill_ledger, "_open_blobs_dir_for", swap_after)
    digest = skill_ledger._store_blob(b"stored by root")

    assert list(outside.iterdir()) == []
    assert [p.name for p in moved.iterdir()] == [digest]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("umask, modes", [(0o022, (0o755, 0o644)), (0o027, (0o750, 0o640))])
def test_blob_root_cannot_give_away_follows_the_umask(home, shared_umask, as_root, monkeypatch, umask, modes):
    """A root service without the right to change owners: as before, the user can still roll back."""
    from tools import skill_ledger

    def refuse(*args):
        raise PermissionError("not permitted")

    monkeypatch.setattr(os, "fchown", refuse)
    os.umask(umask)
    digest = skill_ledger._store_blob(b"stored by root")

    blobs = skill_ledger.blobs_dir()
    assert (_mode(blobs), _mode(blobs / digest)) == modes
    assert [p.name for p in blobs.iterdir()] == [digest]


@pytest.mark.platforms("posix")
def test_root_keeps_what_it_stores_in_its_own_home(home, shared_umask, monkeypatch):
    from tools import skill_ledger

    st = home.stat()
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(skill_ledger.Path, "stat", lambda self, **kw: os.stat_result((st.st_mode, 1, 1, 1, 0, 0, 0, 0, 0, 0)))
    assert skill_ledger._owner_to_keep(home) is None


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("home_mode, shared", [
    (0o2770, True), (0o770, True), (0o700, False), (0o701, False), (0o750, False)])
def test_home_its_group_may_write_to_is_shared(home, shared_umask, home_mode, shared):
    """HERMES_HOME_MODE=2770 shares a home between accounts: the second one must read a blob to
    roll back and add its own. 0701 only lets a web server pass through."""
    from tools import skill_ledger

    home.chmod(home_mode)
    os.umask(0o007)
    digest = skill_ledger._store_blob(b"shared")

    modes = (_mode(skill_ledger.blobs_dir()) & 0o777, _mode(skill_ledger.blobs_dir() / digest))
    assert modes == ((0o770, 0o660) if shared else (0o700, 0o600))


def test_blob_content_survives_private_mode(home, shared_umask):
    """Tightening the mode must not alter the stored bytes: the blob is the
    rollback source, so a corrupted blob breaks single-edit rollback."""
    from tools import skill_ledger

    payload = b"credential-bearing bytes \x00\x01\x02 line\nline\r\nend"
    digest = skill_ledger._store_blob(payload)
    blob = skill_ledger.blobs_dir() / digest
    assert blob.read_bytes() == payload


def test_failed_blob_publication_leaves_no_temp_file(home, shared_umask):
    """A blob that cannot be moved into place must not leave its temp copy (a
    second, unreferenced copy of the content) in the store."""
    from tools import skill_ledger

    payload = b"cannot be published"
    store = skill_ledger.blobs_dir()
    (store / hashlib.sha256(payload).hexdigest()).mkdir(parents=True)  # a directory sits at the blob's path

    with pytest.raises(OSError):
        skill_ledger._store_blob(payload)

    assert [p.name for p in store.iterdir() if p.name.startswith(".tmp-")] == []
