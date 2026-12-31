"""The sent-message index holds message text, so only the gateway's account may read it."""
import os
import stat
import zipfile
from argparse import Namespace

import pytest

from gateway import rich_sent_store


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("existing_mode", [None, 0o644])
def test_index_is_owner_only_under_a_permissive_umask(tmp_path, monkeypatch, existing_mode):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    index = tmp_path / "state" / "rich_sent_index.json"
    if existing_mode is not None:  # written by an earlier release
        index.parent.mkdir()
        index.parent.chmod(0o755)  # private at any inherited umask: 0002 would make it shared, and the index 0640
        index.write_text('{"chat-1:41": {"t": "older", "ts": 1}}', encoding="utf-8")
        index.chmod(existing_mode)
    previous = os.umask(0o022)
    try:
        assert rich_sent_store.record("chat-1", 42, "preview")
    finally:
        os.umask(previous)
    assert stat.S_IMODE(index.stat().st_mode) == 0o600
    assert rich_sent_store.lookup("chat-1", 42) == "preview"
    assert rich_sent_store.lookup("chat-1", 41) == ("older" if existing_mode is not None else None)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("state_mode", "index_mode"), [
    (0o2770, 0o640), (0o770, 0o640), (0o2755, 0o600), (0o755, 0o600), (0o777, 0o644), (0o707, 0o644), (0o1777, 0o644),
])
@pytest.mark.parametrize("linked", [False, True])
def test_index_is_readable_to_every_account_that_can_write_its_directory(tmp_path, monkeypatch, state_mode, index_mode, linked):
    """Accounts that share HERMES_HOME through a group (NixOS module, bind mount) all merge into one index."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(os, "geteuid", lambda: 1000)  # root follows its own rules below
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    directory = state
    if linked:  # the directory that holds the file decides, not the one that holds the link
        directory = tmp_path / "elsewhere"
        directory.mkdir()
        (state / "rich_sent_index.json").symlink_to(directory / "index.json")
    directory.chmod(state_mode)
    monkeypatch.setattr(os, "getegid", lambda: directory.stat().st_gid)
    assert rich_sent_store.record("chat-1", 42, "preview")
    assert stat.S_IMODE((state / "rich_sent_index.json").stat().st_mode) == index_mode


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("write", ["record", "import"])
@pytest.mark.parametrize(("setgid", "own_group", "index_group", "expected"), [
    (False, False, None, 0o644),      # a new file gets the writer's private group
    (False, False, "shared", 0o644),  # so does the file that replaces another account's
    (False, True, "private", 0o644),  # a write keeps the group of the writer's own index
    (False, True, "shared", 0o640),
    (True, False, None, 0o640),       # the directory passes its group on
])
def test_index_is_group_readable_only_with_the_group_of_its_directory(
    tmp_path, monkeypatch, write, setgid, own_group, index_group, expected
):
    """Accounts that share state/ through a supplementary group could not read each other's 0640 index."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    state, index = tmp_path / "state", tmp_path / "state" / "rich_sent_index.json"
    state.mkdir()
    state.chmod(0o770)
    if index_group is not None:
        index.write_text("{}", encoding="utf-8")
    real_stat, shared = os.stat, state.stat().st_gid
    monkeypatch.setattr(os, "getegid", lambda: shared if own_group else shared + 1)

    def fake_stat(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        name = os.path.basename(path) if isinstance(path, (str, os.PathLike)) else ""
        if name == "state" and setgid:  # chmod drops the bit on macOS for a group the account is not in
            return os.stat_result((st.st_mode | stat.S_ISGID, *st[1:]))
        if name == index.name and index_group == "private":
            return os.stat_result((*st[:5], shared + 1, *st[6:]))
        return st

    monkeypatch.setattr(os, "stat", fake_stat)
    if write == "record":
        assert rich_sent_store.record("chat-1", 42, "preview")
    else:
        _import_index(tmp_path)
    assert stat.S_IMODE(real_stat(index).st_mode) == expected


ROOT, GATEWAY, HOME_OWNER = (0, 0), (1234, 1235), (4321, 4322)


@pytest.fixture
def as_root(tmp_path, monkeypatch):
    """This process is root: files belong to it unless listed in the returned ``{path: (uid, gid)}`` or chowned."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    state = tmp_path / "state"
    state.mkdir()
    state.chmod(0o755)
    real_stat, real_fstat, owners = os.stat, os.fstat, {}

    def owned(st):
        listed = {(s.st_dev, s.st_ino): o for p, o in owners.items() if (s := real_stat(p))}
        return os.stat_result((*st[:4], *listed.get((st.st_dev, st.st_ino), ROOT), *st[6:]))

    def chown(path, uid, gid):
        owners[os.path.realpath(path)] = (uid, gid)

    def replace(src, dst, real=os.replace):
        real(src, dst)
        owners.pop(os.path.realpath(dst), None)  # a new file, created by root

    def fchown(fd, uid, gid):
        assert os.path.samestat(real_fstat(fd), real_stat(state / "rich_sent_index.json"))
        chown(state / "rich_sent_index.json", uid, gid)

    monkeypatch.setattr(os, "stat", lambda *args, **kwargs: owned(real_stat(*args, **kwargs)))
    monkeypatch.setattr(os, "fstat", lambda fd: owned(real_fstat(fd)))
    monkeypatch.setattr(os, "getuid", lambda: 0)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "chown", chown)
    monkeypatch.setattr(os, "fchown", fchown)
    monkeypatch.setattr(os, "replace", replace)
    owners.update({str(tmp_path): HOME_OWNER, str(state): GATEWAY})
    previous = os.umask(0o022)
    yield owners
    os.umask(previous)


def _import_index(tmp_path):
    from hermes_cli.backup import run_import
    archive = tmp_path / "backup.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("config.yaml", "model: openrouter\n")
        zf.writestr("state/rich_sent_index.json", '{"chat-1:42": {"t": "preview", "ts": 1}}')
    run_import(Namespace(zipfile=str(archive), force=True))


def _owner_and_mode(index):
    st = os.stat(index)
    return (st.st_uid, st.st_gid), stat.S_IMODE(st.st_mode)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("write", ["record", "import"])
@pytest.mark.parametrize(("state_mode", "state_owner", "existing", "expected"), [
    (0o755, GATEWAY, None, (GATEWAY, 0o600)),
    (0o755, GATEWAY, ROOT, (GATEWAY, 0o600)),
    (0o755, ROOT, None, (HOME_OWNER, 0o600)),       # root made state/ as well
    (0o755, (0, 1235), None, (HOME_OWNER, 0o600)),  # a group that cannot write there is not the gateway's
    (0o775, ROOT, None, ((HOME_OWNER[0], 0), 0o640)),
    (0o770, (0, 1235), None, ((0, 1235), 0o640)),   # the directory's group reads it
    (0o770, (0, 1235), (77, 1235), ((77, 1235), 0o640)),  # already the gateway's: keep it
    (0o755, ROOT, (77, 78), ((77, 78), 0o600)),
    (0o770, (0, 1235), (77, 78), ((77, 78), 0o644)),  # its private group: 0640 would shut the others out
])
def test_index_written_by_root_stays_readable_to_the_gateway(
    tmp_path, as_root, write, state_mode, state_owner, existing, expected
):
    """A root-run delivery or import (``docker exec``, root cron) must not lock the gateway out of its index."""
    index = tmp_path / "state" / "rich_sent_index.json"
    index.parent.chmod(state_mode)
    as_root[str(index.parent)] = state_owner
    if existing is not None:
        index.write_text("{}", encoding="utf-8")
        as_root[str(index)] = existing
    if write == "record":
        assert rich_sent_store.record("chat-1", 42, "preview")
    else:
        _import_index(tmp_path)
    assert _owner_and_mode(index) == expected
    assert rich_sent_store.lookup("chat-1", 42) == "preview"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("write", ["record", "import"])
@pytest.mark.parametrize("case", ["symlink", "dangling symlink", "hard link", "no CAP_CHOWN", "no CAP_CHOWN, existing", "no CAP_CHOWN, shared", "no CAP_CHOWN, the gateway's", "symlink from a shared directory"])
def test_root_never_narrows_an_index_it_cannot_hand_over(tmp_path, monkeypatch, as_root, write, case):
    """It stays root's, as before; at 0600 the gateway would read it as empty and drop every entry."""
    index, other = tmp_path / "state" / "rich_sent_index.json", tmp_path / "other.json"
    if case in {"symlink", "hard link", "symlink from a shared directory"}:
        other.write_text("{}", encoding="utf-8")
    if "symlink" in case:
        index.symlink_to(other)
        if "shared" in case:  # the gateway reads through the group of state/, not of the linked file's directory
            index.parent.chmod(0o770)
            as_root[str(index.parent)] = (0, 1235)
            as_root[str(tmp_path)] = ROOT
    elif case == "hard link":
        os.link(other, index)
    else:
        if "existing" in case:
            index.write_text("{}", encoding="utf-8")
        if "shared" in case:  # the gateway reads through the directory's group, which the index did not get
            index.parent.chmod(0o770)
            as_root[str(index.parent)] = (0, 1235)

        if "gateway's" in case:  # the write replaces the file, and its owner cannot be put back
            index.write_text("{}", encoding="utf-8")
            index.chmod(0o600)
            as_root[str(index)] = GATEWAY

        def refuse(*args):
            raise PermissionError
        monkeypatch.setattr(os, "fchown", refuse)
        monkeypatch.setattr(os, "chown", refuse)
    if write == "record":
        assert rich_sent_store.record("chat-1", 42, "preview")
    else:
        _import_index(tmp_path)
    replaced = case == "hard link" and write == "import"  # a file of its own by now, so it could be handed over
    assert _owner_and_mode(index) == ((GATEWAY, 0o600) if replaced else (ROOT, 0o644))
    assert rich_sent_store.lookup("chat-1", 42) == "preview"
    if other.exists():
        assert _owner_and_mode(other)[0] == ROOT
