"""The sent-message index holds message text, so only the gateway's account may read it."""
import os
import stat

import pytest

from gateway import rich_sent_store


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("existing_mode", [None, 0o644])
def test_index_is_owner_only_under_a_permissive_umask(tmp_path, monkeypatch, existing_mode):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    index = tmp_path / "state" / "rich_sent_index.json"
    if existing_mode is not None:  # written by an earlier release
        index.parent.mkdir()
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
@pytest.mark.parametrize(("state_mode", "index_mode"), [(0o2770, 0o640), (0o2755, 0o600), (0o770, 0o600)])
def test_index_is_group_readable_only_in_a_group_shared_state_directory(tmp_path, monkeypatch, state_mode, index_mode):
    """Accounts sharing HERMES_HOME through a setgid group directory (NixOS module) all merge into one index."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    state = tmp_path / "state"
    state.mkdir()
    state.chmod(state_mode)
    assert rich_sent_store.record("chat-1", 42, "preview")
    assert stat.S_IMODE((state / "rich_sent_index.json").stat().st_mode) == index_mode


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(("state_mode", "state_owner", "expected"), [
    (0o755, (1234, 1235), (1234, 1235)),
    (0o755, (0, 0), (4321, 4322)),
    (0o2770, (0, 1235), (0, 1235)),  # group-shared: the directory's group reads the index
])
def test_index_written_by_root_goes_to_the_gateway_account(
    tmp_path, monkeypatch, existing, state_mode, state_owner, expected
):
    """A root-run delivery (``docker exec``, root cron) leaves an index the gateway's account can read."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    state = tmp_path / "state"
    state.mkdir()
    state.chmod(state_mode)
    index = state / "rich_sent_index.json"
    if existing:
        index.write_text("{}", encoding="utf-8")
    owners = {str(state): state_owner, str(tmp_path): (4321, 4322)}
    real_stat, handed = os.stat, []

    def fake_stat(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        owner = owners.get(str(path))
        return st if owner is None else os.stat_result((*st[:4], *owner, *st[6:]))

    monkeypatch.setattr(os, "stat", fake_stat)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "fchown", lambda fd, uid, gid: handed.append((os.path.samestat(os.fstat(fd), real_stat(index)), uid, gid)))
    assert rich_sent_store.record("chat-1", 42, "preview")
    assert handed == [(True, *expected)]
    assert rich_sent_store.lookup("chat-1", 42) == "preview"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("link", [os.symlink, os.link])
def test_root_never_hands_over_a_file_the_index_links_to(tmp_path, monkeypatch, link):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "state").mkdir()
    other = tmp_path / "other.json"
    other.write_text("{}", encoding="utf-8")
    link(other, tmp_path / "state" / "rich_sent_index.json")
    handed = []
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "fchown", lambda *args: handed.append(args))
    assert rich_sent_store.record("chat-1", 42, "preview")
    assert handed == []
