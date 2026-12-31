"""``hermes import`` gives the sent-message index the mode the gateway writes it with."""
import os
import stat
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

from gateway import rich_sent_store
from hermes_cli.backup import run_import


def _import(tmp_path, *members):
    zip_path = tmp_path / "backup.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("config.yaml", "model: openrouter\n")
        for member in members:
            zf.writestr(member, '{"chat-1:42": {"t": "preview", "ts": 1}}')
    run_import(Namespace(zipfile=str(zip_path), force=True))


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("write", ["import", "gateway"])
@pytest.mark.parametrize(("state_mode", "umask", "index_mode"), [
    # No state/ yet: the umask decides whether the new folder is private or shared with its group.
    pytest.param(None, 0o022, 0o600, id="absent-private-0022"),
    pytest.param(None, 0o077, 0o600, id="absent-private-0077"),
    pytest.param(None, 0o002, 0o640, id="absent-shared-0002"),
    # An existing folder decides by its own mode, against an umask that would say otherwise.
    pytest.param(0o700, 0o002, 0o600, id="existing-private"),
    pytest.param(0o2770, 0o077, 0o640, id="existing-shared"),
])
def test_restores_sent_message_index_with_the_mode_the_gateway_writes(
    tmp_path, monkeypatch, write, state_mode, umask, index_mode
):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    index = hermes_home / "state" / "rich_sent_index.json"
    if state_mode is not None:  # an index from an earlier release is already there
        index.parent.mkdir()
        index.parent.chmod(state_mode)
        index.write_text("{}", encoding="utf-8")
        index.chmod(0o644)
    # macOS gives new files the directory's group, which need not be the test account's own.
    monkeypatch.setattr(os, "getegid", lambda: hermes_home.stat().st_gid)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert index.parent.exists() == (state_mode is not None)
    previous = os.umask(umask)
    try:
        if write == "import":
            _import(tmp_path, "state/rich_sent_index.json")
        else:
            assert rich_sent_store.record("chat-1", 42, "preview")
    finally:
        os.umask(previous)

    assert stat.S_IMODE(index.stat().st_mode) == index_mode
    assert rich_sent_store.lookup("chat-1", 42) == "preview"


@pytest.mark.platforms("posix")
def test_a_file_of_the_same_name_elsewhere_keeps_its_mode(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    other = hermes_home / "skills" / "demo" / "rich_sent_index.json"
    other.parent.mkdir(parents=True)
    other.write_text("{}", encoding="utf-8")
    other.chmod(0o644)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    _import(tmp_path, "skills/demo/rich_sent_index.json")

    assert stat.S_IMODE(other.stat().st_mode) == 0o644
