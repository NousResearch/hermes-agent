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
@pytest.mark.parametrize(("state_mode", "index_mode"), [(None, 0o600), (0o700, 0o600), (0o2770, 0o640)])
def test_restores_sent_message_index_with_the_mode_the_gateway_writes(tmp_path, monkeypatch, state_mode, index_mode):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    index = hermes_home / "state" / "rich_sent_index.json"
    if state_mode is not None:  # an index from an earlier release is already there
        index.parent.mkdir()
        index.parent.chmod(state_mode)
        index.write_text("{}", encoding="utf-8")
        index.chmod(0o644)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    _import(tmp_path, "state/rich_sent_index.json")

    assert stat.S_IMODE(index.stat().st_mode) == index_mode
    assert rich_sent_store.lookup("chat-1", 42) == "preview"


@pytest.mark.platforms("posix")
def test_root_import_gives_a_new_index_to_the_state_directory_owner(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    (hermes_home / "state").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    handed = []
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "fchown", lambda fd, uid, gid: handed.append((os.fstat(fd).st_ino, uid, gid)))

    _import(tmp_path, "state/rich_sent_index.json")

    owner = (hermes_home / "state").stat()
    index = hermes_home / "state" / "rich_sent_index.json"
    assert (index.stat().st_ino, owner.st_uid, owner.st_gid) in handed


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
