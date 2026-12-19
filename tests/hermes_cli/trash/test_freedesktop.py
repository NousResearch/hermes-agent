"""``hermes trash``: recoverable removal through the freedesktop.org Trash (Linux)."""

from argparse import Namespace

import pytest

from hermes_cli.trash import cmd_trash


def _run(action: str, **fields) -> int:
    return cmd_trash(Namespace(trash_action=action, json=True, **fields))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    folder = tmp_path / "home" / "project" / "cleanup"
    folder.mkdir(parents=True)
    (folder / "report.txt").write_text("keep me")
    (folder / "report.txt.bak").write_text("old draft")
    (folder / "report-link").symlink_to("report.txt")
    return tmp_path / "home"


@pytest.mark.platforms("linux")
def test_trashed_items_are_recoverable_and_links_move_without_their_targets(home, capsys):
    folder = home / "project" / "cleanup"
    assert _run("put", paths=[str(folder / "report-link"), str(folder / "report.txt.bak")]) == 0
    assert sorted(p.name for p in folder.iterdir()) == ["report.txt"]
    assert (folder / "report.txt").read_text() == "keep me"  # the link's target never moves

    trash = home / ".local" / "share" / "Trash"
    info = (trash / "info" / "report.txt.bak.trashinfo").read_text()
    assert f"Path={folder / 'report.txt.bak'}" in info  # the OS file manager can put it back too

    (folder / "report.txt.bak").write_text("a new draft")  # a same-named item does not collide
    assert _run("put", paths=[str(folder / "report.txt.bak")]) == 0
    assert (trash / "files" / "report.txt.bak.2").read_text() == "a new draft"

    assert _run("restore", path=str(folder / "report.txt.bak")) == 0
    assert (folder / "report.txt.bak").read_text() == "a new draft"
    assert _run("restore", path=str(folder / "report.txt.bak")) == 1  # never overwrites
    assert (folder / "report.txt.bak").read_text() == "a new draft"
    assert (trash / "files" / "report.txt.bak").read_text() == "old draft"
    capsys.readouterr()


def test_an_agent_moving_files_to_the_trash_asks_first_but_listing_and_restoring_do_not():
    from approval.detection.patterns import detect_dangerous_command

    for command in ("hermes trash put build/old.log", "cd x && hermes -p work trash put a b", "hermes trash put --json c"):
        assert detect_dangerous_command(command)[0], command
    for command in ("hermes trash list", "hermes trash restore build/old.log", "hermes trash --help", "hermes trash"):
        assert not detect_dangerous_command(command)[0], command


@pytest.mark.platforms("linux")
def test_a_volume_without_a_usable_trash_is_refused_and_nothing_is_removed(home, capsys):
    folder = home / "project" / "cleanup"
    (home / ".local" / "share").mkdir(parents=True)
    (home / ".local" / "share" / "Trash").write_text("not a folder")

    assert _run("put", paths=[str(folder / "report.txt.bak"), str(folder / "report.txt")]) == 3
    assert '"reason": "unavailable"' in capsys.readouterr().out
    assert sorted(p.name for p in folder.iterdir()) == ["report-link", "report.txt", "report.txt.bak"]
