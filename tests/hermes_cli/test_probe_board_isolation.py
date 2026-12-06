"""A probe home made in a real home's cache or Kanban workspace trees must not
resolve to the live board; profile homes keep sharing the root's board by design."""

from pathlib import Path

import pytest

import hermes_constants
from hermes_cli import kanban_db


def _virtual_native_home(tmp_path: Path, monkeypatch) -> Path:
    # Virtual paths only: nothing is created and no board is opened.
    native = tmp_path / "virtual" / ".hermes"
    monkeypatch.setattr(hermes_constants, "_get_platform_default_hermes_home", lambda: native)
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    return native


@pytest.mark.parametrize(
    "relative",
    [
        "profiles/p/cache/scratch/probe",
        "kanban/workspaces/task/probe",
        "cache/scratch/probe",
        "kanban/boards/b/workspaces/task/probe",
    ],
)
def test_probe_home_keeps_its_own_board_root(tmp_path, monkeypatch, relative):
    native = _virtual_native_home(tmp_path, monkeypatch)
    probe = native / relative
    monkeypatch.setenv("HERMES_HOME", str(probe))
    assert kanban_db.kanban_home() == probe
    assert kanban_db.boards_root() == probe / "kanban" / "boards"


@pytest.mark.parametrize(
    ("relative", "override"),
    [
        ("", None),
        ("profiles/p", None),
        ("profiles/p/memories/probe", None),
        ("profiles/p/cache/scratch/probe", "kanban-override"),
    ],
)
def test_real_homes_and_override_keep_their_root(tmp_path, monkeypatch, relative, override):
    native = _virtual_native_home(tmp_path, monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(native / relative))
    expected = native
    if override is not None:
        expected = tmp_path / override
        monkeypatch.setenv("HERMES_KANBAN_HOME", str(expected))
    assert kanban_db.boards_root() == expected / "kanban" / "boards"
