"""A probe home made in a real home's cache or Kanban workspace trees must not
resolve to the live board; profile homes keep sharing the root's board by design."""

from pathlib import Path

import pytest

import hermes_constants
from hermes_cli import kanban_db


def _virtual_native_home(tmp_path: Path, monkeypatch) -> Path:
    # Virtual paths: only the symlink row creates the home (and one link); no board is opened.
    native = tmp_path / "virtual" / ".hermes"
    monkeypatch.setattr(hermes_constants, "_get_platform_default_hermes_home", lambda: native)
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    return native


@pytest.mark.parametrize(
    ("relative", "form"),
    [
        ("profiles/p/cache/scratch/probe", "absolute"),
        ("kanban/workspaces/task/probe", "absolute"),
        ("cache/scratch/probe", "absolute"),
        ("kanban/boards/b/workspaces/task/probe", "absolute"),
        ("cache/scratch/probe", "relative"),
        pytest.param("cache/s/x", "link-parent", marks=pytest.mark.platforms("posix")),
    ],
)
def test_probe_home_keeps_its_own_board_root(tmp_path, monkeypatch, relative, form):
    native = _virtual_native_home(tmp_path, monkeypatch)
    probe = native / relative
    env_home = probe
    if form == "relative":
        # A relative HERMES_HOME must still give an absolute root.
        monkeypatch.chdir(tmp_path)
        env_home = probe.relative_to(tmp_path)
    elif form == "link-parent":
        # <native>/L/.. resolves into the cache tree (L points at cache/s/x), so ".." must
        # not be collapsed as text back to <native>.
        native.mkdir(parents=True)
        (native / "L").symlink_to(probe, target_is_directory=True)
        probe = env_home = native / "L" / ".."
    monkeypatch.setenv("HERMES_HOME", str(env_home))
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
