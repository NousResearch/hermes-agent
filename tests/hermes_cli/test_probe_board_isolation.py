"""A probe home made in a real home's cache or Kanban workspace trees must not
resolve to the live board; profile homes keep sharing the root's board by design."""

from pathlib import Path

import pytest

import hermes_constants
from hermes_cli import kanban_db


def _virtual_native_home(tmp_path: Path, monkeypatch) -> Path:
    # Virtual paths: only the symlink and working-directory tests create any of them; no board is opened.
    native = tmp_path / "virtual" / ".hermes"
    monkeypatch.setattr(hermes_constants, "_get_platform_default_hermes_home", lambda: native)
    for pin in ("HERMES_KANBAN_HOME", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(pin, raising=False)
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
    assert kanban_db.kanban_db_path() == probe / "kanban.db"


@pytest.mark.parametrize("spelling", ["profiles/w", "profiles/x/../w", "profiles/w/sub/.."])
def test_profiles_of_a_probe_home_share_its_board(tmp_path, monkeypatch, spelling):
    probe = _virtual_native_home(tmp_path, monkeypatch) / "cache" / "scratch" / "probe"
    monkeypatch.setenv("HERMES_HOME", str(probe / spelling))
    assert kanban_db.kanban_home() == probe
    assert kanban_db.kanban_db_path() == probe / "kanban.db"


def test_pinned_database_wins_over_a_probe_home(tmp_path, monkeypatch):
    # Dispatched workers get HERMES_KANBAN_DB; a probe HERMES_HOME must not move them off it.
    native = _virtual_native_home(tmp_path, monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(native / "cache" / "scratch" / "probe"))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(native / "kanban.db"))
    assert kanban_db.kanban_db_path() == native / "kanban.db"


@pytest.mark.parametrize("relative", ["profiles/p", "cache/scratch/probe"])
def test_repeated_lookups_do_not_resolve_paths_again(tmp_path, monkeypatch, relative):
    native = _virtual_native_home(tmp_path, monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(native / relative))
    first = kanban_db.kanban_home()

    def no_resolve(self, strict=False):
        raise AssertionError(f"resolved {self} again")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", no_resolve)
        assert kanban_db.kanban_home() == first


def test_relative_home_follows_the_working_directory(tmp_path, monkeypatch):
    native = _virtual_native_home(tmp_path, monkeypatch)
    scratch, workspace, profiles = native / "cache" / "s", native / "kanban" / "workspaces" / "t", native / "profiles"
    monkeypatch.setenv("HERMES_HOME", "probe")
    for cwd, expected in ((scratch, scratch / "probe"), (profiles, native), (workspace, workspace / "probe")):
        cwd.mkdir(parents=True)
        monkeypatch.chdir(cwd)
        assert kanban_db.kanban_home() == expected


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
    assert kanban_db.kanban_db_path() == expected / "kanban.db"


def test_default_root_of_an_unresolvable_home_does_not_raise(tmp_path, monkeypatch):
    _virtual_native_home(tmp_path, monkeypatch)
    root = tmp_path / "custom"
    assert hermes_constants.get_default_hermes_root(home=f"{root}/profiles/a\0b") == root


def test_default_root_of_a_relative_home_follows_the_working_directory(tmp_path, monkeypatch):
    native = _virtual_native_home(tmp_path, monkeypatch)
    monkeypatch.setenv("HERMES_HOME", "probe")
    for cwd, expected in ((native, native), (tmp_path / "elsewhere", Path("probe"))):
        cwd.mkdir(parents=True)
        monkeypatch.chdir(cwd)
        assert hermes_constants.get_default_hermes_root() == expected
