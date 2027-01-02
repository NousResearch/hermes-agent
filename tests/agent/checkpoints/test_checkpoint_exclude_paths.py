"""Tests for checkpoints.exclude_paths matching, snapshot skip, and config wiring."""

from pathlib import Path

import pytest

from agent.checkpoints.exclusions import excluded_by_config, normalize_exclude_paths
from agent.checkpoints.manager import CheckpointManager
from hermes_constants import get_hermes_home


@pytest.fixture()
def work_dir(tmp_path):
    d = tmp_path / "project"
    d.mkdir()
    (d / "main.py").write_text("print('hello')\n")
    (d / "README.md").write_text("# Project\n")
    return d


@pytest.fixture()
def checkpoint_base():
    """The active profile's checkpoint base (conftest isolates HERMES_HOME per test)."""
    return get_hermes_home() / "checkpoints"


@pytest.fixture()
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("HOMEDRIVE", raising=False)
    monkeypatch.delenv("HOMEPATH", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    return home


class TestExcludedByConfig:
    def test_wine_subtree_and_drive_c_root_are_excluded(self):
        patterns = ["**/drive_c/**", "~/Games/**", "/media/*/4tb/Games/**"]
        assert excluded_by_config("/Users/foo/.wine/drive_c/Games/EA", patterns) == "**/drive_c/**"
        assert excluded_by_config("/Users/foo/.wine/drive_c", patterns) == "**/drive_c/**"

    def test_tilde_pattern_excludes_under_home(self):
        patterns = ["**/drive_c/**", "~/Games/**", "/media/*/4tb/Games/**"]
        chess = Path.home() / "Games" / "Chess"
        assert excluded_by_config(str(chess), patterns) == "~/Games/**"

    def test_single_component_star_excludes_matching_tree_only(self):
        patterns = ["**/drive_c/**", "~/Games/**", "/media/*/4tb/Games/**"]
        assert excluded_by_config("/media/x/4tb/Games", patterns) == "/media/*/4tb/Games/**"
        assert excluded_by_config("/media/x/4tb/Games/Subdir", patterns) == "/media/*/4tb/Games/**"
        assert excluded_by_config("/media/x/4tb/Games2", patterns) is None

    def test_star_is_strictly_one_component(self):
        assert excluded_by_config("/srv/a/data", ["/srv/*/data"]) == "/srv/*/data"
        assert excluded_by_config("/srv/a/b/data", ["/srv/*/data"]) is None

    def test_unmatched_and_blank_patterns_return_none(self):
        assert excluded_by_config("/Users/foo/dev/project", ["**/drive_c/**", "~/Games/**"]) is None
        assert excluded_by_config("/Users/foo/.wine/drive_c/Games/EA", []) is None
        assert excluded_by_config("/Users/foo/.wine/drive_c/Games/EA", ["", "  "]) is None

    def test_scalar_string_pattern_works(self):
        assert (
            excluded_by_config("/Users/foo/.wine/drive_c/Games/EA", "**/drive_c/**")
            == "**/drive_c/**"
        )

    def test_relative_glob_matches_nested_dir(self):
        assert (
            excluded_by_config("/home/dog/dev/relproj/node_modules/pkg", "node_modules/**")
            == "node_modules/**"
        )

    def test_normalize_exclude_paths(self):
        assert normalize_exclude_paths("**/drive_c/**") == ["**/drive_c/**"]
        assert normalize_exclude_paths(["", "  ", "**/drive_c/**"]) == ["**/drive_c/**"]
        assert normalize_exclude_paths(None) == []
        assert normalize_exclude_paths(5) == []


def test_absolute_symlink_alias_is_excluded(tmp_path):
    real_games = tmp_path / "data" / "games"
    real_foo = real_games / "Foo"
    real_foo.mkdir(parents=True)
    mnt = tmp_path / "mnt"
    mnt.mkdir()
    alias = mnt / "games-link"
    alias.symlink_to(real_games, target_is_directory=True)

    assert excluded_by_config(str(real_foo), [f"{alias}/**"]) is not None
    assert excluded_by_config(str(alias / "Foo"), [f"{real_games}/**"]) is not None


class TestEnsureCheckpointSkip:
    def test_excluded_dir_never_snapshotted(self, tmp_path, fake_home):
        game = tmp_path / "prefix" / "drive_c" / "Games" / "game"
        game.mkdir(parents=True)
        (game / "config.ini").write_text("vsync=1\n")
        mgr = CheckpointManager(enabled=True, exclude_paths=[f"{tmp_path}/prefix/drive_c/**"])
        assert mgr.ensure_checkpoint(str(game), "auto") is False
        assert mgr._checkpointed_dirs == set()

    def test_non_excluded_dir_still_snapshots(self, tmp_path, fake_home):
        project = tmp_path / "project"
        project.mkdir()
        (project / "main.py").write_text("print('hello')\n")
        mgr = CheckpointManager(enabled=True, exclude_paths=[f"{tmp_path}/prefix/drive_c/**"])
        assert mgr.ensure_checkpoint(str(project), "auto") is True
        assert str(Path(str(project)).expanduser().resolve()) in mgr._checkpointed_dirs

    def test_default_empty_excludes_preserve_behavior(self, tmp_path, fake_home):
        project = tmp_path / "project"
        project.mkdir()
        (project / "main.py").write_text("print('hello')\n")
        mgr = CheckpointManager(enabled=True)
        assert mgr.exclude_paths == []
        assert mgr.ensure_checkpoint(str(project), "auto") is True


class TestTakeChokePoint:
    def test_excluded_root_never_touches_store(self, tmp_path, fake_home, monkeypatch):
        game = tmp_path / "prefix" / "drive_c" / "Games" / "game"
        game.mkdir(parents=True)
        (game / "config.ini").write_text("vsync=1\n")
        monkeypatch.setattr(
            "agent.checkpoints.manager._init_store",
            lambda *a, **k: pytest.fail("store must not be touched"),
        )
        mgr = CheckpointManager(enabled=True, exclude_paths=[f"{tmp_path}/prefix/drive_c/**"])
        assert mgr._take(str(game), "pre-rollback snapshot", oversized=False) is False

    def test_non_excluded_root_reaches_store_init(self, tmp_path, fake_home, monkeypatch):
        project = tmp_path / "project"
        project.mkdir()
        (project / "main.py").write_text("print('hello')\n")
        calls = []

        def spy_init(store, working_dir):
            calls.append(working_dir)
            return "short-circuit"

        monkeypatch.setattr("agent.checkpoints.manager._init_store", spy_init)
        mgr = CheckpointManager(enabled=True, exclude_paths=[f"{tmp_path}/prefix/drive_c/**"])
        assert mgr._take(str(project), "pre-rollback snapshot", oversized=False) is False
        assert len(calls) == 1


def test_ancestor_project_root_is_excluded(fake_home):
    games = fake_home / "Games"
    (games / ".git").mkdir(parents=True)
    foo = games / "Foo"
    foo.mkdir(parents=True)
    cfg_file = foo / "config.ini"
    cfg_file.write_text("vsync=1\n")

    mgr = CheckpointManager(enabled=True, exclude_paths=["~/Games/**"])
    root = mgr.get_working_dir_for_path(str(cfg_file))
    assert root == str(games)
    assert mgr.ensure_checkpoint(root) is False


class TestWiring:
    def test_checkpoint_agent_kwargs_carries_exclude_paths(self):
        from gateway.run import _checkpoint_agent_kwargs
        from gateway.session_worker_construct import checkpoint_agent_kwargs

        assert _checkpoint_agent_kwargs is checkpoint_agent_kwargs
        assert checkpoint_agent_kwargs({})["checkpoint_exclude_paths"] == []
        assert (
            checkpoint_agent_kwargs({"checkpoints": {"exclude_paths": ["**/drive_c/**", "~/Games/**"]}})[
                "checkpoint_exclude_paths"
            ]
            == ["**/drive_c/**", "~/Games/**"]
        )
        assert (
            checkpoint_agent_kwargs({"checkpoints": {"exclude_paths": "**/drive_c/**"}})[
                "checkpoint_exclude_paths"
            ]
            == ["**/drive_c/**"]
        )

    def test_default_config_has_empty_exclude_paths(self):
        from hermes_cli.config import DEFAULT_CONFIG

        assert DEFAULT_CONFIG["checkpoints"]["exclude_paths"] == []
